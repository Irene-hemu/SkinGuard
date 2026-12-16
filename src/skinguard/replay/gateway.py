"""A single approved endpoint, persistent attempt accounting and private cache."""
import hashlib
import json
from pathlib import Path
import sqlite3
import time

import httpx

from .base import require

URL = "https://genaiapi.shanghaitech.edu.cn/api/v1/start"
MODEL = "Qwen-3.8"
RETURNED = "qwen-instruct"
PROXY = "http://127.0.0.1:27898"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def credential():
    lines = Path("../api/api").read_text().splitlines()
    matches = [i for i, line in enumerate(lines) if MODEL in line and i and URL in lines[i-1]]
    require(len(matches) == 1, "school configuration changed")
    value = lines[matches[0]+2].strip()
    require(len(value) >= 12 and not any(c.isspace() for c in value), "invalid local configuration")
    return value


class Gateway:
    def __init__(self, directory, version, transport=None, wait=time.sleep):
        self.db = sqlite3.connect(directory / "ledger.sqlite", isolation_level=None)
        self.db.execute("""CREATE TABLE IF NOT EXISTS attempts(
            id INTEGER PRIMARY KEY, key TEXT, arm TEXT, started REAL,
            elapsed REAL, status INTEGER, tokens INTEGER, cost REAL, response TEXT)""")
        self.version = version
        self.wait = wait
        self.client = httpx.Client(proxy=PROXY if transport is None else None, trust_env=False,
                                   transport=transport, timeout=100, follow_redirects=False)
        self.secret = credential() if transport is None else "fixture"

    def call(self, arm, messages, context):
        ab = arm in ("C+", "C-")
        params = dict(model=MODEL, messages=messages, temperature=0, stream=False,
                      max_tokens=4 if ab else (256 if arm.startswith("A3") else 16))
        if ab:
            params.update(logprobs=True, top_logprobs=20)
        if arm in ("B+", "B-"):
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "rating", "strict": True,
                                "schema": {"type": "integer", "minimum": 0, "maximum": 100}},
            }
        key = digest([self.version, URL, RETURNED, arm, params, context])
        rows = self.db.execute("SELECT status,response FROM attempts WHERE key=? ORDER BY id", (key,)).fetchall()
        if rows and rows[-1][1]:
            return json.loads(rows[-1][1])
        retry = (408, 429, 500, 502, 503, 504, -1)
        require(not rows or rows[-1][0] in retry, "unresolved or permanent failure")
        for attempt in range(len(rows), 3):
            start = time.monotonic()
            row = self.db.execute("INSERT INTO attempts(key,arm,started,cost) VALUES(?,?,?,0)",
                                  (key, arm, time.time())).lastrowid
            status, tokens, result, delay = -1, None, None, 10*(2**attempt)
            try:
                response = self.client.post(URL + "/chat/completions", json=params,
                                            headers={"Authorization": "Bearer " + self.secret})
                status = response.status_code
                if status == 200:
                    data = response.json()
                    tokens = data.get("usage", {}).get("total_tokens")
                    require(data.get("model") == RETURNED, "backend changed")
                    choice = data["choices"][0]
                    result = dict(content=choice["message"]["content"], logprobs=choice.get("logprobs"),
                                  model=RETURNED, usage=data.get("usage"), finish=choice.get("finish_reason"))
                elif status == 429:
                    delay = max(60, int(response.headers.get("Retry-After", "60")))
            except httpx.TransportError:
                status = -1
            finally:
                self.db.execute("UPDATE attempts SET elapsed=?,status=?,tokens=?,response=? WHERE id=?",
                                (time.monotonic()-start, status, tokens, json.dumps(result) if result else None, row))
            if result:
                return result
            require(status in retry, f"school API stopped, status {status}")
            if attempt < 2:
                self.wait(delay)
        raise RuntimeError("attempt budget exhausted")
