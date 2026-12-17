"""Resume after a logged outage, preserving every attempt and successful key."""
import fcntl
import runpy
import sqlite3
import sys
import time
from pathlib import Path

import httpx

from skinguard.replay.gateway import URL, PROXY
from skinguard.replay.base import ROOT, require

out = ROOT / "joint"


def resume():
    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = sqlite3.connect(out/"ledger.sqlite")
        key, status, ts = db.execute("select key,status,started from attempts order by id desc limit 1").fetchone()
        require(status in (-1,408,429,500,502,503,504), "not a transport outage")
        rows = db.execute("select * from attempts where key=?", (key,)).fetchall()
        require(len(rows)==3 and all(r[5] in (-1,408,429,500,502,503,504) and not r[8] for r in rows),
                "not an exhausted transient failure")
        time.sleep(max(0, ts+300-time.time()))
        with httpx.Client(proxy=PROXY, trust_env=False, timeout=20, follow_redirects=False) as client:
            for i in range(48):
                try:
                    r = client.get(URL)
                    print("TLS probe", r.status_code, flush=True)
                    if r.status_code in (200,301,302,401,403,404,405):
                        break
                except httpx.TransportError as error:
                    print("TLS probe", type(error).__name__, flush=True)
                time.sleep(min(600, 60*2**i))
            else:
                raise RuntimeError("network still unavailable")
        # Preserve the original database and all original row IDs in the archive.
        with sqlite3.connect(out/f"outage-{rows[-1][0]}.sqlite") as snapshot:
            db.backup(snapshot)
        with db:
            db.execute("create table if not exists outages as select * from attempts where 0")
            db.execute("insert into outages select * from attempts where key=?", (key,))
            require(db.execute("select count(*) from outages where key=?", (key,)).fetchone()[0] <= 9,
                    "recovery limit")
            db.execute("delete from attempts where key=? and response is null", (key,))
        db.close()
    print("Resuming same request with unchanged configuration", flush=True)


if __name__ == "__main__":
    while True:
        resume()
        sys.argv = ["evidence", "full"]
        try:
            runpy.run_module("skinguard.replay.evidence", run_name="__main__")
            break
        except RuntimeError as exc:
            if str(exc) != "attempt budget exhausted":
                raise
