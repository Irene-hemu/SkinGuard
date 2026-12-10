"""Persistent single-host state and transactional write receipts."""
import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


def uid():
    return uuid4().hex


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


class Problem(Exception):
    def __init__(self, code, detail, status=409):
        super().__init__(detail)
        self.code, self.detail, self.status = code, detail, status


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(exist_ok=True, parents=True, mode=0o700)
        self.path = self.root / "state.sqlite"
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
            CREATE TABLE IF NOT EXISTS objects (
              type TEXT NOT NULL, id TEXT NOT NULL, value TEXT NOT NULL,
              PRIMARY KEY(type,id)
            );
            CREATE TABLE IF NOT EXISTS events (
              id INTEGER PRIMARY KEY AUTOINCREMENT, subject TEXT,
              kind TEXT, data TEXT, timestamp REAL
            );
            CREATE TABLE IF NOT EXISTS receipts (
              operation TEXT, key TEXT, request TEXT, response TEXT,
              PRIMARY KEY(operation,key)
            );
            """)

    @contextmanager
    def connect(self, write=False):
        db = sqlite3.connect(self.path, timeout=20)
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def get(db, kind, id_):
        row = db.execute("SELECT value FROM objects WHERE type=? AND id=?", (kind, id_)).fetchone()
        if not row:
            raise Problem("NOT_FOUND", "找不到记录", 404)
        return json.loads(row[0])

    @staticmethod
    def list(db, kind):
        return [json.loads(row[0]) for row in db.execute(
            "SELECT value FROM objects WHERE type=? ORDER BY rowid", (kind,)
        )]

    @staticmethod
    def put(db, kind, item):
        db.execute("INSERT INTO objects VALUES (?,?,?) ON CONFLICT(type,id) DO UPDATE SET value=excluded.value",
                   (kind, item["id"], encode(item)))

    @staticmethod
    def event(db, subject, kind, **data):
        db.execute("INSERT INTO events(subject,kind,data,timestamp) VALUES (?,?,?,?)",
                   (subject, kind, encode(data), time.time()))

    def mutate(self, operation, key, payload, callback):
        if not key or len(key) > 200:
            raise Problem("IDEMPOTENCY_KEY_REQUIRED", "写操作需要幂等键", 400)
        request = encode(payload)
        with self.connect(write=True) as db:
            row = db.execute("SELECT request,response FROM receipts WHERE operation=? AND key=?",
                             (operation, key)).fetchone()
            if row:
                if row[0] != request:
                    raise Problem("IDEMPOTENCY_CONFLICT", "该幂等键已对应其他请求")
                return json.loads(row[1])
            result = callback(db)
            db.execute("INSERT INTO receipts VALUES (?,?,?,?)",
                       (operation, key, request, encode(result)))
            return result

    def events(self, subject, after):
        with self.connect() as db:
            return [{"id": row[0], "kind": row[1], "data": json.loads(row[2]), "timestamp": row[3]}
                    for row in db.execute("""SELECT id,kind,data,timestamp FROM events
                      WHERE subject=? AND id>? ORDER BY id LIMIT 500""", (subject, after))]
