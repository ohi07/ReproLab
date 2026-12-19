"""One transaction per API operation. Serialize writers per run on PostgreSQL."""

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

DDL = """
CREATE TABLE IF NOT EXISTS datasets (project TEXT PRIMARY KEY, fingerprint TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS variants (project TEXT, name TEXT, config TEXT NOT NULL, PRIMARY KEY(project,name));
CREATE TABLE IF NOT EXISTS budgets (project TEXT, name TEXT, epochs INTEGER NOT NULL, PRIMARY KEY(project,name));
CREATE TABLE IF NOT EXISTS runs (
 id TEXT PRIMARY KEY, project TEXT NOT NULL, name TEXT NOT NULL, seed BIGINT NOT NULL,
 epochs INTEGER NOT NULL, status TEXT NOT NULL, fingerprint TEXT, config TEXT,
 sessions TEXT NOT NULL, writer TEXT, updated TEXT NOT NULL,
 UNIQUE(project,name,seed)
);
CREATE TABLE IF NOT EXISTS metrics (
 run_id TEXT REFERENCES runs(id), epoch INTEGER NOT NULL, payload TEXT NOT NULL,
 PRIMARY KEY(run_id,epoch)
);
CREATE TABLE IF NOT EXISTS checkpoints (
 id TEXT PRIMARY KEY, run_id TEXT REFERENCES runs(id), epoch INTEGER NOT NULL,
 sha256 TEXT NOT NULL, bytes BIGINT NOT NULL, created TEXT NOT NULL,
 UNIQUE(run_id,epoch)
);
"""


class Store:
    def __init__(self):
        self.root = Path(os.getenv("REPROLAB_HOME", ".reprolab")).resolve()
        self.root.mkdir(exist_ok=True, parents=True)
        self.url = os.getenv("DATABASE_URL")
        self.integrity = sqlite3.IntegrityError
        if self.url:
            import psycopg

            self.integrity = psycopg.IntegrityError
        with self.tx(True) as q:
            for statement in DDL.strip().strip(";").split(";"):
                q(statement)

    @contextmanager
    def tx(self, write=False):
        if self.url:
            import psycopg
            from psycopg.rows import dict_row

            conn = psycopg.connect(self.url, row_factory=dict_row)
        else:
            conn = sqlite3.connect(self.root / "lab.db", timeout=20)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
        try:
            if not self.url:
                conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            elif not write:
                conn.execute(
                    "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"
                )

            def execute(sql, *args):
                if self.url:
                    sql = sql.replace("?", "%s")
                return conn.execute(sql, args)

            yield execute
            conn.commit()
        finally:
            conn.close()

    def run(self, q, rid, lock=False):
        extra = " FOR UPDATE" if self.url and lock else ""
        row = q("SELECT * FROM runs WHERE id=?" + extra, rid).fetchone()
        return dict(row) if row else None
