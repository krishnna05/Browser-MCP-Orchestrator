"""Single local process, short transactions on thread-owned connections."""

import asyncio
import os
import sqlite3
from contextlib import closing
from pathlib import Path

SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE executions (
    execution_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    lifecycle TEXT NOT NULL,
    workflow_status TEXT,
    execution_mode TEXT NOT NULL,
    strategy TEXT,
    execution_type TEXT,
    metrics TEXT
);
CREATE INDEX by_time ON executions(started_at, execution_id);
CREATE INDEX by_status ON executions(workflow_status, started_at);
CREATE TABLE model_invocations (
    invocation_id TEXT PRIMARY KEY,
    execution_id TEXT NOT NULL REFERENCES executions ON DELETE CASCADE,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    agent_role TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX by_execution ON model_invocations(execution_id);
CREATE INDEX by_model ON model_invocations(provider, model, execution_id);
CREATE INDEX by_role ON model_invocations(agent_role);
CREATE TABLE worker_results (
    execution_id TEXT NOT NULL REFERENCES executions ON DELETE CASCADE,
    worker_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY(execution_id, worker_id)
);
CREATE TABLE execution_reports (
    execution_id TEXT PRIMARY KEY REFERENCES executions ON DELETE CASCADE,
    preview TEXT NOT NULL,
    report TEXT NOT NULL
);
PRAGMA application_id = 1112363088;
PRAGMA user_version = 1;
COMMIT;
"""


async def offload(function, *args):
    task = asyncio.create_task(asyncio.to_thread(function, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.gather(task, return_exceptions=True)
        raise


class Database:
    def __init__(self, path: Path):
        self.path = path
        self.owner = None
        self.ready = False

    def _run(self, function, *args):
        if self.owner is None:
            raise sqlite3.OperationalError("History is closed")
        with closing(sqlite3.connect(self.path, timeout=1)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            return function(db, *args)

    async def run(self, function, *args):
        if not self.ready:
            raise sqlite3.OperationalError("History unavailable")
        return await offload(self._run, function, *args)

    def _open(self, recover):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.owner = Path(str(self.path) + ".lock").open("a+b")
        self.owner.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(self.owner.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.owner, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def initialize(db):
            version = db.execute("PRAGMA user_version").fetchone()[0]
            identity = db.execute("PRAGMA application_id").fetchone()[0]
            if not version and not identity and not db.execute("SELECT 1 FROM sqlite_master").fetchone():
                db.executescript(SCHEMA)
            elif (identity, version) != (1112363088, 1):
                raise sqlite3.DatabaseError("Unsupported history database")
            db.execute("PRAGMA journal_mode = WAL")
            db.execute("UPDATE executions SET lifecycle='INTERRUPTED' WHERE lifecycle IN ('STARTED','RUNNING')")
            recover(db)

        self._run(initialize)

    async def open(self, recover):
        if not self.ready:
            try:
                await offload(self._open, recover)
                self.ready = True
            except BaseException:
                self.close()
                raise

    def close(self):
        self.ready = False
        if self.owner:
            self.owner.close()
            self.owner = None
