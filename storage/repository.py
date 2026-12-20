"""Privacy allowlists and transactional history operations."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from orchestration.cost import Invocation
from orchestration.state import ExecutionResult, WorkflowStatus
from orchestration.telemetry import redact

from .database import Database

METRICS = {
    "finished_at", "duration_ms", "collection_duration_ms", "iteration_count", "model_call_count",
    "tool_call_count", "retry_count", "model_usage", "cost_summary", "budget_summary",
    "peak_active_workers", "planned_task_count", "completed_task_count", "skipped_task_count",
    "failed_task_count", "verification_metrics",
}
WORKER = {"worker_id", "task_id", "status", "duration_ms", "error_category",
          "model_call_count", "tool_call_count", "retry_count"}
ACTIVE = ("STARTED", "RUNNING")


def filters(values: dict) -> tuple[str, list]:
    clauses, args = ["1"], []
    for name in ("workflow_status", "execution_mode", "strategy", "execution_type", "execution_id"):
        if values.get(name):
            clauses.append(f"e.{name}=?")
            args.append(values[name])
    if values.get("start_date"):
        clauses.append("e.started_at>=?")
        args.append(str(values["start_date"]))
    if values.get("end_date"):
        clauses.append("e.started_at<?")
        args.append(str(values["end_date"] + timedelta(days=1)))
    if values.get("provider") or values.get("model"):
        conditions = ["i.execution_id=e.execution_id"]
        for name in ("provider", "model"):
            if values.get(name):
                conditions.append(f"i.{name}=?")
                args.append(values[name])
        clauses.append("EXISTS (SELECT 1 FROM model_invocations i WHERE " + " AND ".join(conditions) + ")")
    return " AND ".join(clauses), args


def unpack(row):
    item = dict(row)
    item.update(json.loads(item.pop("metrics") or "{}"))
    item["report_available"] = item.get("preview") is not None
    item["persistence_status"] = "RECORDED"
    return item


def insert_call(db, call: Invocation):
    inserted = db.execute(
        """INSERT INTO model_invocations VALUES (?,?,?,?,?,?)
           ON CONFLICT(invocation_id) DO NOTHING""",
        (call.invocation_id, call.execution_id, call.provider, call.model, call.agent_role, call.model_dump_json()),
    )
    if not inserted.rowcount:
        stored = db.execute("SELECT payload FROM model_invocations WHERE invocation_id=?",
                            (call.invocation_id,)).fetchone()
        if json.loads(stored[0]) != call.model_dump(mode="json"):
            raise ValueError("Invocation snapshot mismatch")


def calls_for(db, where, args):
    sql = f"""SELECT c.payload FROM model_invocations c JOIN executions e USING(execution_id)
              WHERE {where} ORDER BY c.rowid"""
    for row in db.execute(sql, args):
        yield json.loads(row[0])


class Repository:
    def __init__(self, path: Path, *, full=False, days=30, limit=1000):
        self.db = Database(path)
        self.full, self.days, self.limit = full, days, limit

    async def open(self):
        await self.db.open(self.prune)

    def prune(self, db):
        cutoff = (datetime.now(timezone.utc) - timedelta(days=self.days)).isoformat()
        db.execute("""DELETE FROM executions WHERE lifecycle NOT IN ('STARTED','RUNNING')
                      AND (started_at < ? OR execution_id IN (
                        SELECT execution_id FROM executions WHERE lifecycle NOT IN ('STARTED','RUNNING')
                        ORDER BY started_at DESC,execution_id DESC LIMIT -1 OFFSET ?))""", (cutoff, self.limit))

    async def start(self, key, started, mode):
        def register(db):
            db.execute("""INSERT INTO executions(execution_id,started_at,execution_mode,lifecycle)
                          VALUES(?,?,?,'STARTED') ON CONFLICT(execution_id) DO NOTHING""", (key, started, mode))

        await self.db.run(register)

    async def running(self, key: str):
        def mark(db):
            db.execute("UPDATE executions SET lifecycle='RUNNING' WHERE execution_id=? AND lifecycle='STARTED'", (key,))

        await self.db.run(mark)

    async def checkpoint(self, call: Invocation):
        def save(db):
            changed = db.execute("""UPDATE executions SET lifecycle='RUNNING'
                                    WHERE execution_id=? AND lifecycle IN ('STARTED','RUNNING')""",
                                 (call.execution_id,))
            if changed.rowcount:
                insert_call(db, call)

        await self.db.run(save)

    async def finish(self, result: ExecutionResult, category: str | None = None):
        def commit(db):
            key = result.execution_id
            cancelled = category == "cancelled"
            metrics = result.model_dump(mode="json", include=METRICS)
            metrics.update(termination_reason=category or result.workflow_status.value,
                           worker_count=len(result.worker_results), conflict_count=len(result.conflicts),
                           source_count=result.verification_metrics.unique_source_count)
            if result.complexity:
                metrics.update(result.complexity.model_dump(mode="json", include={"complexity_score", "complexity_level"}))
            changed = db.execute(
                """UPDATE executions SET lifecycle=?,workflow_status=?,strategy=?,execution_type=?,metrics=?
                   WHERE execution_id=? AND lifecycle IN ('STARTED','RUNNING')""",
                ("CANCELLED" if cancelled else "FINISHED", None if cancelled else result.workflow_status.value,
                 result.strategy, result.execution_type, json.dumps(metrics), key),
            )
            if not changed.rowcount:
                row = db.execute("SELECT lifecycle FROM executions WHERE execution_id=?", (key,)).fetchone()
                if not row or row[0] == "INTERRUPTED":
                    raise ValueError("Execution not registered")
                return
            for call in result.invocations:
                if call.execution_id != key:
                    raise ValueError("Unexpected invocation owner")
                insert_call(db, call)
            count = db.execute("SELECT count(*) FROM model_invocations WHERE execution_id=?", (key,)).fetchone()[0]
            if count != result.model_call_count:
                raise ValueError("Incomplete invocation accounting")
            for worker in result.worker_results:
                payload = worker.model_dump(include=WORKER)
                payload["evidence_count"] = len(worker.evidence)
                db.execute("INSERT INTO worker_results VALUES(?,?,?)", (key, worker.worker_id, json.dumps(payload)))
            if (self.full and not cancelled and result.final_report
                    and result.workflow_status != WorkflowStatus.HUMAN_REVIEW_REQUIRED):
                db.execute("INSERT INTO execution_reports VALUES(?,?,?)",
                           (key, redact(result.objective)[:180], redact(result.final_report)[:65536]))
            self.prune(db)

        await self.db.run(commit)

    async def cancel(self, result: ExecutionResult):
        """A disconnect can race the final commit on the database thread."""
        def mark(db):
            key = result.execution_id
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT metrics FROM executions WHERE execution_id=?", (key,)).fetchone()
            if row:
                metrics = json.loads(row[0] or "{}")
                if metrics.get("finished_at", result.finished_at) == result.finished_at:
                    metrics["termination_reason"] = "cancelled"
                    db.execute("""UPDATE executions SET lifecycle='CANCELLED',workflow_status=NULL,metrics=?
                                  WHERE execution_id=?""", (json.dumps(metrics), key))
                    db.execute("DELETE FROM execution_reports WHERE execution_id=?", (key,))

        await self.db.run(mark)

    async def history(self, values: dict, page: int, size: int):
        def read(db):
            db.execute("BEGIN")
            where, args = filters(values)
            total = db.execute(f"SELECT count(*) FROM executions e WHERE {where}", args).fetchone()[0]
            sql = f"""SELECT e.*,r.preview FROM executions e
                      LEFT JOIN execution_reports r ON e.execution_id=r.execution_id AND ?
                      WHERE {where} ORDER BY e.started_at DESC,e.execution_id DESC LIMIT ? OFFSET ?"""
            items = [unpack(row) for row in db.execute(sql, [self.full, *args, size, size * (page - 1)])]
            return dict(items=items, total=total, page=page, page_size=size)

        return await self.db.run(read)

    async def detail(self, key: str, usage=False):
        def read(db):
            db.execute("BEGIN")
            row = db.execute("""SELECT e.*,r.preview,r.report FROM executions e
                                LEFT JOIN execution_reports r ON e.execution_id=r.execution_id AND ?
                                WHERE e.execution_id=?""", (self.full, key)).fetchone()
            if not row:
                return None
            if usage:
                from .analytics import breakdown
                calls = list(calls_for(db, "e.execution_id=?", [key]))
                return dict(execution_id=key, invocations=calls, agents=breakdown(calls, "agents"))
            item = unpack(row)
            item["worker_results"] = [json.loads(w[0]) for w in db.execute(
                "SELECT payload FROM worker_results WHERE execution_id=? ORDER BY worker_id", (key,))]
            return item

        return await self.db.run(read)

    async def delete(self, key):
        def remove(db):
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT lifecycle FROM executions WHERE execution_id=?", (key,)).fetchone()
            if not row:
                return "missing"
            if row[0] in ACTIVE:
                return "active"
            db.execute("DELETE FROM executions WHERE execution_id=?", (key,))
            return "deleted"

        return await self.db.run(remove)

    async def analytics(self, name, dates):
        from .analytics import aggregate

        def read(db):
            db.execute("BEGIN")
            where, args = filters(dates)
            runs = []
            if name not in ("models", "agents"):
                rows = db.execute(f"SELECT e.* FROM executions e WHERE {where} ORDER BY started_at", args)
                runs = [unpack(row) for row in rows]
            return aggregate(name, runs, calls_for(db, where, args))

        return await self.db.run(read)
