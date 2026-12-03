# -*- coding: utf-8 -*-
"""Independent execution-state ledger. Records claims/outcomes only; never executes tools."""
from __future__ import annotations
import json
import re
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Callable, Optional

try:
    from .approval_ledger import _canonical_arguments
except ImportError:
    from approval_ledger import _canonical_arguments

APPROVABLE_TOOLS = frozenset({"create_ticket", "update_ticket"})
VALID_STATUSES = frozenset({"claimed", "succeeded", "failed"})
TERMINAL_STATUSES = frozenset({"succeeded", "failed"})
SCHEMA_VERSION = 1
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ERROR_CODE_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")

class ExecutionLedgerError(Exception):
    pass
class ExecutionConfigurationError(ExecutionLedgerError):
    pass
class ExecutionRequestError(ExecutionLedgerError):
    pass
class ExecutionNotAuthorized(ExecutionLedgerError):
    pass
class ExecutionIntegrityError(ExecutionLedgerError):
    pass
class ExecutionConflict(ExecutionLedgerError):
    pass
class ExecutionNotFound(ExecutionLedgerError):
    pass
class UnauthorizedExecutionWorker(ExecutionLedgerError):
    pass

def _normalize_identity(value, field_name):
    if not isinstance(value, str):
        raise ExecutionRequestError(f"{field_name} must be a string")
    value = value.strip()
    if not value or len(value) > 128 or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ExecutionRequestError(f"{field_name} is invalid")
    return value

def _validate_request_id(value):
    if (not isinstance(value, str) or not value.strip() or len(value) > 64
            or any(ord(c) < 32 or ord(c) == 127 for c in value)):
        raise ExecutionRequestError("request_id is invalid")
    return value

def _validate_sha256(value, field_name):
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ExecutionRequestError(f"{field_name} must be a lowercase SHA256 hex digest")
    return value

class ExecutionLedger:
    """SQLite state store: absent -> claimed -> succeeded|failed.

    Claiming is exclusive under BEGIN IMMEDIATE. A request is claimable only
    after ApprovalLedger reports status=approved and its canonical argument
    digest matches. This class has no method that executes a tool.
    """
    def __init__(self, db_path, approval_ledger, clock_ms: Optional[Callable[[], int]] = None):
        if str(db_path) == ":memory:":
            raise ExecutionConfigurationError("A file-backed SQLite database is required")
        if not callable(getattr(approval_ledger, "get_request", None)):
            raise ExecutionConfigurationError("approval_ledger must provide get_request")
        try:
            self.db_path = Path(db_path).expanduser().resolve()
        except (TypeError, OSError) as exc:
            raise ExecutionConfigurationError("database path is invalid") from exc
        if self.db_path.exists() and self.db_path.is_dir():
            raise ExecutionConfigurationError("database path points to a directory")
        self.approval_ledger = approval_ledger
        self.clock_ms = clock_ms or (lambda: time.time_ns() // 1_000_000)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_database()

    def _now_ms(self):
        value = self.clock_ms()
        if type(value) is not int or value < 0:
            raise ExecutionConfigurationError("clock_ms must return a non-negative integer")
        return value

    def _connect(self):
        connection = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection

    def _initialize_database(self):
        try:
            with closing(self._connect()) as connection:
                connection.execute("PRAGMA journal_mode = WAL")
                version = connection.execute("PRAGMA user_version").fetchone()[0]
                if version > SCHEMA_VERSION:
                    raise ExecutionConfigurationError("execution database schema is newer")
                if version == 0:
                    connection.executescript("""
                        CREATE TABLE IF NOT EXISTS execution_records (
                            execution_id TEXT PRIMARY KEY,
                            approval_request_id TEXT NOT NULL UNIQUE,
                            tool_name TEXT NOT NULL CHECK (tool_name IN ('create_ticket','update_ticket')),
                            arguments_sha256 TEXT NOT NULL CHECK (length(arguments_sha256) = 64),
                            worker_id TEXT NOT NULL,
                            status TEXT NOT NULL CHECK (status IN ('claimed','succeeded','failed')),
                            claimed_at_ms INTEGER NOT NULL,
                            completed_at_ms INTEGER,
                            result_sha256 TEXT,
                            error_code TEXT,
                            version INTEGER NOT NULL DEFAULT 0,
                            CHECK (
                                (status='claimed' AND completed_at_ms IS NULL AND result_sha256 IS NULL AND error_code IS NULL)
                                OR (status='succeeded' AND completed_at_ms IS NOT NULL AND error_code IS NULL)
                                OR (status='failed' AND completed_at_ms IS NOT NULL AND result_sha256 IS NULL AND error_code IS NOT NULL)
                            )
                        );
                        CREATE INDEX IF NOT EXISTS idx_execution_status_claimed
                            ON execution_records(status, claimed_at_ms);
                        CREATE TRIGGER IF NOT EXISTS execution_records_transition_guard
                        BEFORE UPDATE ON execution_records
                        WHEN NOT (
                            OLD.status = 'claimed'
                            AND NEW.status IN ('succeeded', 'failed')
                            AND NEW.execution_id = OLD.execution_id
                            AND NEW.approval_request_id = OLD.approval_request_id
                            AND NEW.tool_name = OLD.tool_name
                            AND NEW.arguments_sha256 = OLD.arguments_sha256
                            AND NEW.worker_id = OLD.worker_id
                            AND NEW.claimed_at_ms = OLD.claimed_at_ms
                            AND NEW.version = OLD.version + 1
                            AND NEW.completed_at_ms IS NOT NULL
                        )
                        BEGIN
                            SELECT RAISE(ABORT, 'invalid execution state transition');
                        END;
                        CREATE TRIGGER IF NOT EXISTS execution_records_no_delete
                        BEFORE DELETE ON execution_records
                        BEGIN
                            SELECT RAISE(ABORT, 'execution records cannot be deleted');
                        END;
                        CREATE TABLE IF NOT EXISTS execution_events (
                            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                            execution_id TEXT NOT NULL REFERENCES execution_records(execution_id) ON DELETE RESTRICT,
                            event_type TEXT NOT NULL CHECK (event_type IN ('claimed','succeeded','failed')),
                            actor_id TEXT NOT NULL,
                            occurred_at_ms INTEGER NOT NULL,
                            details_json TEXT NOT NULL
                        );
                        CREATE INDEX IF NOT EXISTS idx_execution_events_record
                            ON execution_events(execution_id, event_id);
                        CREATE TRIGGER IF NOT EXISTS execution_events_no_update
                        BEFORE UPDATE ON execution_events BEGIN
                            SELECT RAISE(ABORT, 'execution events are append-only');
                        END;
                        CREATE TRIGGER IF NOT EXISTS execution_events_no_delete
                        BEFORE DELETE ON execution_events BEGIN
                            SELECT RAISE(ABORT, 'execution events are append-only');
                        END;
                        PRAGMA user_version = 1;
                    """)
                elif version != SCHEMA_VERSION:
                    raise ExecutionConfigurationError("unsupported execution database schema")
        except sqlite3.Error as exc:
            raise ExecutionConfigurationError("execution database initialization failed") from exc

    @staticmethod
    def _insert_event(connection, execution_id, event_type, actor_id, occurred_at_ms, details):
        details_json = json.dumps(details, ensure_ascii=True, sort_keys=True,
                                  separators=(",", ":"), allow_nan=False)
        connection.execute("""
            INSERT INTO execution_events
                (execution_id,event_type,actor_id,occurred_at_ms,details_json)
            VALUES (?,?,?,?,?)
        """, (execution_id, event_type, actor_id, occurred_at_ms, details_json))

    @staticmethod
    def _row_to_record(row):
        return {key: row[key] for key in (
            "execution_id", "approval_request_id", "tool_name", "arguments_sha256",
            "worker_id", "status", "claimed_at_ms", "completed_at_ms",
            "result_sha256", "error_code", "version")}

    def _load_approved_request(self, request_id):
        request_id = _validate_request_id(request_id)
        try:
            approval = self.approval_ledger.get_request(request_id)
        except Exception as exc:
            raise ExecutionRequestError("approval request could not be loaded") from exc
        if not isinstance(approval, dict):
            raise ExecutionIntegrityError("approval ledger returned an invalid record")
        if approval.get("status") != "approved":
            raise ExecutionNotAuthorized("only an approved request can be claimed")
        tool_name = approval.get("tool_name")
        if not isinstance(tool_name, str) or tool_name not in APPROVABLE_TOOLS:
            raise ExecutionNotAuthorized("request tool is not an approved write tool")
        try:
            _serialized, computed_digest = _canonical_arguments(approval.get("arguments"))
        except Exception as exc:
            raise ExecutionIntegrityError("approved arguments cannot be canonicalized") from exc
        stored_digest = approval.get("arguments_sha256")
        if (not isinstance(stored_digest, str) or not _SHA256_RE.fullmatch(stored_digest)
                or computed_digest != stored_digest):
            raise ExecutionIntegrityError("approved request argument digest mismatch")
        return {"approval_request_id": request_id, "tool_name": tool_name,
                "arguments_sha256": computed_digest}

    def claim(self, request_id, worker_id):
        """Atomically record an exclusive claim. Does not execute the tool."""
        worker = _normalize_identity(worker_id, "worker_id")
        approved = self._load_approved_request(request_id)
        now = self._now_ms()
        execution_id = uuid.uuid4().hex
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT status FROM execution_records WHERE approval_request_id = ?",
                (approved["approval_request_id"],)).fetchone()
            if existing is not None:
                raise ExecutionConflict(f"request already has an execution record: {existing['status']}")
            connection.execute("""
                INSERT INTO execution_records
                    (execution_id,approval_request_id,tool_name,arguments_sha256,worker_id,status,claimed_at_ms)
                VALUES (?,?,?,?,?,'claimed',?)
            """, (execution_id, approved["approval_request_id"], approved["tool_name"],
                  approved["arguments_sha256"], worker, now))
            self._insert_event(connection, execution_id, "claimed", worker, now, {
                "approval_request_id": approved["approval_request_id"],
                "tool_name": approved["tool_name"],
                "arguments_sha256": approved["arguments_sha256"]})
            connection.commit()
        except Exception:
            if connection.in_transaction:
                connection.rollback()
            raise
        finally:
            connection.close()
        return self.get_execution(approved["approval_request_id"])

    def _complete(self, request_id, worker_id, target_status, result_sha256=None, error_code=None):
        request_id = _validate_request_id(request_id)
        worker = _normalize_identity(worker_id, "worker_id")
        if target_status not in TERMINAL_STATUSES:
            raise ExecutionRequestError("invalid terminal execution status")
        if target_status == "succeeded":
            if result_sha256 is not None:
                result_sha256 = _validate_sha256(result_sha256, "result_sha256")
            if error_code is not None:
                raise ExecutionRequestError("succeeded execution cannot have error_code")
        else:
            if result_sha256 is not None:
                raise ExecutionRequestError("failed execution cannot have result_sha256")
            if not isinstance(error_code, str) or not _ERROR_CODE_RE.fullmatch(error_code):
                raise ExecutionRequestError("error_code is invalid")
        now = self._now_ms()
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM execution_records WHERE approval_request_id = ?",
                (request_id,)).fetchone()
            if row is None:
                raise ExecutionNotFound("execution claim does not exist")
            if row["worker_id"] != worker:
                raise UnauthorizedExecutionWorker("only the claiming worker can complete it")
            if row["status"] != "claimed":
                raise ExecutionConflict(f"execution record is already terminal: {row['status']}")
            cursor = connection.execute("""
                UPDATE execution_records
                SET status=?,completed_at_ms=?,result_sha256=?,error_code=?,version=version+1
                WHERE approval_request_id=? AND status='claimed' AND worker_id=?
            """, (target_status, now, result_sha256, error_code, request_id, worker))
            if cursor.rowcount != 1:
                raise ExecutionConflict("execution state changed concurrently")
            self._insert_event(connection, row["execution_id"], target_status, worker, now,
                               {"result_sha256": result_sha256, "error_code": error_code})
            connection.commit()
        except Exception:
            if connection.in_transaction:
                connection.rollback()
            raise
        finally:
            connection.close()
        return self.get_execution(request_id)

    def mark_succeeded(self, request_id, worker_id, result_sha256=None):
        """Record a simulated successful outcome; never executes a real tool."""
        return self._complete(request_id, worker_id, "succeeded", result_sha256=result_sha256)

    def mark_failed(self, request_id, worker_id, error_code="execution_failed"):
        """Record a simulated failed outcome; never executes a real tool."""
        return self._complete(request_id, worker_id, "failed", error_code=error_code)

    def get_execution(self, request_id):
        request_id = _validate_request_id(request_id)
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM execution_records WHERE approval_request_id = ?",
                (request_id,)).fetchone()
        if row is None:
            raise ExecutionNotFound("execution record does not exist")
        return self._row_to_record(row)

    def list_events(self, request_id):
        request_id = _validate_request_id(request_id)
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT execution_id FROM execution_records WHERE approval_request_id = ?",
                (request_id,)).fetchone()
            if row is None:
                raise ExecutionNotFound("execution record does not exist")
            events = connection.execute("""
                SELECT event_id,execution_id,event_type,actor_id,occurred_at_ms,details_json
                FROM execution_events WHERE execution_id=? ORDER BY event_id
            """, (row["execution_id"],)).fetchall()
        return [{"event_id": e["event_id"], "execution_id": e["execution_id"],
                 "event_type": e["event_type"], "actor_id": e["actor_id"],
                 "occurred_at_ms": e["occurred_at_ms"],
                 "details": json.loads(e["details_json"])} for e in events]
