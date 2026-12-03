"""
CallTune Stage 3D-B1: persistent, fail-closed approval ledger.

This module records human approval decisions for the two registered write
tools. It deliberately does NOT execute tools, create/update tickets, import
the model, or integrate with the existing execution orchestrator.

The caller must first pass a write request through ToolRuntime/PolicyEngine.
Approver identities must come from trusted host configuration, never model
output or request arguments.
"""
from __future__ import annotations

import hashlib
import json
from contextlib import closing
import math
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Callable, Iterable, Optional


APPROVABLE_TOOLS = frozenset({"create_ticket", "update_ticket"})
TERMINAL_STATUSES = frozenset({"approved", "rejected", "expired"})
VALID_STATUSES = frozenset({"pending", *TERMINAL_STATUSES})
SCHEMA_VERSION = 1
MAX_ARGUMENT_BYTES = 64 * 1024
MAX_PRINCIPAL_LENGTH = 128
MAX_IDEMPOTENCY_KEY_LENGTH = 128
MAX_COMMENT_LENGTH = 500
MAX_TTL_SECONDS = 24 * 60 * 60


class ApprovalLedgerError(Exception):
    """Base exception for approval ledger failures."""


class ApprovalConfigurationError(ApprovalLedgerError):
    """Raised when trusted approval configuration is invalid."""


class InvalidApprovalRequest(ApprovalLedgerError):
    """Raised when a proposed approval request is malformed."""


class ApprovalNotFound(ApprovalLedgerError):
    """Raised when an approval request does not exist."""


class InvalidApprovalTransition(ApprovalLedgerError):
    """Raised when a terminal approval request is changed again."""


class UnauthorizedApprover(ApprovalLedgerError):
    """Raised when an actor is not an authorized, independent approver."""


class IdempotencyConflict(ApprovalLedgerError):
    """Raised when an idempotency key is reused for different request data."""


def _normalize_principal(value: str, field_name: str) -> str:
    if not isinstance(value, str):
        raise InvalidApprovalRequest(f"{field_name} must be a string")
    normalized = value.strip()
    if (
        not normalized
        or len(normalized) > MAX_PRINCIPAL_LENGTH
        or any(ord(char) < 32 or ord(char) == 127 for char in normalized)
    ):
        raise InvalidApprovalRequest(f"{field_name} is invalid")
    return normalized


def _validate_json_tree(value, active_ids=None, depth=0):
    """Reject non-JSON values, non-string object keys, cycles and deep trees."""
    if active_ids is None:
        active_ids = set()
    if depth > 32:
        raise InvalidApprovalRequest("arguments exceed maximum nesting depth")

    if value is None or type(value) in (str, bool, int):
        return

    if type(value) is float:
        if not math.isfinite(value):
            raise InvalidApprovalRequest("arguments contain a non-finite number")
        return

    if type(value) is list:
        marker = id(value)
        if marker in active_ids:
            raise InvalidApprovalRequest("arguments contain a circular reference")
        active_ids.add(marker)
        try:
            for item in value:
                _validate_json_tree(item, active_ids, depth + 1)
        finally:
            active_ids.remove(marker)
        return

    if type(value) is dict:
        marker = id(value)
        if marker in active_ids:
            raise InvalidApprovalRequest("arguments contain a circular reference")
        active_ids.add(marker)
        try:
            for key, item in value.items():
                if not isinstance(key, str):
                    raise InvalidApprovalRequest("argument object keys must be strings")
                _validate_json_tree(item, active_ids, depth + 1)
        finally:
            active_ids.remove(marker)
        return

    raise InvalidApprovalRequest("arguments contain a non-JSON value")


def _canonical_arguments(arguments: dict) -> tuple[str, str]:
    if not isinstance(arguments, dict):
        raise InvalidApprovalRequest("arguments must be an object")

    _validate_json_tree(arguments)

    try:
        serialized = json.dumps(
            arguments,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        encoded = serialized.encode("utf-8")
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise InvalidApprovalRequest("arguments cannot be serialized safely") from exc

    if len(encoded) > MAX_ARGUMENT_BYTES:
        raise InvalidApprovalRequest("arguments exceed the storage size limit")

    digest = hashlib.sha256(encoded).hexdigest()
    return serialized, digest


class ApprovalLedger:
    """
    SQLite-backed approval state store.

    State transitions:
        pending -> approved
        pending -> rejected
        pending -> expired

    No transition exists out of a terminal state. `approved` records a human
    decision only; this class has no execution method.
    """

    def __init__(
        self,
        db_path,
        approver_ids: Iterable[str],
        clock_ms: Optional[Callable[[], int]] = None,
        max_ttl_seconds: int = MAX_TTL_SECONDS,
    ):
        if str(db_path) == ":memory:":
            raise ApprovalConfigurationError(
                "A file-backed SQLite database is required for restart persistence"
            )

        if type(max_ttl_seconds) is not int or not (1 <= max_ttl_seconds <= MAX_TTL_SECONDS):
            raise ApprovalConfigurationError("max_ttl_seconds is invalid")

        if isinstance(approver_ids, (str, bytes)):
            raise ApprovalConfigurationError("approver_ids must be an iterable of identities")

        try:
            normalized_approvers = {
                _normalize_principal(value, "approver_id")
                for value in approver_ids
            }
        except TypeError as exc:
            raise ApprovalConfigurationError("approver_ids is invalid") from exc

        if not normalized_approvers:
            raise ApprovalConfigurationError("at least one trusted approver is required")

        self.approver_ids = frozenset(normalized_approvers)
        self.max_ttl_seconds = max_ttl_seconds
        self.clock_ms = clock_ms or (lambda: time.time_ns() // 1_000_000)

        try:
            self.db_path = Path(db_path).expanduser().resolve()
        except (TypeError, OSError) as exc:
            raise ApprovalConfigurationError("database path is invalid") from exc

        if self.db_path.exists() and self.db_path.is_dir():
            raise ApprovalConfigurationError("database path points to a directory")

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_database()

    def _now_ms(self) -> int:
        value = self.clock_ms()
        if type(value) is not int or value < 0:
            raise ApprovalConfigurationError("clock_ms must return a non-negative integer")
        return value

    def _connect(self):
        connection = sqlite3.connect(
            str(self.db_path),
            timeout=5.0,
            isolation_level=None,
        )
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
                    raise ApprovalConfigurationError(
                        "approval database schema is newer than this application"
                    )
                if version == 0:
                    connection.executescript(
                        """
                        CREATE TABLE IF NOT EXISTS approval_requests (
                            request_id TEXT PRIMARY KEY,
                            tool_name TEXT NOT NULL
                                CHECK (tool_name IN ('create_ticket', 'update_ticket')),
                            arguments_json TEXT NOT NULL,
                            arguments_sha256 TEXT NOT NULL,
                            requested_by TEXT NOT NULL,
                            status TEXT NOT NULL
                                CHECK (status IN ('pending', 'approved', 'rejected', 'expired')),
                            created_at_ms INTEGER NOT NULL,
                            expires_at_ms INTEGER NOT NULL,
                            decided_at_ms INTEGER,
                            decided_by TEXT,
                            decision_comment TEXT,
                            idempotency_key TEXT UNIQUE,
                            version INTEGER NOT NULL DEFAULT 0,
                            CHECK (expires_at_ms > created_at_ms)
                        );

                        CREATE INDEX IF NOT EXISTS idx_approval_pending_expiry
                            ON approval_requests(status, expires_at_ms);

                        CREATE TABLE IF NOT EXISTS approval_events (
                            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                            request_id TEXT NOT NULL
                                REFERENCES approval_requests(request_id) ON DELETE RESTRICT,
                            event_type TEXT NOT NULL
                                CHECK (event_type IN ('requested', 'approved', 'rejected', 'expired')),
                            actor_id TEXT NOT NULL,
                            occurred_at_ms INTEGER NOT NULL,
                            details_json TEXT NOT NULL
                        );

                        CREATE INDEX IF NOT EXISTS idx_approval_events_request
                            ON approval_events(request_id, event_id);

                        CREATE TRIGGER IF NOT EXISTS approval_events_no_update
                        BEFORE UPDATE ON approval_events
                        BEGIN
                            SELECT RAISE(ABORT, 'approval events are append-only');
                        END;

                        CREATE TRIGGER IF NOT EXISTS approval_events_no_delete
                        BEFORE DELETE ON approval_events
                        BEGIN
                            SELECT RAISE(ABORT, 'approval events are append-only');
                        END;

                        PRAGMA user_version = 1;
                        """
                    )
                elif version != SCHEMA_VERSION:
                    raise ApprovalConfigurationError("unsupported approval database schema")
        except sqlite3.Error as exc:
            raise ApprovalConfigurationError("approval database initialization failed") from exc

    @staticmethod
    def _insert_event(connection, request_id, event_type, actor_id, occurred_at_ms, details):
        connection.execute(
            """
            INSERT INTO approval_events
                (request_id, event_type, actor_id, occurred_at_ms, details_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                request_id,
                event_type,
                actor_id,
                occurred_at_ms,
                json.dumps(details, ensure_ascii=True, sort_keys=True, separators=(",", ":")),
            ),
        )

    @staticmethod
    def _row_to_record(row):
        return {
            "request_id": row["request_id"],
            "tool_name": row["tool_name"],
            "arguments": json.loads(row["arguments_json"]),
            "arguments_sha256": row["arguments_sha256"],
            "requested_by": row["requested_by"],
            "status": row["status"],
            "created_at_ms": row["created_at_ms"],
            "expires_at_ms": row["expires_at_ms"],
            "decided_at_ms": row["decided_at_ms"],
            "decided_by": row["decided_by"],
            "decision_comment": row["decision_comment"],
            "idempotency_key": row["idempotency_key"],
            "version": row["version"],
        }

    def create_request(
        self,
        tool_name: str,
        arguments: dict,
        requested_by: str,
        expires_in_seconds: int = 900,
        idempotency_key: Optional[str] = None,
    ) -> dict:
        """Persist a validated write request as pending; never execute it."""
        if not isinstance(tool_name, str) or tool_name not in APPROVABLE_TOOLS:
            raise InvalidApprovalRequest("tool is not an approvable registered write tool")

        requester = _normalize_principal(requested_by, "requested_by")
        if type(expires_in_seconds) is not int or not (
            1 <= expires_in_seconds <= self.max_ttl_seconds
        ):
            raise InvalidApprovalRequest("expires_in_seconds is outside the allowed range")

        if idempotency_key is not None:
            if not isinstance(idempotency_key, str):
                raise InvalidApprovalRequest("idempotency_key must be a string")
            idempotency_key = idempotency_key.strip()
            if (
                not idempotency_key
                or len(idempotency_key) > MAX_IDEMPOTENCY_KEY_LENGTH
                or any(ord(char) < 32 or ord(char) == 127 for char in idempotency_key)
            ):
                raise InvalidApprovalRequest("idempotency_key is invalid")

        arguments_json, arguments_hash = _canonical_arguments(arguments)
        now = self._now_ms()
        expires_at = now + expires_in_seconds * 1000
        request_id = uuid.uuid4().hex

        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")

            if idempotency_key is not None:
                existing = connection.execute(
                    "SELECT * FROM approval_requests WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
                if existing is not None:
                    same_request = (
                        existing["tool_name"] == tool_name
                        and existing["arguments_sha256"] == arguments_hash
                        and existing["requested_by"] == requester
                    )
                    if not same_request:
                        raise IdempotencyConflict(
                            "idempotency key was already used for different request data"
                        )
                    record = self._row_to_record(existing)
                    connection.commit()
                    record["created"] = False
                    return record

            connection.execute(
                """
                INSERT INTO approval_requests (
                    request_id, tool_name, arguments_json, arguments_sha256,
                    requested_by, status, created_at_ms, expires_at_ms,
                    idempotency_key
                ) VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?)
                """,
                (
                    request_id,
                    tool_name,
                    arguments_json,
                    arguments_hash,
                    requester,
                    now,
                    expires_at,
                    idempotency_key,
                ),
            )
            self._insert_event(
                connection,
                request_id,
                "requested",
                requester,
                now,
                {
                    "tool_name": tool_name,
                    "arguments_sha256": arguments_hash,
                    "expires_at_ms": expires_at,
                },
            )
            row = connection.execute(
                "SELECT * FROM approval_requests WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            connection.commit()
            record = self._row_to_record(row)
            record["created"] = True
            return record
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _decide(self, request_id, approver_id, target_status, comment=None):
        if (
            not isinstance(request_id, str)
            or not request_id.strip()
            or len(request_id) > 64
        ):
            raise InvalidApprovalRequest("request_id is invalid")

        approver = _normalize_principal(approver_id, "approver_id")
        if approver not in self.approver_ids:
            raise UnauthorizedApprover("actor is not in the trusted approver allowlist")

        if comment is not None:
            if not isinstance(comment, str) or len(comment) > MAX_COMMENT_LENGTH:
                raise InvalidApprovalRequest("decision comment is invalid")
            if any(ord(char) < 32 and char not in "\t\n\r" for char in comment):
                raise InvalidApprovalRequest("decision comment contains control characters")

        now = self._now_ms()
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM approval_requests WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if row is None:
                raise ApprovalNotFound("approval request does not exist")

            if row["requested_by"] == approver:
                raise UnauthorizedApprover("requester cannot approve or reject their own request")

            if row["status"] != "pending":
                raise InvalidApprovalTransition(
                    f"request is already in terminal state: {row['status']}"
                )

            if now >= row["expires_at_ms"]:
                connection.execute(
                    """
                    UPDATE approval_requests
                    SET status = 'expired', decided_at_ms = ?, decided_by = 'system',
                        decision_comment = NULL, version = version + 1
                    WHERE request_id = ? AND status = 'pending'
                    """,
                    (now, request_id),
                )
                self._insert_event(
                    connection,
                    request_id,
                    "expired",
                    "system",
                    now,
                    {"trigger": "decision_attempt", "attempted_actor": approver},
                )
            else:
                cursor = connection.execute(
                    """
                    UPDATE approval_requests
                    SET status = ?, decided_at_ms = ?, decided_by = ?,
                        decision_comment = ?, version = version + 1
                    WHERE request_id = ? AND status = 'pending'
                    """,
                    (target_status, now, approver, comment, request_id),
                )
                if cursor.rowcount != 1:
                    raise InvalidApprovalTransition("request state changed concurrently")
                self._insert_event(
                    connection,
                    request_id,
                    target_status,
                    approver,
                    now,
                    {"comment": comment},
                )

            updated = connection.execute(
                "SELECT * FROM approval_requests WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            connection.commit()
            return self._row_to_record(updated)
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def approve(self, request_id: str, approver_id: str, comment: Optional[str] = None) -> dict:
        """Record an approval decision. Does not execute the approved request."""
        return self._decide(request_id, approver_id, "approved", comment)

    def reject(self, request_id: str, approver_id: str, comment: Optional[str] = None) -> dict:
        """Record a rejection decision."""
        return self._decide(request_id, approver_id, "rejected", comment)

    def expire_due(self) -> int:
        """Atomically move all overdue pending requests to expired."""
        now = self._now_ms()
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                """
                SELECT request_id FROM approval_requests
                WHERE status = 'pending' AND expires_at_ms <= ?
                ORDER BY created_at_ms, request_id
                """,
                (now,),
            ).fetchall()
            for row in rows:
                request_id = row["request_id"]
                cursor = connection.execute(
                    """
                    UPDATE approval_requests
                    SET status = 'expired', decided_at_ms = ?, decided_by = 'system',
                        decision_comment = NULL, version = version + 1
                    WHERE request_id = ? AND status = 'pending'
                    """,
                    (now, request_id),
                )
                if cursor.rowcount == 1:
                    self._insert_event(
                        connection,
                        request_id,
                        "expired",
                        "system",
                        now,
                        {"trigger": "expiry_sweep"},
                    )
            connection.commit()
            return sum(1 for row in rows)
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def get_request(self, request_id: str) -> dict:
        if (
            not isinstance(request_id, str)
            or not request_id.strip()
            or len(request_id) > 64
        ):
            raise InvalidApprovalRequest("request_id is invalid")
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM approval_requests WHERE request_id = ?",
                (request_id,),
            ).fetchone()
        if row is None:
            raise ApprovalNotFound("approval request does not exist")
        return self._row_to_record(row)

    def list_pending(self, limit: int = 100) -> list[dict]:
        self.expire_due()
        if type(limit) is not int or not (1 <= limit <= 1000):
            raise InvalidApprovalRequest("limit must be between 1 and 1000")
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT * FROM approval_requests
                WHERE status = 'pending'
                ORDER BY created_at_ms, request_id
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def list_events(self, request_id: str) -> list[dict]:
        if (
            not isinstance(request_id, str)
            or not request_id.strip()
            or len(request_id) > 64
        ):
            raise InvalidApprovalRequest("request_id is invalid")
        with closing(self._connect()) as connection:
            exists = connection.execute(
                "SELECT 1 FROM approval_requests WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if exists is None:
                raise ApprovalNotFound("approval request does not exist")
            rows = connection.execute(
                """
                SELECT event_id, request_id, event_type, actor_id,
                       occurred_at_ms, details_json
                FROM approval_events
                WHERE request_id = ?
                ORDER BY event_id
                """,
                (request_id,),
            ).fetchall()
        return [
            {
                "event_id": row["event_id"],
                "request_id": row["request_id"],
                "event_type": row["event_type"],
                "actor_id": row["actor_id"],
                "occurred_at_ms": row["occurred_at_ms"],
                "details": json.loads(row["details_json"]),
            }
            for row in rows
        ]
