"""Transactional batch state and stable, no-clobber export."""

from __future__ import annotations

import fcntl
import json
import os
import sqlite3
import stat
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from . import SCHEMA
from .manifest import Request, stable

APPLICATION_ID = 0x50475642
DB = "state.sqlite3"
LOCK = ".batch.lock"
STATES = ("pending", "running", "retry", "succeeded", "failed", "uncertain")
TABLES = """
CREATE TABLE IF NOT EXISTS batch (identity TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS requests (
    id TEXT PRIMARY KEY,
    ordinal INTEGER NOT NULL UNIQUE,
    req_hash TEXT NOT NULL,
    modalities TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending','running','retry','succeeded','failed','uncertain')),
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    ready_at REAL NOT NULL DEFAULT 0,
    completed_at TEXT,
    result TEXT,
    error TEXT
);
CREATE INDEX IF NOT EXISTS eligible ON requests(status, ready_at, ordinal);
CREATE TABLE IF NOT EXISTS attempts (
    id TEXT NOT NULL REFERENCES requests(id),
    number INTEGER NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    outcome TEXT NOT NULL CHECK (outcome IN ('running','succeeded','failed','uncertain')),
    error TEXT,
    PRIMARY KEY (id, number)
);
"""


class Busy(RuntimeError):
    pass


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _assert_private(info, *, directory: bool) -> None:
    is_type = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)
    if not is_type or info.st_uid != os.geteuid() or info.st_mode & 0o077 or (not directory and info.st_nlink != 1):
        raise ValueError("batch state requires private, operator-owned directories and files")


def _root(path: Path, create: bool) -> Path:
    try:
        _assert_private(path.lstat(), directory=True)
    except FileNotFoundError:
        if not create:
            raise
        try:
            path.mkdir(mode=0o700)
        except FileExistsError:
            pass
        _assert_private(path.lstat(), directory=True)
    return path.resolve(strict=True)


def _sync_dir(root: Path) -> None:
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def layout(folder: Path, *, write: bool):
    root = _root(folder, create=write)
    lock_fd = None
    db = None
    try:
        if write:
            lock_fd = os.open(root / LOCK, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
            _assert_private(os.fstat(lock_fd), directory=False)
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise Busy("batch already has an active writer") from error
        path = root / DB
        try:
            _assert_private(path.lstat(), directory=False)
        except FileNotFoundError:
            if not write:
                raise
            if set(item.name for item in root.iterdir()) != {LOCK}:
                raise ValueError("initialize a batch in an empty private work directory")
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            os.close(fd)
            _sync_dir(root)
        for suffix in ("-journal", "-wal", "-shm"):
            companion = root / (DB + suffix)
            try:
                _assert_private(companion.lstat(), directory=False)
            except FileNotFoundError:
                pass
        # The work directory is private and sqlite state is never opened through a symlink.
        uri = path.as_uri() + ("?mode=rw" if write else "?mode=ro")
        db = sqlite3.connect(uri, uri=True, timeout=5.0)
        db.row_factory = sqlite3.Row
        application = db.execute("PRAGMA application_id").fetchone()[0]
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if write:
            if application == 0 and version == 0:
                if db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone():
                    raise ValueError("state database belongs to a different application")
                db.execute(f"PRAGMA application_id={APPLICATION_ID}")
            elif application != APPLICATION_ID or version not in (0, SCHEMA):
                raise ValueError("unsupported batch state database")
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA journal_mode=DELETE")
            db.execute("PRAGMA synchronous=FULL")
            db.executescript("BEGIN;\n" + TABLES + f"\nPRAGMA user_version={SCHEMA};\nCOMMIT;")
        else:
            if application != APPLICATION_ID or version != SCHEMA:
                raise ValueError("unsupported batch state database")
            db.execute("PRAGMA query_only=ON")
        yield db
    finally:
        if db is not None:
            db.close()
        if lock_fd is not None:
            os.close(lock_fd)


def init(db, job: dict, requests: list[Request]) -> None:
    existing = db.execute("SELECT identity FROM batch LIMIT 2").fetchall()
    if existing:
        if len(existing) != 1 or json.loads(existing[0][0]) != job:
            raise ValueError("manifest, media root or run policy differs from the existing batch")
        persisted = db.execute("SELECT id, ordinal, req_hash FROM requests ORDER BY ordinal").fetchall()
        if [(row["id"], row["ordinal"], row["req_hash"]) for row in persisted] != [
            (request.id, index, request.sha256) for index, request in enumerate(requests)
        ]:
            raise ValueError("stored batch inventory does not match its manifest")
        return
    with db:
        db.execute("INSERT INTO batch(identity) VALUES (?)", (stable(job).decode(),))
        db.executemany(
            "INSERT INTO requests(id, ordinal, req_hash, modalities, status) VALUES (?, ?, ?, ?, 'pending')",
            [(row.id, ordinal, row.sha256, stable(row.modalities).decode()) for ordinal, row in enumerate(requests)],
        )


def recover(db, *, retry_uncertain: bool, max_attempts: int) -> None:
    when = utc()
    error = stable({"code": "request_outcome_unknown", "http_status": None, "retryable": False}).decode()
    with db:
        db.execute(
            "UPDATE attempts SET outcome='uncertain', finished_at=?, error=? WHERE outcome='running'",
            (when, error),
        )
        db.execute(
            "UPDATE requests SET status='uncertain', completed_at=?, error=? WHERE status='running'",
            (when, error),
        )
        if retry_uncertain:
            db.execute(
                "UPDATE requests SET status='pending', completed_at=NULL, error=NULL "
                "WHERE status='uncertain' AND attempts<?",
                (max_attempts,),
            )
        db.execute("UPDATE requests SET ready_at=min(ready_at, ?) WHERE status='retry'", (time.time() + 30,))


def available(db, count: int):
    return db.execute(
        "SELECT id, attempts FROM requests WHERE status IN ('pending','retry') AND ready_at<=? ORDER BY ordinal LIMIT ?",
        (time.time(), count),
    ).fetchall()


def has_work(db) -> bool:
    return db.execute("SELECT 1 FROM requests WHERE status IN ('pending','retry') LIMIT 1").fetchone() is not None


def reserve(db, ident: str, number: int) -> None:
    with db:
        row = db.execute(
            "UPDATE requests SET status='running', attempts=?, error=NULL "
            "WHERE id=? AND status IN ('pending','retry') AND attempts=?",
            (number, ident, number - 1),
        )
        if row.rowcount != 1:
            raise RuntimeError("batch request was no longer available for dispatch")
        db.execute(
            "INSERT INTO attempts(id,number,started_at,outcome) VALUES (?,?,?,'running')",
            (ident, number, utc()),
        )


def settle(db, ident: str, number: int, *, result: dict | None, error: dict | None, retry: bool) -> None:
    if (result is None) == (error is None) or (result is not None and retry):
        raise RuntimeError("invalid request outcome")
    when = utc()
    status = "succeeded" if result is not None else "retry" if retry else "failed"
    encoded_result = stable(result).decode() if result is not None else None
    encoded_error = stable(error).decode() if error is not None else None
    ready_at = time.time() + min(30, 2 ** (number - 1)) if retry else 0
    with db:
        updated = db.execute(
            "UPDATE attempts SET outcome=?, finished_at=?, error=? WHERE id=? AND number=? AND outcome='running'",
            ("succeeded" if result is not None else "failed", when, encoded_error, ident, number),
        )
        row = db.execute(
            "UPDATE requests SET status=?, ready_at=?, completed_at=?, result=?, error=? "
            "WHERE id=? AND attempts=? AND status='running'",
            (status, ready_at, None if retry else when, encoded_result, encoded_error, ident, number),
        )
        if row.rowcount != 1 or updated.rowcount != 1:
            raise RuntimeError("batch request was no longer reserved for recording")


def identity(db) -> dict:
    stored = db.execute("SELECT identity FROM batch LIMIT 2").fetchall()
    if len(stored) != 1:
        raise ValueError("batch state is uninitialized")
    job = json.loads(stored[0][0])
    if not isinstance(job, dict) or job.get("version") != SCHEMA:
        raise ValueError("unsupported batch state version")
    return job


def summary(db) -> dict:
    job = identity(db)
    counts = dict.fromkeys(STATES, 0)
    for row in db.execute("SELECT status, count(*) FROM requests GROUP BY status"):
        counts[row[0]] = row[1]
    return {
        "version": SCHEMA, "model": job["model"], "manifest_sha256": job["manifest_sha256"],
        **{key: job[key] for key in ("profile", "target_hf_revision") if key in job},
        "total": sum(counts.values()), "counts": counts,
        "ok": counts["succeeded"] > 0 and counts["succeeded"] == sum(counts.values()),
    }


def export_version(job: dict) -> int:
    return 2 if "timed_parallel" in job else 1


def export(db, output: Path) -> int:
    job = identity(db)
    version = export_version(job)
    query = "SELECT * FROM requests ORDER BY ordinal"
    if version == 2:
        # A single statement snapshots request and attempt state, even during a live export.
        query = """
            SELECT r.*, a.started_at,
                   EXISTS(SELECT 1 FROM attempts u WHERE u.id=r.id AND u.outcome='uncertain') interrupted
            FROM requests r LEFT JOIN attempts a ON a.id=r.id AND a.number=1 ORDER BY r.ordinal
        """
    fd, filename = tempfile.mkstemp(prefix=".pg-vl-batch-", dir=output.parent)
    temp = Path(filename)
    count = 0
    try:
        with os.fdopen(fd, "wb") as stream:
            for row in db.execute(query):
                value = {
                    "version": version, "id": row["id"], "ordinal": row["ordinal"],
                    "modalities": json.loads(row["modalities"]), "status": row["status"],
                    "attempts": row["attempts"], "model": job["model"], "request_sha256": row["req_hash"],
                    "manifest_sha256": job["manifest_sha256"], "completed_at": row["completed_at"],
                    "result": json.loads(row["result"]) if row["result"] is not None else None,
                    "error": json.loads(row["error"]) if row["error"] is not None else None,
                }
                if version == 2:
                    value["timing"] = {
                        "started_at": row["started_at"], "interrupted": bool(row["interrupted"]),
                        "policy": {"parallel": job["timed_parallel"], "max_attempts": job["max_attempts"],
                                   "request_timeout": job["request_timeout"]},
                    }
                stream.write(stable(value) + b"\n")
                count += 1
            stream.flush()
            os.fsync(stream.fileno())
        # Link publishes one fully written file without replacing an existing name.
        os.link(temp, output, follow_symlinks=False)
        _sync_dir(output.parent)
    finally:
        temp.unlink(missing_ok=True)
    return count
