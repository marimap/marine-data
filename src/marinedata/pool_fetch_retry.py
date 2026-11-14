"""Which ``fetch_failed`` rows a resume retries (r22), and how often.

A row whose last record is a transient failure (a read timeout, a broken pipe, a refused presigned
url, a network error, an "aborted after N failed units" cascade, a zip method that is now
supported) is retried by the next run, at most ``MAX_RESUME_RETRIES`` more times. The count lives
in the record as ``retries``. A row that never got a real attempt (aborted cascade, not processed,
network down) does not use one up.
"""

from __future__ import annotations

from typing import Any

MAX_RESUME_RETRIES = 2
NEVER_ATTEMPTED = ("aborted after", "not_processed", "network_down")
TRANSIENT = (
    *NEVER_ATTEMPTED,
    "timeout",
    "brokenpipe",
    "accessrefused",
    "retriesexhausted",
    "connection",
    "urlerror",
    "incompleteread",
    "remotedisconnected",
    "unsupported_zip_member: method 14",
)


_INSIDE = ("nodename nor servname", "errno 32", "errno 54", "errno 60", "timed out")


def is_transient(reason: str) -> bool:
    low = reason.lower()
    return any(low.startswith(t) for t in TRANSIENT) or any(t in low for t in _INSIDE)


def attempted(reason: str) -> bool:
    low = reason.lower()
    return not any(low.startswith(t) for t in NEVER_ATTEMPTED)


def retries_used(rec: dict[str, Any] | None) -> int:
    return int(rec.get("retries", 0)) if rec else 0


def next_retries(prev: dict[str, Any] | None, reason: str) -> int:
    """``retries`` for a new FAILED record: one more when the row had failed before and this
    failure is a real attempt."""
    used = retries_used(prev)
    if prev is not None and prev.get("status") == "fetch_failed" and attempted(reason):
        return used + 1
    return used


def exhausted(rec: dict[str, Any] | None) -> bool:
    """True for a transient failure that already used its resume retries: it stays failed."""
    return bool(
        rec
        and rec.get("status") == "fetch_failed"
        and is_transient(str(rec.get("excluded_reason", "")))
        and retries_used(rec) >= MAX_RESUME_RETRIES
    )
