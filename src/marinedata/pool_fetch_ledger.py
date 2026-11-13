"""Wire-ledger flusher (r20): a plain kill must not lose the byte count.

While active, a daemon thread saves ``counter.used`` every ``interval`` seconds, and SIGTERM
saves it once more before the process dies (the previous handler is then chained, or the
default action re-raised as ``SystemExit(143)``).
"""

from __future__ import annotations

import signal
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

INTERVAL_S = 60.0


@contextmanager
def ledger_flush(log: Any, counter: Any, interval: float = INTERVAL_S) -> Iterator[None]:
    stop = threading.Event()

    def save() -> None:
        log.save_ledger(counter.used)

    def loop() -> None:
        while not stop.wait(interval):
            save()

    thread = threading.Thread(target=loop, name="ledger-flush", daemon=True)
    previous: Any = None
    installed = False

    def on_term(signum: int, frame: Any) -> None:
        save()
        if callable(previous):
            previous(signum, frame)
        else:
            raise SystemExit(128 + signum)

    if threading.current_thread() is threading.main_thread():
        previous = signal.signal(signal.SIGTERM, on_term)
        installed = True
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=5)
        if installed:
            signal.signal(signal.SIGTERM, previous or signal.SIG_DFL)
        save()
