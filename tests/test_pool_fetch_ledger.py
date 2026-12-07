"""r20: the wire ledger is flushed periodically and on SIGTERM (no network)."""

from __future__ import annotations

import os
import signal
import time

import pytest

from marinedata.pool_fetch import StatusLog
from marinedata.pool_fetch_io import WireCounter
from marinedata.pool_fetch_ledger import ledger_flush


def test_ledger_is_saved_periodically_while_running(tmp_path):
    log, counter = StatusLog(tmp_path, "s"), WireCounter(10**9)
    with ledger_flush(log, counter, interval=0.02):
        counter.used = 1234
        for _ in range(100):
            if log.wire_bytes() == 1234:
                break
            time.sleep(0.02)
        assert log.wire_bytes() == 1234  # saved before the context ended
        counter.used = 5678
    assert log.wire_bytes() == 5678  # and once more on exit


def test_sigterm_saves_the_ledger_then_exits(tmp_path):
    log, counter = StatusLog(tmp_path, "s"), WireCounter(10**9)
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit) as ei, ledger_flush(log, counter, interval=3600):
        counter.used = 4242
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(1)  # handler runs in the main thread between bytecodes
    assert ei.value.code == 128 + signal.SIGTERM
    assert log.wire_bytes() == 4242
    assert signal.getsignal(signal.SIGTERM) == before
