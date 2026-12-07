"""T2: per-host token bucket with a fake clock."""

from __future__ import annotations

import pytest

from marinedata.harvest.ratelimit import HostRateLimiter


class Clock:
    def __init__(self) -> None:
        self.t = 100.0
        self.slept: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.t += s


def mk(clk: Clock, rps: float = 1.0, **kw) -> HostRateLimiter:
    return HostRateLimiter(rps, clock=clk.now, sleep=clk.sleep, **kw)


def test_one_request_per_second_default() -> None:
    clk = Clock()
    lim = mk(clk)
    waits = [lim.acquire("a") for _ in range(4)]
    assert waits == [0.0, pytest.approx(1.0), pytest.approx(1.0), pytest.approx(1.0)]
    assert clk.t == pytest.approx(103.0)


def test_idle_time_refills_but_never_beyond_burst() -> None:
    clk = Clock()
    lim = mk(clk)
    lim.acquire("a")
    clk.t += 50.0
    assert lim.acquire("a") == 0.0
    assert lim.acquire("a") == pytest.approx(1.0)  # burst is 1, no banked tokens


def test_burst_allows_initial_spike() -> None:
    clk = Clock()
    lim = mk(clk, burst=3)
    assert [lim.acquire("a") for _ in range(3)] == [0.0, 0.0, 0.0]
    assert lim.acquire("a") == pytest.approx(1.0)


def test_hosts_are_independent() -> None:
    clk = Clock()
    lim = mk(clk)
    assert lim.acquire("a") == 0.0 and lim.acquire("b") == 0.0


def test_crawl_delay_honoured_when_stricter() -> None:
    clk = Clock()
    lim = mk(clk, 1.0, crawl_delays={"slow": 10.0, "fast": 0.1})
    assert lim.rate_for("slow") == pytest.approx(0.1)
    assert lim.rate_for("fast") == 1.0  # a laxer Crawl-delay never speeds us up
    lim.acquire("slow")
    assert lim.acquire("slow") == pytest.approx(10.0)


def test_per_spec_override_and_validation() -> None:
    clk = Clock()
    lim = mk(clk, 1.0, overrides={"z": 4.0})
    lim.acquire("z")
    assert lim.acquire("z") == pytest.approx(0.25)
    with pytest.raises(ValueError):
        HostRateLimiter(0)
