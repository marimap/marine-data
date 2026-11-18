"""Run `marinedata pool fetch ...` with a request-timestamp log (proof of the per-host rate).

usage: pool_fetch_logged.py <request-log> <marinedata args...>
Wraps HostRateLimiter.acquire (called once per HTTP request) and appends
``<epoch> <host> <slept_s>`` to the log; behaviour is unchanged.
"""

from __future__ import annotations

import sys
import time

from marinedata.cli import main
from marinedata.harvest import ratelimit

_orig = ratelimit.HostRateLimiter.acquire


def main_logged(argv: list[str]) -> int:
    log = open(argv[0], "a", buffering=1)  # noqa: SIM115 - lives for the whole process

    def acquire(self, host):  # type: ignore[no-untyped-def]
        slept = _orig(self, host)
        log.write(f"{time.time():.3f} {host} rate={self.rate_for(host):.3f} slept={slept:.2f}\n")
        return slept

    ratelimit.HostRateLimiter.acquire = acquire  # type: ignore[method-assign]
    return int(main(argv[1:]) or 0)


if __name__ == "__main__":
    raise SystemExit(main_logged(sys.argv[1:]))
