"""open_url follows redirects manually: the Location host is policy-checked BEFORE connecting."""

from __future__ import annotations

import http.server
import threading
from collections.abc import Iterator
from typing import ClassVar

import pytest

from marinedata.adapters import _http


class _Handler(http.server.BaseHTTPRequestHandler):
    hits: ClassVar[list[str]] = []
    target = ""

    def log_message(self, *a: object) -> None:  # silence
        pass

    def do_GET(self) -> None:
        type(self).hits.append(self.path)
        if self.path == "/redir":
            self.send_response(302)
            self.send_header("Location", type(self).target)
            self.end_headers()
            return
        body = f"range={self.headers.get('Range')}".encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _serve(name: str) -> tuple[http.server.HTTPServer, type[_Handler]]:
    handler = type(name, (_Handler,), {"hits": []})
    srv = http.server.HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, handler


@pytest.fixture
def two_hosts() -> Iterator[tuple[str, type[_Handler], str, type[_Handler]]]:
    a, ha = _serve("A")
    b, hb = _serve("B")
    # "127.0.0.1" is host A, "localhost" is host B: two distinct hostnames, same machine
    ha.target = f"http://localhost:{b.server_port}/final"
    yield f"http://127.0.0.1:{a.server_port}", ha, f"localhost:{b.server_port}", hb
    a.shutdown()
    b.shutdown()


@pytest.fixture(autouse=True)
def _no_hooks() -> Iterator[None]:
    yield
    _http.set_harvest_hooks(None, None)


def test_redirect_to_blocked_host_never_connects(two_hosts) -> None:
    base, ha, _, hb = two_hosts

    def guard(host: str) -> None:
        if host == "localhost":
            raise PermissionError(f"policy blocks {host}")

    _http.set_harvest_hooks(guard, None)
    with pytest.raises(PermissionError):
        _http.open_url(base + "/redir", retries=1)
    assert ha.hits == ["/redir"]
    assert hb.hits == []  # the blocked host was never contacted


def test_redirect_to_allowed_host_keeps_range(two_hosts) -> None:
    base, _, _, hb = two_hosts
    seen: list[str] = []
    _http.set_harvest_hooks(seen.append, None)
    with _http.open_url(base + "/redir", headers={"Range": "bytes=5-9"}, retries=1) as resp:
        assert resp.read() == b"range=bytes=5-9"
    assert seen == ["127.0.0.1", "localhost"]
    assert hb.hits == ["/final"]


def test_redirect_loop_is_bounded(two_hosts) -> None:
    base, ha, _, _ = two_hosts
    ha.target = base + "/redir"
    with pytest.raises(Exception, match="redirects"):
        _http.open_url(base + "/redir", retries=1)
