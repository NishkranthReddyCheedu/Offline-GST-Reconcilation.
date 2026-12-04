import os
import socket

import pytest

from gst_recon.core.offline import (
    TELEMETRY_ENV,
    NetworkAccessError,
    disable_telemetry,
    network_guard,
)


def test_conftest_guard_is_active():
    with pytest.raises(NetworkAccessError):
        socket.create_connection(("example.com", 80), timeout=1)


@pytest.mark.allow_network
def test_guard_blocks_everything_and_records():
    with network_guard() as attempts:
        with pytest.raises(NetworkAccessError):
            socket.getaddrinfo("example.com", 443)
        with pytest.raises(NetworkAccessError):
            socket.gethostbyname("example.com")
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with pytest.raises(NetworkAccessError):
                s.connect(("93.184.216.34", 80))
            with pytest.raises(NetworkAccessError):
                s.connect_ex(("127.0.0.1", 9))  # loopback blocked by default
        finally:
            s.close()
        u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            with pytest.raises(NetworkAccessError):
                u.sendto(b"x", ("8.8.8.8", 53))
        finally:
            u.close()
    assert len(attempts) == 5


@pytest.mark.allow_network
def test_guard_restores_socket_api():
    before = (socket.socket.connect, socket.create_connection, socket.getaddrinfo)
    with network_guard():
        assert socket.getaddrinfo is not before[2]
    assert (socket.socket.connect, socket.create_connection, socket.getaddrinfo) == before


@pytest.mark.allow_network
def test_loopback_allowed_when_requested():
    with network_guard(allow_loopback=True) as attempts:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            cli.connect(srv.getsockname())  # must not raise
        finally:
            cli.close()
            srv.close()
        with pytest.raises(NetworkAccessError):
            socket.create_connection(("10.0.0.1", 80))
    assert attempts == ["create_connection:('10.0.0.1', 80)"]


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="no unix sockets")
def test_unix_sockets_allowed(tmp_path):
    a, b = socket.socketpair(socket.AF_UNIX)
    a.sendall(b"ok")
    assert b.recv(2) == b"ok"
    a.close()
    b.close()


def test_telemetry_disabled_on_import(monkeypatch: pytest.MonkeyPatch):
    import gst_recon  # noqa: F401

    for key in TELEMETRY_ENV:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DO_NOT_TRACK", "0")  # explicit user setting is respected
    disable_telemetry()
    assert os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] == "false"
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["DO_NOT_TRACK"] == "0"


def test_streamlit_config_disables_usage_stats():
    from gst_recon.core.config import PROJECT_ROOT

    text = (PROJECT_ROOT / ".streamlit" / "config.toml").read_text()
    assert "gatherUsageStats = false" in text
    assert 'address = "localhost"' in text
