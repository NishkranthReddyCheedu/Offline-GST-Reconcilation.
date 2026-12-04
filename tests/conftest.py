"""Shared fixtures. Every test runs with the network blocked."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from gst_recon.core.config import Settings, load_settings
from gst_recon.core.offline import network_guard
from gst_recon.db import Repository, connect, init_db


@pytest.fixture(autouse=True)
def _block_network(request: pytest.FixtureRequest) -> Iterator[None]:
    """No test may touch the network (the product promise, enforced in tests)."""
    if request.node.get_closest_marker("allow_network"):
        yield
        return
    with network_guard():
        yield


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Default settings with all writable paths redirected into tmp_path."""
    return load_settings(
        overrides={
            "paths": {
                "data_dir": str(tmp_path / "data"),
                "db_path": str(tmp_path / "data" / "test.sqlite3"),
                "output_dir": str(tmp_path / "data" / "output"),
                "log_file": str(tmp_path / "data" / "logs" / "test.log"),
            }
        }
    )


@pytest.fixture
def conn() -> Iterator[sqlite3.Connection]:
    c = connect(":memory:")
    init_db(c)
    yield c
    c.close()


@pytest.fixture
def repo(conn: sqlite3.Connection) -> Repository:
    return Repository(conn)
