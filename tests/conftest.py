"""Fixtures.

All the machinery lives in `_harness.py`, which has no pytest dependency so it
can be self-checked with `python3 tests/_harness.py` on a bare machine. This file
is only the pytest-facing layer.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from _harness import REPO, parse_dotenv
from _harness import run_entrypoint as _run_entrypoint


@pytest.fixture(scope="session")
def repo() -> Path:
    return REPO


@pytest.fixture(scope="session")
def env_example() -> dict[str, str]:
    return parse_dotenv(REPO / ".env.example")


@pytest.fixture(scope="session")
def entrypoint_text() -> str:
    return (REPO / "entrypoint.sh").read_text()


@pytest.fixture
def run_entrypoint(tmp_path: Path):
    """Run entrypoint.sh with a stubbed `vllm`; see _harness.run_entrypoint."""

    def _run(**kwargs):
        return _run_entrypoint(tmp_path, **kwargs)

    return _run


@pytest.fixture(scope="session")
def compose() -> dict:
    """docker-compose.yml as plain YAML, without variable interpolation."""
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load((REPO / "docker-compose.yml").read_text())


@pytest.fixture(scope="session")
def endpoint() -> str:
    """Base URL used by the integration tests."""
    return os.environ.get("ENDPOINT", "http://localhost:8080")


@pytest.fixture(scope="session")
def model_alias(env_example: dict[str, str]) -> str:
    return env_example["ALIAS"]


@pytest.fixture(scope="session")
def spec_config(env_example: dict[str, str]) -> dict:
    raw = env_example["SPEC_CONFIG"]
    return json.loads(raw) if raw else {}
