"""app/requirements.txt must pin the same versions as requirements.txt.

Streamlit Community Cloud installs only app/requirements.txt (the file
next to the entrypoint), so any drift from the root pins would make the
live app run on packages the local test suite never exercised.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT_REQUIREMENTS = REPO_ROOT / "requirements.txt"
APP_REQUIREMENTS = REPO_ROOT / "app" / "requirements.txt"

PIN = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?"
    r"\s*==\s*(?P<version>[^\s;]+)"
)


def canonical(name: str) -> str:
    """PEP 503 name normalisation (Pyarrow, py_arrow -> pyarrow)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def read_pins(path: Path) -> tuple[dict[str, str], list[str]]:
    """Exact ``==`` pins by canonical name, plus any other requirement."""
    pins: dict[str, str] = {}
    other: list[str] = []
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        match = PIN.match(line)
        if match:
            pins[canonical(match["name"])] = match["version"]
        else:
            other.append(line)
    return pins, other


def test_app_requirements_are_exact_pins():
    pins, other = read_pins(APP_REQUIREMENTS)
    assert other == [], f"not pinned with ==: {other}"
    assert "streamlit" in pins


def test_app_pins_match_root_requirements():
    app, _ = read_pins(APP_REQUIREMENTS)
    root, _ = read_pins(ROOT_REQUIREMENTS)
    missing = sorted(set(app) - set(root))
    assert missing == [], f"pinned in app/ only: {missing}"
    drift = {
        name: {"app": version, "root": root[name]}
        for name, version in app.items()
        if root[name] != version
    }
    assert drift == {}, f"version drift: {drift}"
