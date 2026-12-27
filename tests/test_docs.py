"""Documentation must match the code.

The review that produced this pass kept finding the same class of defect:
docs that were true when written and drifted - a module map missing nine
modules, an endpoint list stopping at /forget, config keys documented in one
of three places. These tests tie the three lists that drift most to the code
they describe.

Run:  pytest -q tests/test_docs.py
"""
import re
from pathlib import Path

from engine import config

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
README_ZH = (ROOT / "README-zh.md").read_text(encoding="utf-8")


def test_readme_layout_lists_every_engine_module():
    block = re.search(r"## Repository layout\s+```(.*?)```", README, re.S).group(1)
    listed = set(re.findall(r"[├└]── (\S+\.py)", block))
    actual = {p.name for p in (ROOT / "engine").glob("*.py")} - {"__init__.py"}
    assert listed == actual, {"missing": actual - listed, "stale": listed - actual}


def test_every_config_key_is_documented():
    """Each AME_* key in config.DEFAULTS appears in both README config tables
    and in .env.example."""
    keys = {"AME_" + k for k in config.DEFAULTS}
    for name, doc in (("README.md", README), ("README-zh.md", README_ZH),
                      (".env.example", (ROOT / ".env.example").read_text(encoding="utf-8"))):
        documented = set(re.findall(r"AME_[A-Z0-9_]+", doc))
        assert keys <= documented, (name, keys - documented)


def test_readme_documents_every_route():
    """The quick-start endpoint list names every path the server serves."""
    from engine import server

    listed = set(re.findall(r"(?:GET|POST)\s+(/[a-z/]+)", README))
    served = set(server.Handler.GET_ROUTES) | set(server.Handler.POST_ROUTES)
    assert served <= listed, served - listed


def test_changelog_has_unreleased_section_and_links():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "\n## [Unreleased]" in text
    # every "## [x.y.z] - date" heading has a link definition at the bottom
    versions = re.findall(r"^## \[([^\]]+)\]", text, re.M)
    links = set(re.findall(r"^\[([^\]]+)\]: https://", text, re.M))
    assert set(versions) == links, set(versions) ^ links
