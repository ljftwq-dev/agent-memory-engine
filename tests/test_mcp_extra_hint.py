"""`agent-memory-mcp` is installed by the base package but needs the `[mcp]` extra.

Without it the command used to die with `ModuleNotFoundError: No module named 'mcp'`.
It must say what to install instead. The subprocess fakes the missing package, so the
test runs whether or not mcp happens to be installed in this environment.
"""
import subprocess
import sys

CODE = "import sys; sys.modules['mcp'] = None\nimport engine.mcp_server\n"


def test_mcp_proxy_without_the_extra_says_how_to_get_it():
    r = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", check=False)
    assert r.returncode == 1
    assert "pip install 'agent-memory-engine-ljf[mcp]'" in r.stderr, r.stderr
    assert "Traceback" not in r.stderr
