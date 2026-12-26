"""HTTP hardening: input parsing, error bodies, CORS, bind warning, knobs.

Each test pins one behavior that used to be a footgun:
- ``{"purge": "false"}`` purged everything (bool("false") is True);
- every 500 echoed the full Python traceback to the caller;
- ``Access-Control-Allow-Origin: *`` let any web page read the API and POST
  to it;
- ``/recall`` refreshed strength/tau for every caller, with no way to turn it
  off for dashboard / monitoring traffic;
- tau grew x1.5 per recall forever;
- binding a non-loopback address without AME_API_TOKEN said nothing.

Run:  pytest -q tests/test_server_hardening.py
"""
import pytest

from engine import config, db, server
from engine.recall import recall
from engine.remember import grow_tau, remember


def _tau(summary):
    conn = db.get_conn()
    try:
        return conn.execute("SELECT tau FROM episodic WHERE summary = ?",
                            (summary,)).fetchone()["tau"]
    finally:
        conn.close()


# --- input parsing -----------------------------------------------------------

@pytest.mark.parametrize("value,expected", [
    (None, False), (True, True), (False, False),
    ("true", True), ("True", True), ("1", True), ("yes", True), ("on", True),
    ("false", False), ("FALSE", False), ("0", False), ("no", False), ("off", False),
    ("", False), ("maybe", False), (1, True), (0, False), ([], False),
])
def test_as_bool(value, expected):
    assert server._as_bool(value) is expected


def test_as_bool_default_applies_to_missing_and_garbage():
    assert server._as_bool(None, default=True) is True
    assert server._as_bool("maybe", default=True) is True     # not a bool word


def test_forget_string_false_does_not_purge(http_server):
    """{"purge": "false"} with a threshold that would purge everything."""
    remember("old", "a memory that must survive purge false", ts="2000-01-01T00:00:00")
    code, body = http_server.json("/forget", "POST", {"purge": "false", "threshold": 0.99})
    assert code == 200 and body["purged"] == 0
    assert _tau("a memory that must survive purge false") is not None
    code, body = http_server.json("/forget", "POST", {"purge": "true", "threshold": 0.99})
    assert code == 200 and body["purged"] == 1


def test_forget_bad_threshold_is_400_not_500(http_server):
    code, body = http_server.json("/forget", "POST", {"threshold": "abc"})
    assert code == 400 and "threshold" in body["error"]


# --- error bodies ------------------------------------------------------------

def test_500_hides_traceback_by_default(http_server, monkeypatch, capsys):
    def boom(q, **kw):
        raise RuntimeError("boom C:/Users/someone/private/path")

    monkeypatch.setattr(server, "do_recall", boom)
    code, body = http_server.json("/recall?q=x")
    assert code == 500 and body["ok"] is False
    assert "boom" in body["error"]
    assert "traceback" not in body
    # ...but the server log has it
    assert "Traceback" in capsys.readouterr().err


def test_500_traceback_only_with_debug_flag(http_server, monkeypatch):
    monkeypatch.setenv("AME_DEBUG_ERRORS", "1")

    def boom(q, **kw):
        raise RuntimeError("boom")

    monkeypatch.setattr(server, "do_recall", boom)
    code, body = http_server.json("/recall?q=x")
    assert code == 500 and "Traceback" in body["traceback"]


# --- CORS --------------------------------------------------------------------

def test_no_cors_headers_by_default(http_server, monkeypatch):
    monkeypatch.delenv("AME_CORS_ORIGIN", raising=False)
    status, headers, _ = http_server("/recent?k=1")
    assert status == 200 and "Access-Control-Allow-Origin" not in headers
    status, headers, _ = http_server("/remember", "OPTIONS")
    assert status == 204 and "Access-Control-Allow-Origin" not in headers


@pytest.mark.parametrize("origin", ["http://localhost:3000", "*"])
def test_cors_origin_is_configurable(http_server, monkeypatch, origin):
    monkeypatch.setenv("AME_CORS_ORIGIN", origin)
    status, headers, _ = http_server("/recent?k=1")
    assert status == 200 and headers["Access-Control-Allow-Origin"] == origin
    status, headers, _ = http_server("/remember", "OPTIONS")
    assert status == 204
    assert headers["Access-Control-Allow-Origin"] == origin
    assert "Authorization" in headers["Access-Control-Allow-Headers"]


def test_dashboard_needs_no_cors(http_server):
    """The bundled UI is served from the engine's own origin."""
    status, headers, body = http_server("/")
    assert status == 200 and b"Agent Memory Engine" in body


# --- bind warning ------------------------------------------------------------

@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "127.5.4.3"])
def test_no_warning_for_loopback(host, monkeypatch):
    monkeypatch.delenv("AME_API_TOKEN", raising=False)
    assert server.insecure_bind_warning(host) is None


def test_no_warning_when_token_is_set(monkeypatch):
    monkeypatch.setenv("AME_API_TOKEN", "tok")
    assert server.insecure_bind_warning("0.0.0.0") is None


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.5", "example.com"])
def test_warning_for_non_loopback_without_token(host, monkeypatch):
    monkeypatch.delenv("AME_API_TOKEN", raising=False)
    warn = server.insecure_bind_warning(host)
    assert warn and host in warn and "AME_API_TOKEN" in warn


# --- recall reinforcement knob ----------------------------------------------

def test_recall_updates_by_default(http_server, monkeypatch):
    monkeypatch.delenv("AME_RECALL_UPDATE", raising=False)
    remember("t", "default reinforcement summary")
    assert recall("default reinforcement summary", top_k=1, update=False)
    code, body = http_server.json("/recall?q=default+reinforcement+summary&k=1")
    assert code == 200 and body["updated"] is True


def test_recall_reinforcement_can_be_switched_off(http_server, monkeypatch):
    monkeypatch.setenv("AME_RECALL_UPDATE", "0")
    remember("t", "no reinforcement summary")
    before = _tau("no reinforcement summary")
    code, body = http_server.json("/recall?q=no+reinforcement+summary&k=1")
    assert code == 200 and body["updated"] is False
    assert _tau("no reinforcement summary") == before
    # an explicit ?update=1 still asks for it
    code, body = http_server.json("/recall?q=no+reinforcement+summary&k=1&update=1")
    assert body["updated"] is True and _tau("no reinforcement summary") > before


# --- tau cap -----------------------------------------------------------------

def test_grow_tau_default_is_unlimited():
    tau = 7.0
    for _ in range(30):
        tau = grow_tau(tau)
    assert tau > 7.0 * 1.5 ** 29           # ~1.3 million days: nothing capped it


def test_grow_tau_cap_and_floor():
    assert grow_tau(None) == 10.5                       # NULL -> table default x1.5
    assert grow_tau(20.0, cap=30.0) == 30.0             # 20 x 1.5 = 30 -> at cap
    assert grow_tau(5000.0, cap=30.0) == 30.0           # overgrown -> pulled back
    assert grow_tau(20.0, floor=365.0, cap=100.0) == 100.0   # cap is the ceiling
    assert grow_tau(20.0, floor=365.0) == 365.0         # floor without cap


def test_recall_respects_tau_cap(monkeypatch):
    monkeypatch.setenv("AME_TAU_MAX_DAYS", "10")
    remember("t", "capped tau summary")
    assert recall("capped tau summary", top_k=1, update=True)
    assert _tau("capped tau summary") == pytest.approx(10.0)    # min(7 x 1.5, 10)
    assert recall("capped tau summary", top_k=1, update=True)
    assert _tau("capped tau summary") == pytest.approx(10.0)    # stays there


def test_merge_respects_tau_cap(monkeypatch):
    monkeypatch.setenv("AME_TAU_MAX_DAYS", "100")
    remember("t", "capped merge summary", kind="error")     # error default tau = 365
    remember("t", "capped merge summary", kind="error")     # merges, grows tau
    assert _tau("capped merge summary") == pytest.approx(100.0)


def test_defaults_preserve_historical_behavior(monkeypatch):
    for key in ("AME_RECALL_UPDATE", "AME_TAU_MAX_DAYS", "AME_CORS_ORIGIN",
                "AME_DEBUG_ERRORS"):
        monkeypatch.delenv(key, raising=False)
    assert config.recall_update_default() is True
    assert config.tau_max_days() == 0.0
    assert config.cors_origin() is None            # <- changed default (see CHANGELOG)
    assert config.debug_errors() is False
