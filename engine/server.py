"""server.py - HTTP API for the memory engine.

Runs persistently so the embedding model loads once (no per-call startup cost).
Uses the standard library http.server (no FastAPI/Flask dependency).
Default bind: 127.0.0.1:8765 (localhost only, safe).
Auth: set AME_API_TOKEN to require "Authorization: Bearer <token>" on every
endpoint except /health and /metrics (issue #4).
Read-only (--read-only): every POST endpoint answers 403, and the GET
endpoints that normally write as a side effect (/recall updates strength and
tau, /engram/lookup and /bootstrap bump directory hit counters) stop doing
so. Stored memories never change; lazy tables that do not exist yet may
still be created (empty) on first use.

Endpoints:
  GET  /health              service status (embed mode/dim, reranker, db path, llm on/off)
  GET  /metrics             lightweight usage counters (observability)
  GET  /recall?q=&k=3       two-stage semantic recall, top-k (?rerank=1 to force cross-encoder; ?include_raw=1 to also return each memory's raw text, off by default)
  GET  /recent?k=5          latest k memories (by time, desc)
  GET  /search?q=           keyword LIKE match
  GET  /sessions/active     other agents' current tasks (multi-agent collab)
  GET  /social/fan          one fan card (?platform=&uid=)
  GET  /social/fans         fan cards, most-favored first (?platform=&limit=)
  GET  /social/mood         current mood + recent mood events (?limit=)
  POST /letter/write        {body, day?} -> append a letter to the future self
  GET  /letters?n=3         latest n letters, oldest-first (append-only mailbox)
  POST /engram/upsert       {concept, state_summary, member_rowids?, confidence?}
  GET  /engram/lookup?q=&k=3  concept-directory lookup for a natural query
  GET  /engrams?n=10        directory overview (most confident first)
  GET  /bootstrap?max_chars=3000  cold-start pack (letters+directory+errors+probes)
  POST /remember            {topic, summary, raw?, dedup?, summarize?, kind?}
  POST /forget              {purge?, threshold?} -> run a decay pass
  POST /session/register    {session_id, task}
  POST /session/heartbeat   {session_id, progress?, task?}
  POST /session/finish      {session_id, result?}
  POST /social/fan          {platform, uid, nickname?, favor?, favor_delta?,
                             impression?, trait?, relation?, blacklist?}
  POST /social/mood         {label, valence?, arousal?, reason?}

Run:
  python -m engine.server
  python -m engine.server --port 8766 --host 0.0.0.0
"""
import argparse
import hmac
import ipaddress
import json
import os
import sys
import threading
import time
import traceback
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import config, db, embed, reranker, social
from .forget import decay_all
from .recall import recall as do_recall
from .remember import remember as do_remember

# Social tables are created lazily on first social-endpoint access, so
# deployments that never touch the social layer keep a pristine DB.
_social_ready = False


def _ensure_social():
    global _social_ready
    if not _social_ready:
        social.init_social()
        _social_ready = True


# ---------------------------------------------------------------------------
# Opt-in bearer-token auth (issue #4). AME_API_TOKEN empty = auth disabled
# (default; safe with the localhost-only bind). When set, every endpoint
# requires "Authorization: Bearer <token>" except the two health-check paths.
# ---------------------------------------------------------------------------
AUTH_EXEMPT_PATHS = {"/health", "/metrics"}


def _bearer_ok(path, auth_header):
    """Auth gate for one request. ``path`` is the URL path (no query string);
    ``auth_header`` is the raw Authorization header value (or None)."""
    token = config.api_token()
    if not token:
        return True                                # auth disabled — passthrough
    if path in AUTH_EXEMPT_PATHS:
        return True                                # health checks stay open
    if auth_header:
        parts = auth_header.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            # constant-time compare; encode() so non-ASCII tokens can't raise
            return hmac.compare_digest(parts[1].strip().encode("utf-8"),
                                       token.encode("utf-8"))
    return False


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Agent Memory Engine</title>
<style>
body{font-family:system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:20px;background:#f6f8fa;color:#24292e}
h1{color:#1f3a5f;margin-bottom:4px}
.sub{color:#6a737d;margin-top:0}
.card{background:#fff;border:1px solid #d0d7de;border-radius:6px;padding:16px;margin-bottom:16px}
.card h3{margin-top:0}
input[type=text]{padding:8px;width:70%;border:1px solid #d0d7de;border-radius:4px;font-size:14px}
button{padding:8px 14px;background:#2e5c8a;color:#fff;border:0;border-radius:4px;cursor:pointer;font-size:13px}
button:hover{background:#1f3a5f}
.mem{padding:8px;border-bottom:1px solid #eee}
.mem small{color:#6a737d}
.sess{padding:6px;border-left:3px solid #2e5c8a;margin-bottom:6px;padding-left:10px}
.tag{display:inline-block;background:#ddf4ff;color:#0969da;padding:2px 6px;border-radius:3px;font-size:11px;margin-left:4px}
</style></head><body>
<h1>Agent Memory Engine</h1>
<p class="sub">dashboard · <a href="https://github.com/ljftwq-dev/agent-memory-engine" target="_blank">github</a> · <a href="/metrics">metrics</a></p>
<div class="card">
  <h3>Recall</h3>
  <input id="q" type="text" placeholder="query... e.g. 'vector search'">
  <button onclick="doRecall()">recall</button>
  <div id="recall-results" style="margin-top:10px"></div>
</div>
<div class="card">
  <h3>Recent memories <button onclick="loadMemories()" style="float:right">refresh</button></h3>
  <div id="memories"></div>
</div>
<div class="card">
  <h3>Active sessions (multi-agent) <button onclick="loadSessions()" style="float:right">refresh</button></h3>
  <div id="sessions"></div>
</div>
<script>
async function doRecall(){
  const q=document.getElementById('q').value; if(!q) return;
  const r=await fetch('/recall?q='+encodeURIComponent(q)+'&k=5').then(r=>r.json());
  document.getElementById('recall-results').innerHTML=(r.results||[]).map(m=>{
    let rel,tag;
    if(m.rerank!==undefined&&m.rerank!==null){rel=m.rerank;tag='rerank';}
    else if(m.rrf!==undefined&&m.rrf!==null){rel=m.rrf;tag='rrf';}
    else{rel=1-(m.distance||0);tag='sim';}
    return '<div class="mem"><b>'+(m.topic||'')+'</b> <span class="tag">'+tag+' '+rel.toFixed(2)+'</span>'+(m.session_id?'<span class="tag">'+m.session_id+'</span>':'')+'<br><small>'+(m.summary||'').slice(0,300)+'</small></div>';
  }).join('')||'<i>no match</i>';
}
async function loadMemories(){
  const r=await fetch('/recent?k=20').then(r=>r.json());
  document.getElementById('memories').innerHTML=(r.results||[]).map(m=>
    '<div class="mem"><b>'+(m.topic||'')+'</b> <small>'+(m.ts||'').slice(0,16)+'</small>'+(m.session_id?' <span class="tag">'+m.session_id+'</span>':'')+'<br><small>'+(m.summary||'').slice(0,200)+'</small></div>'
  ).join('')||'<i>empty</i>';
}
async function loadSessions(){
  const r=await fetch('/sessions/active').then(r=>r.json());
  document.getElementById('sessions').innerHTML=(r.sessions||[]).map(s=>
    '<div class="sess"><b>'+(s.task||'')+'</b> <span class="tag">'+(s.session_id||'')+'</span><br><small>'+(s.progress||'')+'</small></div>'
  ).join('')||'<i>no active sessions</i>';
}
loadMemories();loadSessions();
</script></body></html>
"""


def get_recent(k=5):
    conn = db.get_conn()
    try:
        rows = conn.execute(
            "SELECT rowid, ts, topic, summary FROM episodic "
            "ORDER BY rowid DESC LIMIT ?", (k,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Lightweight observability (issue #2): module-level counters + one COUNT(*).
# Process-local (reset on restart), enough to see usage while tuning
# gate threshold / pool size / decay. Plain JSON, no Prometheus.
# ---------------------------------------------------------------------------
_STATS_LOCK = threading.Lock()
_STATS = {
    "started_ts": None,        # time.time() at server start
    "recalls_served": 0,       # successful GET /recall count
    "recall_results": 0,       # sum of results returned (for the average)
    "remembers": 0,            # successful POST /remember count
    "remember_merges": 0,
    "social_writes": 0,        # POST /social/fan + /social/mood count     # ...of which were dedup merges
    "forgets": 0,              # successful POST /forget count
    "last_forget_purged": None,  # memories purged by the last /forget
}


def _bump(**kw):
    with _STATS_LOCK:
        for key, val in kw.items():
            if key in _STATS:
                _STATS[key] += val


def _set_stat(key, val):
    with _STATS_LOCK:
        if key in _STATS:
            _STATS[key] = val


def _metrics_snapshot():
    """Assemble the /metrics payload: counters + live SQLite COUNT(*)."""
    conn = db.get_conn()
    try:
        memories_total = conn.execute(
            "SELECT COUNT(*) FROM episodic").fetchone()[0]
    finally:
        conn.close()
    with _STATS_LOCK:
        s = dict(_STATS)
    avg = (s["recall_results"] / s["recalls_served"]) if s["recalls_served"] else None
    uptime = (time.time() - s["started_ts"]) if s["started_ts"] else None
    return {
        "ok": True,
        "memories_total": memories_total,
        "recalls_served": s["recalls_served"],
        "avg_results_per_recall": round(avg, 2) if avg is not None else None,
        "remembers": s["remembers"],
        "remember_merges": s["remember_merges"],
        "forgets": s["forgets"],
        "last_forget_purged": s["last_forget_purged"],
        "embed_mode": embed.mode(),
        "embed_dim": embed.dim(),
        "uptime_seconds": round(uptime, 1) if uptime is not None else None,
    }


def search_keyword(q, k=5):
    conn = db.get_conn()
    try:
        pat = f"%{q}%"
        rows = conn.execute(
            "SELECT rowid, ts, topic, summary FROM episodic "
            "WHERE topic LIKE ? OR summary LIKE ? "
            "ORDER BY rowid DESC LIMIT ?", (pat, pat, k),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _as_bool(value, default=False):
    """JSON booleans as-is; the strings "1/true/yes/on" and "0/false/no/off"
    (what shells and query strings send) parsed; anything else -> ``default``.

    ``/forget`` once did ``bool(data.get("purge"))``, so the string
    ``"false"`` purged - bool("false") is True.
    """
    if value is None:
        return default
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("1", "true", "yes", "on"):
            return True
        if v in ("0", "false", "no", "off", ""):
            return False
        return default
    return bool(value)


def _is_loopback(host):
    """True for 127.0.0.1 / ::1 / localhost (any 127.x.x.x)."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def insecure_bind_warning(host):
    """The warning text for binding a non-loopback address without
    AME_API_TOKEN, or None. Nothing outside the machine should be able to
    reach an unauthenticated memory API - anyone on the network could then
    read and rewrite the memories."""
    if _is_loopback(host) or config.api_token():
        return None
    return (f"!! WARNING: listening on {host} WITHOUT AME_API_TOKEN - anyone who can "
            "reach this port can read and rewrite the memory DB.\n"
            "             Publish to localhost only (e.g. docker -p 127.0.0.1:8765:8765) "
            "or set AME_API_TOKEN.")


class Handler(BaseHTTPRequestHandler):
    _READ_ONLY = False
    # Every POST endpoint mutates stored data, so --read-only refuses all of
    # them (403). Keep in sync with do_POST: tests/test_readonly.py parses the
    # handler and fails if a POST route is missing here (/letter/write and
    # /engram/upsert once were).
    WRITE_PATHS = {"/remember", "/forget",
                   "/session/register", "/session/heartbeat", "/session/finish",
                   "/social/fan", "/social/mood",
                   "/letter/write", "/engram/upsert"}

    def _cors_headers(self):
        """Access-Control-Allow-* only when AME_CORS_ORIGIN is configured.
        Default is none: the bundled dashboard is same-origin, and with ``*``
        any web page the user visits could read this API and POST to it."""
        origin = config.cors_origin()
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def _err(self, code, msg):
        self._send(code, {"ok": False, "error": msg})

    def _internal_error(self, e):
        """500. The traceback always goes to the server log; it is echoed to
        the caller only with AME_DEBUG_ERRORS=1 (it exposes paths and code,
        and the API may be reachable from other machines)."""
        self.log_message("error:\n%s", traceback.format_exc())
        body = {"ok": False, "error": str(e) or type(e).__name__}
        if config.debug_errors():
            body["traceback"] = traceback.format_exc()
        self._send(500, body)

    def _auth_reject(self, path):
        """Issue #4: if AME_API_TOKEN is set and the request carries no valid
        Bearer token, answer 401 and return True (caller must return)."""
        if _bearer_ok(path, self.headers.get("Authorization")):
            return False
        body = json.dumps({"ok": False,
                           "error": "unauthorized: missing or invalid bearer token "
                                    "(set Authorization: Bearer <AME_API_TOKEN>)"},
                          ensure_ascii=False).encode("utf-8")
        self.send_response(401)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("WWW-Authenticate", 'Bearer realm="agent-memory-engine"')
        self._cors_headers()
        self.end_headers()
        self.wfile.write(body)
        return True

    def _send_html(self, html):
        body = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors_headers()
        self.end_headers()

    def do_GET(self):
        try:
            url = urlparse(self.path)
            qs = parse_qs(url.query)

            if self._auth_reject(url.path):
                return

            if url.path in ("/", "/ui"):
                html = DASHBOARD_HTML
                if self._READ_ONLY:
                    badge = '<b style="color:#cf222e">READ-ONLY</b> \u00b7 '
                    html = html.replace('<p class="sub">dashboard',
                                        '<p class="sub">' + badge + 'dashboard', 1)
                self._send_html(html)
                return

            if url.path == "/health":
                self._send(200, {
                    "ok": True,
                    "service": "agent-memory-engine",
                    "embed_mode": embed.mode(),
                    "embed_dim": embed.dim(),
                    "embed_device": embed.device(),
                    "reranker_enabled": config.reranker_enable(),
                    "reranker_mode": reranker.cached_mode(),
                    "db_path": config.db_path(),
                    "db_exists": os.path.exists(config.db_path()),
                    "llm_enabled": config.llm_enabled(),
                })
                return

            if url.path == "/metrics":
                self._send(200, _metrics_snapshot())
                return

            if url.path == "/recall":
                q = (qs.get("q", [""])[0] or "").strip()
                if not q:
                    self._err(400, "missing query param 'q'")
                    return
                try:
                    k = int(qs.get("k", ["3"])[0])
                except (ValueError, TypeError):
                    self._err(400, "invalid 'k' (must be an integer)")
                    return
                # absent => the configured default (on: recall reinforcement is
                # the use-it-or-lose-it design; AME_RECALL_UPDATE=0 turns it
                # off for deployments where recall traffic is not "the agent
                # using a memory")
                do_update = _as_bool(qs.get("update", [None])[0],
                                     config.recall_update_default())
                if self._READ_ONLY:
                    do_update = False  # read-only mode must never mutate memory strength/tau
                # ?rerank=1/0 overrides the config default for this request;
                # absent => config.reranker_enable() (the configured default).
                do_rerank = None
                if "rerank" in qs:
                    do_rerank = qs["rerank"][0].lower() in ("1", "true", "yes", "on")
                include_raw = qs.get("include_raw", ["false"])[0].lower() in (
                    "1", "true", "yes", "on")
                results = do_recall(q, top_k=k, update=do_update, rerank=do_rerank,
                                    include_raw=include_raw)
                _bump(recalls_served=1, recall_results=len(results))
                self._send(200, {"ok": True, "query": q, "count": len(results),
                                 "updated": do_update, "results": results})
                return

            if url.path == "/recent":
                try:
                    k = int(qs.get("k", ["5"])[0])
                except (ValueError, TypeError):
                    self._err(400, "invalid 'k' (must be an integer)")
                    return
                results = get_recent(k=k)
                self._send(200, {"ok": True, "count": len(results), "results": results})
                return

            if url.path == "/letters":
                try:
                    n = int(qs.get("n", ["3"])[0])
                except (ValueError, TypeError):
                    n = 3
                from . import letters as _letters
                results = _letters.read_recent(n=n)
                self._send(200, {"ok": True, "count": len(results),
                                 "letters": results})
                return

            if url.path == "/engram/lookup":
                q = (qs.get("q", [""])[0] or "").strip()
                if not q:
                    self._err(400, "missing query param 'q'")
                    return
                try:
                    k = int(qs.get("k", ["3"])[0])
                except (ValueError, TypeError):
                    k = 3
                from . import engram as _engram
                results = _engram.lookup(q, top_k=k,
                                         update_hits=not self._READ_ONLY)
                self._send(200, {"ok": True, "query": q, "count": len(results),
                                 "engrams": results})
                return

            if url.path == "/engrams":
                try:
                    n = int(qs.get("n", ["10"])[0])
                except (ValueError, TypeError):
                    n = 10
                from . import engram as _engram
                results = _engram.list_top(n=n)
                self._send(200, {"ok": True, "count": len(results),
                                 "engrams": results})
                return

            if url.path == "/bootstrap":
                try:
                    mc = int(qs.get("max_chars", ["3000"])[0])
                except (ValueError, TypeError):
                    mc = 3000
                from . import bootstrap as _bootstrap
                text, stats = _bootstrap.build_pack(
                    max_chars=mc, update_hits=not self._READ_ONLY)
                self._send(200, {"ok": True, "stats": stats, "pack": text})
                return

            if url.path == "/search":
                q = (qs.get("q", [""])[0] or "").strip()
                if not q:
                    self._err(400, "missing query param 'q'")
                    return
                try:
                    k = int(qs.get("k", ["5"])[0])
                except (ValueError, TypeError):
                    self._err(400, "invalid 'k' (must be an integer)")
                    return
                results = search_keyword(q, k=k)
                self._send(200, {"ok": True, "query": q, "count": len(results),
                                 "results": results})
                return

            if url.path == "/sessions/active":
                sessions = db.list_active_sessions()
                self._send(200, {"ok": True, "count": len(sessions),
                                 "sessions": sessions})
                return

            if url.path == "/social/fan":
                platform = (qs.get("platform", [""])[0] or "").strip()
                uid = (qs.get("uid", [""])[0] or "").strip()
                if not platform or not uid:
                    self._err(400, "missing 'platform' or 'uid'")
                    return
                _ensure_social()
                card = social.get_fan(platform, uid)
                self._send(200, {"ok": True, "found": card is not None,
                                 "fan": card})
                return

            if url.path == "/social/fans":
                platform = (qs.get("platform", [""])[0] or "").strip() or None
                try:
                    limit = int(qs.get("limit", ["100"])[0])
                except (ValueError, TypeError):
                    limit = 100
                _ensure_social()
                fans = social.list_fans(platform=platform, limit=limit)
                self._send(200, {"ok": True, "count": len(fans), "fans": fans})
                return

            if url.path == "/social/mood":
                try:
                    limit = int(qs.get("limit", ["10"])[0])
                except (ValueError, TypeError):
                    limit = 10
                _ensure_social()
                self._send(200, {"ok": True,
                                 "current": social.get_mood(),
                                 "events": social.recent_mood_events(limit=limit)})
                return

            self._err(404, f"unknown path: {url.path}")
        except Exception as e:
            self._internal_error(e)

    def do_POST(self):
        url = urlparse(self.path)
        if self._auth_reject(url.path):
            return
        if self._READ_ONLY and url.path in self.WRITE_PATHS:
            self._err(403, "server is in read-only mode; write endpoints disabled")
            return
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length).decode("utf-8") if length else ""
            data = json.loads(raw) if raw else {}

            if url.path == "/remember":
                topic = (data.get("topic") or "").strip()
                summary = (data.get("summary") or "").strip()
                if not topic or not summary:
                    self._err(400, "missing 'topic' or 'summary'")
                    return
                dedup = _as_bool(data.get("dedup"), True)
                summarize = _as_bool(data.get("summarize"), True)
                kind = data.get("kind") or "episode"
                from .remember import KINDS
                if kind not in KINDS:
                    self._err(400, f"invalid 'kind' {kind!r}; expected one of {KINDS}")
                    return
                rowid, action = do_remember(
                    topic=topic, summary=summary, raw=data.get("raw"),
                    ts=data.get("ts"), dedup=dedup, summarize=summarize,
                    session_id=data.get("session_id"), kind=kind,
                )
                _bump(remembers=1,
                      **({"remember_merges": 1} if action == "merged" else {}))
                self._send(200, {"ok": True, "id": rowid, "action": action,
                                 "topic": topic})
                return

            if url.path == "/engram/upsert":
                concept = (data.get("concept") or "").strip()
                state_summary = (data.get("state_summary") or "").strip()
                if not concept or not state_summary:
                    self._err(400, "missing 'concept' or 'state_summary'")
                    return
                from . import engram as _engram
                try:
                    concept, action = _engram.upsert(
                        concept, state_summary,
                        member_rowids=data.get("member_rowids"),
                        confidence=data.get("confidence"))
                except ValueError as e:
                    self._err(400, str(e))
                    return
                self._send(200, {"ok": True, "concept": concept, "action": action})
                return

            if url.path == "/letter/write":
                body = (data.get("body") or "").strip()
                if not body:
                    self._err(400, "missing 'body'")
                    return
                from . import letters as _letters
                try:
                    lid, day = _letters.write_letter(body, day=data.get("day"))
                except ValueError as e:
                    self._err(400, str(e))
                    return
                self._send(200, {"ok": True, "id": lid, "day": day})
                return

            if url.path == "/forget":
                # string booleans parse as booleans: {"purge": "false"} must
                # not purge (bool("false") is True - it used to)
                purge = _as_bool(data.get("purge"), False)
                try:
                    threshold = float(data.get("threshold", 0.05))
                except (TypeError, ValueError):
                    self._err(400, "invalid 'threshold' (must be a number)")
                    return
                r = decay_all(threshold=threshold, purge=purge)
                _bump(forgets=1)
                _set_stat("last_forget_purged", r.get("purged"))
                self._send(200, {"ok": True, **r})
                return

            if url.path == "/session/register":
                sid = (data.get("session_id") or "").strip()
                task = (data.get("task") or "").strip()
                if not sid or not task:
                    self._err(400, "missing 'session_id' or 'task'")
                    return
                db.register_session(sid, task)
                self._send(200, {"ok": True, "session_id": sid, "task": task})
                return

            if url.path == "/session/heartbeat":
                sid = (data.get("session_id") or "").strip()
                if not sid:
                    self._err(400, "missing 'session_id'")
                    return
                ok = db.heartbeat_session(
                    sid, progress=data.get("progress"), task=data.get("task"),
                )
                if not ok:
                    self._err(404, f"unknown session_id: {sid} (register first)")
                    return
                self._send(200, {"ok": True, "session_id": sid})
                return

            if url.path == "/session/finish":
                sid = (data.get("session_id") or "").strip()
                if not sid:
                    self._err(400, "missing 'session_id'")
                    return
                ok = db.finish_session(sid, result=data.get("result"))
                if not ok:
                    self._err(404, f"unknown session_id: {sid}")
                    return
                self._send(200, {"ok": True, "session_id": sid, "status": "finished"})
                return

            if url.path == "/social/fan":
                platform = (data.get("platform") or "").strip()
                uid = (data.get("uid") or "").strip()
                if not platform or not uid:
                    self._err(400, "missing 'platform' or 'uid'")
                    return
                favor = data.get("favor")
                favor_delta = data.get("favor_delta")
                blacklist = data.get("blacklist")
                _ensure_social()
                card = social.upsert_fan(
                    platform, uid,
                    nickname=data.get("nickname"),
                    favor=int(favor) if favor is not None else None,
                    favor_delta=int(favor_delta) if favor_delta is not None else None,
                    impression=data.get("impression"),
                    trait=data.get("trait"),
                    relation=data.get("relation"),
                    blacklist=blacklist,
                )
                _bump(social_writes=1)
                self._send(200, {"ok": True, "fan": card})
                return

            if url.path == "/social/mood":
                label = (data.get("label") or "").strip()
                if not label:
                    self._err(400, "missing 'label'")
                    return
                _ensure_social()
                current = social.set_mood(
                    label,
                    valence=int(data.get("valence", 0) or 0),
                    arousal=int(data.get("arousal", 0) or 0),
                    reason=data.get("reason", ""),
                )
                _bump(social_writes=1)
                self._send(200, {"ok": True, "mood": current})
                return

            self._err(404, f"unknown path: {url.path}")
        except Exception as e:
            self._internal_error(e)

    def log_message(self, fmt, *args):
        ts = datetime.now().strftime("%H:%M:%S")
        sys.stderr.write(f"[{ts}] {fmt % args}\n")
        sys.stderr.flush()


def _backup_loop():
    """Daemon: snapshot the memory DB on startup, then every N hours. Safe while
    the server is writing (uses SQLite's online backup API)."""
    interval = max(config.backup_interval_hours() * 3600.0, 60.0)
    while True:
        try:
            dst = db.do_backup()
            if dst:
                print(f"[backup] snapshot -> {os.path.basename(dst)}", flush=True)
        except Exception as e:
            sys.stderr.write(f"[backup] failed: {e}\n")
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description="Agent Memory Engine HTTP server")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1",
                        help="bind address (default: localhost only). Binding a "
                             "non-loopback address without AME_API_TOKEN prints a "
                             "warning: anyone who can reach the port can rewrite "
                             "the memories")
    parser.add_argument("--read-only", action="store_true",
                        help="refuse every write endpoint (403); GET endpoints "
                             "never update strength/tau or directory hit counters")
    args = parser.parse_args()

    Handler._READ_ONLY = args.read_only
    # Read-only: don't rebuild the FTS index at startup (an existing index is
    # left exactly as it is).
    db.init_db(dim=embed.dim(), rebuild_fts=not args.read_only)
    with _STATS_LOCK:
        _STATS["started_ts"] = time.time()
    if config.backup_enable():
        threading.Thread(target=_backup_loop, daemon=True, name="ame-backup").start()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print("=" * 60, flush=True)
    print("  Agent Memory Engine", flush=True)
    print("=" * 60, flush=True)
    print(f"  listening   : http://{args.host}:{args.port}", flush=True)
    warn = insecure_bind_warning(args.host)
    if warn:
        # Before the model load, flushed: whoever started this sees it even if
        # the first start takes minutes.
        print("!" * 60, flush=True)
        print(warn, flush=True)
        print("!" * 60, flush=True)
    # Print BEFORE the model load: on a first start the load includes a ~2.3GB
    # model download (minutes). Without this line the log looks dead meanwhile.
    print("  loading embedding model (first run downloads ~2.3GB)...", flush=True)
    _mode = embed.mode()
    print(f"  embed mode  : {_mode}")
    print(f"  embed device: {embed.device()}")
    print(f"  embed dim   : {embed.dim()}")
    print(f"  reranker    : {'enabled' if config.reranker_enable() else 'disabled'} ({config.reranker_model()})")
    print(f"  db path     : {config.db_path()}")
    print(f"  llm enabled : {config.llm_enabled()}")
    print(f"  read-only   : {args.read_only}")
    print(f"  auth        : {'bearer token (AME_API_TOKEN)' if config.api_token() else 'disabled (localhost default)'}")
    print("=" * 60)
    print("  endpoints:")
    print("    GET  /health")
    print("    GET  /metrics")
    print("    GET  /recall?q=...&k=3       (?rerank=1 forces cross-encoder rerank)")
    print("    GET  /recent?k=5")
    print("    GET  /search?q=...")
    print("    GET  /sessions/active")
    print("    POST /remember")
    print("    POST /forget")
    print("    POST /session/register   {session_id, task}")
    print("    POST /session/heartbeat  {session_id, progress?, task?}")
    print("    POST /session/finish     {session_id, result?}")
    print("=" * 60, flush=True)
    if _mode == "hash-fallback":
        # Interrupted 'pip install [all]' leaves the package importable but
        # sentence-transformers missing; the engine still runs on pseudo-random
        # hash vectors. Make that state impossible to miss at startup.
        print("!" * 60)
        print("  !! WARNING: hash-fallback embedding - memories have NO semantics")
        print("  Likely cause: '[all]' extras missing or a pip install was interrupted.")
        print('  Fix: python -m pip install --force-reinstall "agent-memory-engine-ljf[all]"')
        print("!" * 60, flush=True)
    else:
        # The real model is up. Memories stored while it was down carry hash
        # vectors and sit in the index as noise (BM25-only); say how many,
        # and how to repair them. Advisory: a failing scan must not stop the
        # server from starting.
        try:
            stale = embed.hash_embedded_rowids()
        except Exception as e:  # noqa: BLE001
            sys.stderr.write(f"[startup] hash-embedded scan failed: {e!r}\n")
            stale = []
        if stale:
            print("!" * 60, flush=True)
            print(f"  !! WARNING: {len(stale)} memories were stored with hash-fallback vectors")
            print("  (no semantic neighbors; only keyword recall finds them). Repair:")
            print("      python -m engine.reembed --fix")
            print("!" * 60, flush=True)
    print("  Ctrl+C to stop\n", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.shutdown()


if __name__ == "__main__":
    main()
