"""HTTP episode / operator server (stdlib only).

GET  /health                      liveness
GET  /status                      FSM, actor, intervention, recording, loop timing
GET  /episodes?limit=20           recent episodes (meta.json)
POST /episodes/start   {task, instruction, operator}
POST /episodes/stop    {outcome?: success|failure|discarded}
POST /episodes/label   {outcome}   label the last finished episode
POST /episodes/discard
POST /events           {event}     operator events; motion events (standup/activate)
                                   are rejected unless allow_motion_events is true.
                                   estop/damp/takeover/handback are always accepted.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

SAFE_EVENTS = {"estop", "damp", "hold", "takeover", "handback", "takeover_toggle",
               "reinit_heading"}  # fmt: skip
MOTION_EVENTS = {"standup", "activate", "zero_torque"}


class EpisodeServer:
    def __init__(self, loop, host: str = "0.0.0.0", port: int = 18080,
                 allow_motion_events: bool = False) -> None:
        self.loop = loop
        self.allow_motion = allow_motion_events
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # silence
                pass

            def _send(self, code: int, obj) -> None:
                body = json.dumps(obj, default=str).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)

            def _body(self) -> dict:
                n = int(self.headers.get("Content-Length") or 0)
                if n == 0:
                    return {}
                try:
                    return json.loads(self.rfile.read(n))
                except json.JSONDecodeError:
                    return {}

            def do_GET(self):  # noqa: N802
                u = urlparse(self.path)
                if u.path == "/health":
                    return self._send(200, {"ok": True})
                if u.path == "/status":
                    return self._send(200, server.loop.status())
                if u.path == "/episodes":
                    limit = int(parse_qs(u.query).get("limit", ["20"])[0])
                    return self._send(200, server.list_episodes(limit))
                return self._send(404, {"error": "not found"})

            def do_POST(self):  # noqa: N802
                u = urlparse(self.path)
                body = self._body()
                lp = server.loop
                if u.path == "/episodes/start":
                    meta = {k: body[k] for k in ("task", "instruction", "operator") if k in body}
                    lp.post_event("episode_start", **meta)
                    return self._send(200, {"queued": "episode_start"})
                if u.path == "/episodes/stop":
                    outcome = body.get("outcome")
                    ev = {"success": "episode_success", "failure": "episode_failure",
                          "discarded": "episode_discard"}.get(outcome, "episode_stop")  # fmt: skip
                    lp.post_event(ev)
                    return self._send(200, {"queued": ev})
                if u.path == "/episodes/label":
                    outcome = body.get("outcome")
                    if outcome not in ("success", "failure", "discarded"):
                        return self._send(400, {"error": "outcome must be success|failure|discarded"})
                    if lp.recorder is None:
                        return self._send(409, {"error": "recording disabled"})
                    lp.recorder.label_last(outcome)
                    return self._send(200, {"labelled": outcome})
                if u.path == "/episodes/discard":
                    lp.post_event("episode_discard")
                    return self._send(200, {"queued": "episode_discard"})
                if u.path == "/events":
                    ev = str(body.get("event", ""))
                    if ev in MOTION_EVENTS and not server.allow_motion:
                        return self._send(403, {"error": f"'{ev}' not allowed over HTTP"})
                    if ev not in SAFE_EVENTS | MOTION_EVENTS:
                        return self._send(400, {"error": f"unknown event '{ev}'"})
                    lp.post_event(ev)
                    return self._send(200, {"queued": ev})
                return self._send(404, {"error": "not found"})

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.port = self.httpd.server_address[1]
        self._thread: threading.Thread | None = None

    def list_episodes(self, limit: int) -> list[dict]:
        rec = self.loop.recorder
        if rec is None:
            return []
        dirs = sorted((p for p in Path(rec.root).iterdir() if (p / "meta.json").exists()),
                      reverse=True)[:limit]  # fmt: skip
        return [json.loads((d / "meta.json").read_text()) for d in dirs]

    def start(self) -> None:
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="episode-http",
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
