#!/usr/bin/env python3
"""Tiny dev server: serves web/ and accepts focal-stack uploads from the phone.

Phone reaches it via `adb reverse tcp:8000 tcp:8000` -> http://localhost:8000 (secure context).

  POST /api/frame?stack=<id>&i=<n>   body: image/jpeg   -> data/stacks/<id>/<n>.jpg
  POST /api/meta?stack=<id>          body: json          -> data/stacks/<id>/meta.json
  POST /api/log                      body: json          -> appended to data/log.jsonl + printed
  POST /api/render?name=<n>&i=<n>    body: image/jpeg   -> data/render/<name>/<n>.jpg (demo video frames)
"""
import argparse
import hmac
import json
import os
import re
import sys
import threading
import time
from http.cookies import SimpleCookie
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
DATA = ROOT / "data"
SAFE = re.compile(r"^[A-Za-z0-9_.-]+$")

AUTH_TOKEN = ""
NO_STACKS_READ = False
MAX_BODY_BYTES = 15 * 1024 * 1024
MAX_TOTAL_BYTES = 2000 * 1024 * 1024
_bytes_lock = threading.Lock()
_total_uploaded = 0


def is_safe(name):
    return bool(SAFE.match(name)) and name not in (".", "..")


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(WEB), **kw)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, format, *args):
        if "/api/frame" not in str(args[0] if args else ""):
            sys.stderr.write("%s\n" % (format % args))

    def _check_auth(self, allow_query_login=False):
        if not AUTH_TOKEN:
            return True
        hdr = self.headers.get("X-Auth-Token", "")
        if hdr and hmac.compare_digest(hdr, AUTH_TOKEN):
            return True
        raw_cookie = self.headers.get("Cookie", "")
        if raw_cookie:
            c = SimpleCookie()
            try:
                c.load(raw_cookie)
            except Exception:
                c = {}
            m = c.get("dff_auth")
            if m and hmac.compare_digest(m.value, AUTH_TOKEN):
                return True
        if allow_query_login:
            u = urlparse(self.path)
            q = parse_qs(u.query, keep_blank_values=True)
            keys = q.get("key", [])
            if keys and hmac.compare_digest(keys[0], AUTH_TOKEN):
                q.pop("key", None)
                clean_q = urlencode(q, doseq=True)
                target = u.path + (f"?{clean_q}" if clean_q else "")
                is_https = self.headers.get("X-Forwarded-Proto", "").lower() == "https"
                cookie = f"dff_auth={AUTH_TOKEN}; HttpOnly; SameSite=Lax; Path=/"
                if is_https:
                    cookie += "; Secure"
                self.send_response(302)
                self.send_header("Set-Cookie", cookie)
                self.send_header("Location", target)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return "redirected"
        self.send_response(403)
        self.send_header("Content-Length", "0")
        self.end_headers()
        return False

    def do_GET(self):
        auth = self._check_auth(allow_query_login=True)
        if auth is not True:
            return
        if NO_STACKS_READ and urlparse(self.path).path.startswith("/stacks/"):
            self.send_response(403)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        super().do_GET()

    def do_HEAD(self):
        if self._check_auth(allow_query_login=False) is not True:
            return
        if NO_STACKS_READ and urlparse(self.path).path.startswith("/stacks/"):
            self.send_response(403)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        super().do_HEAD()

    def translate_path(self, path):
        # /stacks/<id>/... is served from data/stacks so the viewer can replay captured sweeps.
        p = urlparse(path).path
        if p.startswith("/stacks/"):
            parts = [x for x in p.split("/")[2:] if x]
            if all(is_safe(x) for x in parts):
                return str(DATA / "stacks" / Path(*parts)) if parts else str(DATA / "stacks")
        return super().translate_path(path)

    def _reply(self, code=200, obj=None):
        body = json.dumps(obj or {"ok": True}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        global _total_uploaded
        if self._check_auth(allow_query_login=False) is not True:
            return
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            return self._reply(400, {"error": "bad content-length"})
        if length < 0 or length > MAX_BODY_BYTES:
            return self._reply(413, {"error": "payload too large"})
        with _bytes_lock:
            if _total_uploaded + length > MAX_TOTAL_BYTES:
                return self._reply(413, {"error": "upload quota reached"})
            _total_uploaded += length
        body = self.rfile.read(length)
        if u.path == "/api/log":
            DATA.mkdir(exist_ok=True)
            rec = {"t": time.time(), **json.loads(body or b"{}")}
            with open(DATA / "log.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print("LOG", json.dumps(rec)[:2000], flush=True)
            return self._reply()
        if u.path == "/api/render":
            name = q.get("name", "")
            if not is_safe(name):
                return self._reply(400, {"error": "bad name"})
            d = DATA / "render" / name
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{int(q['i']):05d}.jpg").write_bytes(body)
            return self._reply()
        stack = q.get("stack", "")
        if not is_safe(stack):
            return self._reply(400, {"error": "bad stack id"})
        d = DATA / "stacks" / stack
        d.mkdir(parents=True, exist_ok=True)
        if u.path == "/api/frame":
            i = int(q["i"])
            (d / f"{i:03d}.jpg").write_bytes(body)
            return self._reply()
        if u.path == "/api/meta":
            (d / "meta.json").write_bytes(body)
            print("META", stack, flush=True)
            return self._reply()
        if u.path == "/api/blob":
            name = q.get("name", "")
            if not is_safe(name):
                return self._reply(400, {"error": "bad name"})
            (d / name).write_bytes(body)
            print("BLOB", stack, name, len(body), flush=True)
            return self._reply()
        self._reply(404, {"error": "unknown"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Tiny dev server for depth-from-focus")
    ap.add_argument("port", nargs="?", type=int, default=8000)
    ap.add_argument("--auth-token", default=os.environ.get("DFF_AUTH_TOKEN", ""))
    ap.add_argument("--no-stacks-read", action="store_true")
    ap.add_argument("--max-body-mb", type=int, default=15)
    ap.add_argument("--max-total-mb", type=int, default=2000)
    args = ap.parse_args()
    AUTH_TOKEN = args.auth_token
    NO_STACKS_READ = args.no_stacks_read
    MAX_BODY_BYTES = args.max_body_mb * 1024 * 1024
    MAX_TOTAL_BYTES = args.max_total_mb * 1024 * 1024
    mode = " [auth enabled]" if AUTH_TOKEN else ""
    print(f"serving {WEB} on 127.0.0.1:{args.port}{mode}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
