"""Signed webhooks, so a WMS or ERP can react to counts as they happen.

Header ``Sackcount-Signature: t=<unix>,v1=<hex hmac-sha256 of "t.body">``.
Delivery runs on a background thread with retries on 5xx and network errors.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import queue
import threading
import time
import urllib.error
import urllib.request

log = logging.getLogger(__name__)


def sign(secret: str, body: bytes, ts: int | None = None) -> str:
    ts = int(time.time()) if ts is None else ts
    mac = hmac.new(secret.encode(), f"{ts}.".encode() + body, hashlib.sha256).hexdigest()
    return f"t={ts},v1={mac}"


def verify(secret: str, body: bytes, header: str, tolerance_s: int = 300) -> bool:
    try:
        parts = dict(p.split("=", 1) for p in header.split(","))
        ts = int(parts["t"])
    except (ValueError, KeyError):
        return False
    if abs(time.time() - ts) > tolerance_s:
        return False
    return hmac.compare_digest(sign(secret, body, ts), header)


class WebhookSender:
    def __init__(self, url: str, secret: str, retries: int = 4) -> None:
        self.url, self.secret, self.retries = url, secret, retries
        self._q: queue.Queue[dict | None] = queue.Queue()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def send(self, payload: dict) -> None:
        self._q.put(payload)

    def close(self, timeout: float = 5.0) -> None:
        self._q.put(None)
        self._thread.join(timeout)

    def _loop(self) -> None:
        while (payload := self._q.get()) is not None:
            body = json.dumps(payload, separators=(",", ":")).encode()
            for attempt in range(self.retries):
                req = urllib.request.Request(self.url, data=body, method="POST")
                req.add_header("Content-Type", "application/json")
                if self.secret:
                    req.add_header("Sackcount-Signature", sign(self.secret, body))
                try:
                    with urllib.request.urlopen(req, timeout=10):
                        break
                except urllib.error.HTTPError as e:
                    if e.code < 500 and e.code != 429:
                        log.warning("webhook rejected with %s", e.code)
                        break
                except OSError as e:
                    log.warning("webhook failed: %s", e)
                time.sleep(min(2**attempt, 30))
