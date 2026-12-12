"""Local page that shows the latest NES frame and the world-model loss.

The training process serves the page. Open the printed URL in a browser.
The image is the frame the emulator just produced; the chart is the
reconstruction term of the world-model loss, which is also the curiosity
reward.
"""

from __future__ import annotations

import json
import struct
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Mario curiosity</title>
<style>
  body { margin: 0; font: 15px/1.4 ui-sans-serif, system-ui, sans-serif;
         background: #111; color: #eee; }
  main { display: flex; gap: 24px; padding: 24px; align-items: flex-start;
         flex-wrap: wrap; }
  img { width: 512px; height: 480px; image-rendering: pixelated;
        background: #000; }
  canvas { width: 512px; height: 280px; background: #1b1b1b; }
  h1 { font-size: 18px; font-weight: 600; margin: 0 0 8px; }
  p { margin: 0 0 12px; color: #bbb; }
</style>
</head>
<body>
<main>
  <section>
    <h1>Gameplay</h1>
    <img id="game" alt="latest NES frame">
  </section>
  <section>
    <h1>World-model reconstruction loss</h1>
    <p id="stats">waiting for the first update</p>
    <canvas id="loss" width="512" height="280"></canvas>
  </section>
</main>
<script>
const img = document.getElementById("game");
const stats = document.getElementById("stats");
const canvas = document.getElementById("loss");
const ctx = canvas.getContext("2d");
async function tick() {
  img.src = "/frame.png?t=" + Date.now();
  try {
    const data = await (await fetch("/metrics.json?t=" + Date.now())).json();
    const hist = data.history || [];
    const last = hist.length ? hist[hist.length - 1] : null;
    if (last) {
      stats.textContent = "step " + last.step
        + "  recon " + last.recon.toFixed(4)
        + "  kl " + last.kl.toFixed(4)
        + "  actor " + last.actor.toFixed(4)
        + "  intrinsic " + last.intrinsic.toFixed(4);
    }
    draw(hist.map(row => row.recon));
  } catch (err) {
    stats.textContent = "metrics unavailable";
  }
}
function draw(series) {
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = "#333";
  ctx.strokeRect(0.5, 0.5, w - 1, h - 1);
  if (!series.length) return;
  const lo = Math.min(...series);
  const hi = Math.max(...series);
  const span = hi - lo || 1;
  ctx.beginPath();
  series.forEach((value, i) => {
    const x = series.length === 1 ? w / 2 : (i / (series.length - 1)) * (w - 16) + 8;
    const y = h - 8 - ((value - lo) / span) * (h - 16);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = "#7CFFB2";
  ctx.lineWidth = 2;
  ctx.stroke();
}
setInterval(tick, 500);
tick();
</script>
</body>
</html>
"""


def encode_png(rgb: np.ndarray) -> bytes:
    """RGB uint8 HWC to a PNG byte string. Uses only the standard library."""
    image = np.ascontiguousarray(rgb, dtype=np.uint8)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"expected HWC RGB, got {image.shape}")
    height, width, _ = image.shape
    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    return b"".join(
        (
            b"\x89PNG\r\n\x1a\n",
            chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)),
            chunk(b"IDAT", zlib.compress(raw, 1)),
            chunk(b"IEND", b""),
        )
    )


class Viewer:
    """Serves `/`, `/frame.png`, and `/metrics.json` on localhost."""

    def __init__(self, port: int = 8765, host: str = "127.0.0.1", history: int = 240):
        self.port = port
        self.host = host
        self._history_limit = history
        self._lock = threading.Lock()
        self._png = encode_png(np.zeros((240, 256, 3), dtype=np.uint8))
        self._history: list[dict[str, float]] = []
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        viewer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path == "/":
                    body = _PAGE.encode()
                    content_type = "text/html; charset=utf-8"
                elif path == "/frame.png":
                    with viewer._lock:
                        body = viewer._png
                    content_type = "image/png"
                elif path == "/metrics.json":
                    with viewer._lock:
                        payload = {"history": list(viewer._history)}
                    body = json.dumps(payload).encode()
                    content_type = "application/json"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt: str, *args: object) -> None:
                return

        self._handler = Handler

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    def start(self) -> None:
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    def set_frame(self, rgb: np.ndarray) -> None:
        png = encode_png(rgb)
        with self._lock:
            self._png = png

    def add_metrics(self, step: int, metrics: dict[str, float]) -> None:
        row = {"step": float(step)}
        for key in ("recon", "kl", "actor", "value", "intrinsic", "loss"):
            row[key] = float(metrics.get(key, 0.0))
        with self._lock:
            self._history.append(row)
            if len(self._history) > self._history_limit:
                del self._history[: len(self._history) - self._history_limit]
