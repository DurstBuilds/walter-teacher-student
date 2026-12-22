"""Browser joystick and gamepad input for the Viser twist command.

The page is served over HTTP and streams ``{fwd, turn}`` over a WebSocket.
The Gamepad API runs in the browser, so a Windows host can read a controller
that WSL cannot see. ``create_gui`` is the only caller that starts the servers.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_LOG = logging.getLogger(__name__)
_PAGE_PATH = Path(__file__).with_name("joystick_page.html")
_WRITE_HZ = 30.0
_DEFAULT_HTTP_PORT = 8091
_DEFAULT_WS_PORT = 8092
_DEFAULT_TIMEOUT_S = 0.3
_PAGE_URL = "http://localhost:{port}"

_shared_input: BrowserTwistInput | None = None
_shared_lock = threading.Lock()


def shape(x: float, deadzone: float = 0.08, expo: float = 0.5) -> float:
  """Map a stick axis in ``[-1, 1]`` through a deadzone and cubic expo."""
  clamped = max(-1.0, min(1.0, float(x)))
  magnitude = abs(clamped)
  if magnitude <= deadzone:
    return 0.0
  scaled = (magnitude - deadzone) / (1.0 - deadzone)
  curved = (1.0 - expo) * scaled + expo * (scaled ** 3)
  return math.copysign(curved, clamped)


class BrowserTwistInput:
  """HTTP page plus WebSocket receiver for browser twist commands."""

  def __init__(
    self,
    http_port: int = _DEFAULT_HTTP_PORT,
    ws_port: int = _DEFAULT_WS_PORT,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
  ) -> None:
    """Store bind ports. Servers start in ``start()``."""
    self.http_port = http_port
    self.ws_port = ws_port
    self.timeout_s = timeout_s
    self._lock = threading.Lock()
    self._fwd = 0.0
    self._turn = 0.0
    self._last_rx = 0.0
    self._connected = False
    self._started = False
    self._disabled = False
    self._http: ThreadingHTTPServer | None = None
    self._ws_loop: asyncio.AbstractEventLoop | None = None
    self._ws_stop: asyncio.Future | None = None

  @property
  def enabled(self) -> bool:
    """True after a successful ``start()``."""
    return self._started and not self._disabled

  @property
  def page_url(self) -> str:
    """Joystick page URL for the iframe and the fallback link."""
    return _PAGE_URL.format(port=self.http_port)

  def start(self) -> bool:
    """Bind the HTTP and WebSocket servers. Safe to call more than once."""
    with self._lock:
      if self._started:
        return not self._disabled
      if self._disabled:
        return False
    page = self._load_page()
    if page is None:
      self._disable("joystick page is missing")
      return False
    if not self._start_http(page):
      return False
    if not self._start_ws():
      self._stop_http()
      return False
    with self._lock:
      self._started = True
    return True

  def read(self) -> tuple[float, float, bool]:
    """Return ``(fwd, turn, alive)``. Stale or missing input is zeros."""
    with self._lock:
      if not self._connected:
        return 0.0, 0.0, False
      age = time.monotonic() - self._last_rx
      if age >= self.timeout_s:
        return 0.0, 0.0, False
      return self._fwd, self._turn, True

  def _load_page(self) -> str | None:
    """Read the standalone page and fill in the WebSocket port."""
    try:
      html = _PAGE_PATH.read_text(encoding="utf-8")
    except OSError:
      return None
    return html.replace("__WS_PORT__", str(self.ws_port))

  def _start_http(self, page: str) -> bool:
    """Serve ``page`` on ``0.0.0.0:http_port`` from a daemon thread."""
    handler = _page_handler(page)
    try:
      server = ThreadingHTTPServer(("0.0.0.0", self.http_port), handler)
    except OSError as exc:
      self._disable(f"HTTP port {self.http_port} is unavailable ({exc})")
      return False
    thread = threading.Thread(
      target=server.serve_forever,
      name="browser-twist-http",
      daemon=True,
    )
    thread.start()
    self._http = server
    return True

  def _start_ws(self) -> bool:
    """Run the asyncio WebSocket server on a daemon thread."""
    ready = threading.Event()
    error: list[BaseException] = []

    def _run() -> None:
      loop = asyncio.new_event_loop()
      asyncio.set_event_loop(loop)
      self._ws_loop = loop
      try:
        loop.run_until_complete(self._ws_main(ready, error))
      finally:
        loop.close()

    thread = threading.Thread(target=_run, name="browser-twist-ws", daemon=True)
    thread.start()
    if not ready.wait(timeout=5.0):
      self._disable(f"WebSocket port {self.ws_port} did not start")
      return False
    if error:
      self._disable(f"WebSocket port {self.ws_port} is unavailable ({error[0]})")
      return False
    return True

  async def _ws_main(
    self,
    ready: threading.Event,
    error: list[BaseException],
  ) -> None:
    """Accept joystick clients until the process exits."""
    from websockets.asyncio.server import serve

    self._ws_stop = asyncio.get_running_loop().create_future()
    try:
      async with serve(self._on_client, "0.0.0.0", self.ws_port):
        ready.set()
        await self._ws_stop
    except OSError as exc:
      error.append(exc)
      ready.set()

  async def _on_client(self, websocket) -> None:
    """Store each valid JSON sample. Zero the command when the socket drops."""
    try:
      async for message in websocket:
        self._ingest(message)
    finally:
      self._mark_disconnected()

  def _ingest(self, message: str | bytes) -> None:
    """Parse one ``{fwd, turn}`` payload. Ignore malformed messages."""
    payload = _parse_twist_message(message)
    if payload is None:
      return
    fwd, turn = payload
    with self._lock:
      self._fwd = fwd
      self._turn = turn
      self._last_rx = time.monotonic()
      self._connected = True

  def _mark_disconnected(self) -> None:
    """Drop the live command so the writer sees a dead-man timeout."""
    with self._lock:
      self._fwd = 0.0
      self._turn = 0.0
      self._connected = False

  def _disable(self, reason: str) -> None:
    """Log once and leave the viewer running without browser input."""
    _LOG.warning("Browser twist input disabled: %s", reason)
    with self._lock:
      self._disabled = True
      self._started = False

  def _stop_http(self) -> None:
    """Shut down the HTTP server after a later bind failure."""
    if self._http is None:
      return
    self._http.shutdown()
    self._http.server_close()
    self._http = None


def attach_browser_twist(server, enabled, sliders, input_=None) -> None:
  """Add the Twist-folder checkbox, iframe, and slider writer.

  ``enabled`` and ``sliders`` are the handles created by
  ``UniformVelocityCommand.create_gui``. The writer starts only here, so
  headless training never binds the joystick ports.
  """
  twist_input = input_ if input_ is not None else _default_input()
  started = twist_input.start()
  page_url = twist_input.page_url
  checkbox = server.gui.add_checkbox("Browser joystick / gamepad", initial_value=False)
  server.gui.add_html(
    '<iframe src="'
    + page_url
    + '" allow="gamepad *; autoplay" '
    + 'style="width:100%;height:260px;border:0"></iframe>'
  )
  server.gui.add_markdown(f"[Open joystick page]({page_url})")
  if not started:
    server.gui.add_markdown(
      "Browser joystick ports are unavailable. IJKL and the sliders still work."
    )
    return
  writer = threading.Thread(
    target=_write_sliders,
    args=(checkbox, enabled, sliders, twist_input),
    name="browser-twist-writer",
    daemon=True,
  )
  writer.start()


def _default_input() -> BrowserTwistInput:
  """One process-wide input so a second GUI attach reuses the same ports."""
  global _shared_input
  with _shared_lock:
    if _shared_input is None:
      _shared_input = BrowserTwistInput()
    return _shared_input


def _write_sliders(checkbox, enabled, sliders, twist_input: BrowserTwistInput) -> None:
  """Copy live browser axes onto the twist sliders at about 30 Hz."""
  period = 1.0 / _WRITE_HZ
  was_alive = False
  while True:
    time.sleep(period)
    if not checkbox.value:
      was_alive = False
      continue
    fwd, turn, alive = twist_input.read()
    if alive:
      _apply_live_axes(enabled, sliders, fwd, turn)
      was_alive = True
      continue
    if was_alive:
      _zero_axes(sliders)
      was_alive = False


def _apply_live_axes(enabled, sliders, fwd: float, turn: float) -> None:
  """Enable the twist override and write shaped forward and yaw commands."""
  enabled.value = True
  _set_axis(sliders, 0, shape(fwd))
  _set_axis(sliders, 2, shape(turn))


def _zero_axes(sliders) -> None:
  """Clear forward and yaw once when the browser stream goes stale."""
  _set_axis(sliders, 0, 0.0)
  _set_axis(sliders, 2, 0.0)


def _set_axis(sliders, index: int, unit: float) -> None:
  """Write ``unit * slider.max`` when that axis is a live slider."""
  if index >= len(sliders):
    return
  slider = sliders[index]
  limit = _slider_limit(slider)
  if limit is None:
    return
  slider.value = unit * limit


def _slider_limit(slider) -> float | None:
  """Return the slider max, or None when the axis is locked at zero."""
  maximum = getattr(slider, "max", None)
  minimum = getattr(slider, "min", None)
  if maximum is None:
    return None
  limit = float(maximum)
  if limit == 0.0:
    return None
  if minimum is not None and float(minimum) == limit:
    return None
  return limit


def _parse_twist_message(message: str | bytes) -> tuple[float, float] | None:
  """Return clamped ``(fwd, turn)``, or None when the payload is unusable."""
  if isinstance(message, bytes):
    try:
      message = message.decode("utf-8")
    except UnicodeDecodeError:
      return None
  try:
    payload = json.loads(message)
    fwd = float(payload["fwd"])
    turn = float(payload["turn"])
  except (TypeError, ValueError, KeyError, json.JSONDecodeError):
    return None
  if not math.isfinite(fwd) or not math.isfinite(turn):
    return None
  return max(-1.0, min(1.0, fwd)), max(-1.0, min(1.0, turn))


def _page_handler(page: str):
  """Build a request handler that serves one HTML document."""

  class _JoystickPageHandler(BaseHTTPRequestHandler):
    """Serve the joystick page and ignore every other path."""

    def do_GET(self) -> None:
      """Return the joystick HTML for ``/``."""
      if self.path.split("?", 1)[0] not in ("/", "/index.html", "/joystick_page.html"):
        self.send_error(404)
        return
      body = page.encode("utf-8")
      self.send_response(200)
      self.send_header("Content-Type", "text/html; charset=utf-8")
      self.send_header("Content-Length", str(len(body)))
      self.send_header("Cache-Control", "no-store")
      self.end_headers()
      self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:
      """Keep the viewer log free of per-request HTTP lines."""
      del format, args

  return _JoystickPageHandler
