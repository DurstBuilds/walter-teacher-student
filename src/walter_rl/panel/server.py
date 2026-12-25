"""Local browser panel for playback and training."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from walter_rl.panel.catalog import catalog, list_runs
from walter_rl.panel.commands import (
  PanelError,
  debug_command,
  eval_command,
  play_command,
  summary_text,
  train_command,
)
from walter_rl.panel.jobs import JobBusyError, JobManager
from walter_rl.panel.overlay import (
  OverlayError,
  ensure_active,
  list_presets,
  load_preset,
  panel_schema,
  parse_overlay,
  read_active,
  read_appearance,
  read_launch,
  read_preset,
  rename_teacher_run,
  resolve_teacher_run,
  save_preset,
  write_active,
  write_appearance,
  write_launch,
)
from walter_rl.panel.paths import repo_root
from walter_rl.panel.tensorboard_sidecar import ensure_tensorboard, stop_tensorboard

_HOST = "127.0.0.1"
_DEFAULT_PORT = 8765
_MAX_BODY = 262_144

JOBS = JobManager(repo_root())


class _PanelServer(ThreadingHTTPServer):
  """Serve the panel and its API on one thread per request."""

  daemon_threads = True
  allow_reuse_address = True


class Handler(BaseHTTPRequestHandler):
  """Dispatch the panel page and the JSON API."""

  server_version = "WaLTERPanel/0.1"

  def do_GET(self) -> None:
    """Handle a GET route."""
    self._route("GET")

  def do_POST(self) -> None:
    """Handle a POST route."""
    self._route("POST")

  def log_message(self, fmt: str, *args: object) -> None:
    """Skip the job-status poll so the terminal stays readable."""
    if self.command == "GET" and urlparse(self.path).path == "/api/job":
      return
    super().log_message(fmt, *args)

  def _route(self, method: str) -> None:
    """Run one route, or return an error the page can show."""
    path = urlparse(self.path).path
    route = _ROUTES.get((method, path))
    if route is None:
      self.send_json(404, {"error": "Not found."})
      return
    try:
      route(self)
    except (PanelError, OverlayError) as exc:
      self.send_json(400, {"error": str(exc)})
    except JobBusyError as exc:
      self.send_json(409, {"error": str(exc)})

  def read_json(self) -> dict:
    """Return the request body as an object."""
    return _read_json(self)

  def send_json(self, status: int, payload: dict) -> None:
    """Write one JSON response."""
    body = json.dumps(payload).encode()
    _send_bytes(self, status, body, "application/json")


def serve(port: int = _DEFAULT_PORT) -> None:
  """Listen on localhost until the process is interrupted."""
  root = repo_root()
  tb_url, tb_proc = ensure_tensorboard(root)
  try:
    httpd = _PanelServer((_HOST, port), Handler)
  except OSError as exc:
    stop_tensorboard(tb_proc)
    raise SystemExit(f"Could not listen on {_HOST}:{port}. {exc}") from exc
  print(f"WaLTER panel at http://{_HOST}:{port}", flush=True)
  if tb_url and tb_proc is not None:
    print(f"TensorBoard at {tb_url}", flush=True)
  elif tb_url:
    print(f"TensorBoard already at {tb_url}", flush=True)
  else:
    print(
      "TensorBoard not started (already elsewhere or missing). "
      "Use: uv run tensorboard --logdir logs/rsl_rl",
      flush=True,
    )
  try:
    httpd.serve_forever()
  except KeyboardInterrupt:
    print("\nStopped.")
  finally:
    JOBS.stop()
    stop_tensorboard(tb_proc)
    httpd.server_close()


def _favicon(handler: Handler) -> None:
  """Answer the browser's icon request with an empty response."""
  handler.send_response(204)
  handler.end_headers()


def _page(handler: Handler) -> None:
  """Serve the control panel."""
  page = Path(__file__).with_name("index.html").read_bytes()
  _send_bytes(handler, 200, page, "text/html; charset=utf-8")


def _catalog_route(handler: Handler) -> None:
  """Serve scenes, policies, and defaults."""
  handler.send_json(200, catalog())


def _checkpoints(handler: Handler) -> None:
  """Serve saved checkpoints grouped by run."""
  handler.send_json(200, {"runs": list_runs(repo_root())})


def _job(handler: Handler) -> None:
  """Serve the current session."""
  handler.send_json(200, JOBS.snapshot())


def _play(handler: Handler) -> None:
  """Save the armed overlay, then start playback."""
  body = handler.read_json()
  _store_values(body)
  _start(handler, "play", play_command, body)


def _train(handler: Handler) -> None:
  """Save the posted overlay, then start a new or continued training run."""
  body = handler.read_json()
  _store_values(body)
  _start(handler, "train", train_command, body)


def _evaluate(handler: Handler) -> None:
  """Start a headless evaluation of one checkpoint."""
  _start(handler, "eval", eval_command)


def _debug(handler: Handler) -> None:
  """Save the armed gains, then open the teacher-terrain action sliders."""
  body = handler.read_json()
  _store_values(body)
  _start(handler, "debug", debug_command, body)


def _config(handler: Handler) -> None:
  """Serve the armed overlay, the field schema, and preset names."""
  values, warning = read_active(repo_root())
  appearance, appearance_saved = read_appearance(repo_root())
  payload = {
    "values": values,
    "schema": panel_schema(),
    "presets": list_presets(repo_root()),
    "launch": read_launch(repo_root()),
    "appearance": appearance,
    "appearance_saved": appearance_saved,
  }
  if warning:
    payload["warning"] = warning
  handler.send_json(200, payload)


def _save_appearance(handler: Handler) -> None:
  """Remember the theme, brightness, font size, font weight, and training-params fold."""
  saved = write_appearance(repo_root(), handler.read_json())
  handler.send_json(200, saved)


def _save_launch(handler: Handler) -> None:
  """Remember the typed run suffix and the other launch fields."""
  saved = write_launch(repo_root(), handler.read_json())
  handler.send_json(200, saved)


def _save_config(handler: Handler) -> None:
  """Replace the armed overlay with the posted values."""
  body = handler.read_json()
  raw = body.get("values", body)
  if not isinstance(raw, dict):
    raise PanelError("Expected the current settings.")
  overlay = parse_overlay(raw)
  write_active(repo_root(), overlay)
  handler.send_json(200, _config_payload(overlay))


def _save_preset(handler: Handler) -> None:
  """Save the posted overlay under a name and keep the armed file in sync."""
  body = handler.read_json()
  raw = body.get("values")
  if not isinstance(raw, dict):
    raise PanelError("Expected the current settings.")
  overlay = parse_overlay(raw)
  write_active(repo_root(), overlay)
  saved = save_preset(
    repo_root(),
    body.get("name"),
    overlay,
    body.get("run_name", ""),
  )
  payload = _config_payload(overlay)
  payload["name"] = saved
  handler.send_json(200, payload)


def _load_preset(handler: Handler) -> None:
  """Load one named preset into the armed overlay."""
  body = handler.read_json()
  overlay = load_preset(repo_root(), body.get("name"))
  handler.send_json(200, _config_payload(overlay))


def _preview_preset(handler: Handler) -> None:
  """Return one saved overlay without arming it."""
  query = parse_qs(urlparse(handler.path).query)
  names = query.get("name") or []
  overlay = read_preset(repo_root(), names[0] if names else "")
  handler.send_json(200, {"values": overlay})


def _rename(handler: Handler) -> None:
  """Rename a privileged-teacher run that is not in use."""
  body = handler.read_json()
  path = resolve_teacher_run(repo_root(), body.get("dir"))
  if JOBS.uses_directory(path):
    raise PanelError("Stop the current session before renaming this run.")
  renamed = rename_teacher_run(repo_root(), body.get("dir"), body.get("name"))
  handler.send_json(200, {"dir": renamed, "runs": list_runs(repo_root())})


def _stop(handler: Handler) -> None:
  """Stop the current session."""
  JOBS.stop()
  handler.send_json(200, JOBS.snapshot())


def _start(handler: Handler, kind: str, build, body: dict | None = None) -> None:
  """Validate a request and spawn its process."""
  if body is None:
    body = handler.read_json()
  command = build(repo_root(), body)
  if kind == "train":
    write_launch(repo_root(), body)
  JOBS.start(kind, command, summary_text(body))
  handler.send_json(200, JOBS.snapshot())


def _store_values(body: dict) -> None:
  """Write a posted overlay, or create the default file when none exists."""
  raw = body.get("values")
  if isinstance(raw, dict):
    write_active(repo_root(), parse_overlay(raw))
    return
  ensure_active(repo_root())


def _config_payload(overlay: dict) -> dict:
  """Values plus the preset list, without repeating the schema."""
  return {"values": overlay, "presets": list_presets(repo_root())}


def _read_json(handler: BaseHTTPRequestHandler) -> dict:
  """Parse a small JSON object from the request body."""
  raw = handler.rfile.read(_content_length(handler))
  if not raw:
    raise PanelError("Expected a JSON body.")
  try:
    payload = json.loads(raw)
  except json.JSONDecodeError as exc:
    raise PanelError("Expected JSON.") from exc
  if not isinstance(payload, dict):
    raise PanelError("Expected a JSON object.")
  return payload


def _content_length(handler: BaseHTTPRequestHandler) -> int:
  """Return a body size the server is willing to read."""
  raw = handler.headers.get("Content-Length", "0")
  try:
    length = int(raw)
  except ValueError as exc:
    raise PanelError("Expected a JSON body.") from exc
  if length < 0 or length > _MAX_BODY:
    raise PanelError("Request is too large.")
  return length


def _send_bytes(
  handler: BaseHTTPRequestHandler,
  status: int,
  body: bytes,
  content_type: str,
) -> None:
  """Write a response with an explicit length."""
  handler.send_response(status)
  handler.send_header("Content-Type", content_type)
  handler.send_header("Content-Length", str(len(body)))
  handler.send_header("Cache-Control", "no-store")
  handler.end_headers()
  handler.wfile.write(body)


_ROUTES = {
  ("GET", "/"): _page,
  ("GET", "/favicon.ico"): _favicon,
  ("GET", "/api/catalog"): _catalog_route,
  ("GET", "/api/checkpoints"): _checkpoints,
  ("GET", "/api/job"): _job,
  ("GET", "/api/config"): _config,
  ("GET", "/api/presets"): _preview_preset,
  ("POST", "/api/config"): _save_config,
  ("POST", "/api/appearance"): _save_appearance,
  ("POST", "/api/launch"): _save_launch,
  ("POST", "/api/presets"): _save_preset,
  ("POST", "/api/presets/load"): _load_preset,
  ("POST", "/api/runs/rename"): _rename,
  ("POST", "/api/play"): _play,
  ("POST", "/api/train"): _train,
  ("POST", "/api/eval"): _evaluate,
  ("POST", "/api/debug"): _debug,
  ("POST", "/api/job/stop"): _stop,
}
