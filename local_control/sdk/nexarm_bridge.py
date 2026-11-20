#!/usr/bin/env python3
"""HTTP bridge for a NexArm connected to the local computer.

The bridge owns the USB serial connection and exposes a small, authenticated
JSON API.  It is intended to run on the computer that has the arm attached;
the remote machine can reach it directly over a private network or through an
SSH reverse tunnel.  Importing this module never connects to the arm and never
sends a motion command.

Run locally::

    python nexarm_bridge.py --port 8765 --arm-port /dev/ttyUSB0

The default bind address is localhost on purpose.  See REMOTE_CONTROL.md for
the recommended reverse-tunnel setup.
"""

from __future__ import annotations

import argparse
import hmac
import json
import logging
import math
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import secrets
import signal
import threading
import time
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

from nexarm_sdk import (
    DEFAULT_POSE,
    IKResult,
    NexArm,
    NexArmConnectionError,
    NexArmError,
    NexArmIKError,
    NexArmProtocolError,
    NexArmTimeout,
    Pose,
)


LOG = logging.getLogger("nexarm.bridge")
MAX_BODY_BYTES = 1024 * 1024
API_VERSION = "1"


class MotionCancelled(NexArmError):
    """A newer move or stop interrupted a pending feedback wait."""


def _jsonable(value: Any) -> Any:
    if isinstance(value, Pose):
        return value.as_dict()
    if isinstance(value, IKResult):
        return value.as_dict()
    if hasattr(value, "as_dict"):
        return value.as_dict()
    return value


class ArmService:
    """Serialise access to one local NexArm instance.

    The serial device is opened lazily.  This lets the bridge start before the
    USB cable is plugged in while making every hardware failure explicit in
    the HTTP response.  A single lock protects the serial protocol because a
    NexArm request/response exchange cannot be interleaved safely.
    """

    def __init__(
        self,
        port: Optional[str] = None,
        timeout: float = 1.0,
        arm_factory: Callable[..., NexArm] = NexArm,
    ) -> None:
        self.port = port
        self.timeout = float(timeout)
        self._arm_factory = arm_factory
        self._arm: Optional[NexArm] = None
        self._lock = threading.RLock()
        self._last_error: Optional[str] = None
        self._motion_generation = 0

    @property
    def arm(self) -> NexArm:
        with self._lock:
            if self._arm is None:
                kwargs: dict[str, Any] = {"timeout": self.timeout}
                if self.port is not None:
                    kwargs["port"] = self.port
                self._arm = self._arm_factory(**kwargs)
            if not self._arm.connected:
                self._arm.connect()
            self._last_error = None
            return self._arm

    def call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        if method == "move_pose":
            return self.move_pose(*args, **kwargs)
        if method == "reset_default":
            return self.move_pose(*DEFAULT_POSE, **kwargs)
        with self._lock:
            if method == "soft_stop":
                self._motion_generation += 1
            return self._call_locked(method, *args, **kwargs)

    def _call_locked(self, method: str, *args: Any, **kwargs: Any) -> Any:
        try:
            return getattr(self.arm, method)(*args, **kwargs)
        except (NexArmConnectionError, NexArmTimeout) as exc:
            self._last_error = str(exc)
            # Re-discover/reopen a replaced USB device on the next request.
            if self._arm is not None:
                self._arm.close()
                self._arm = None
            raise
        except NexArmError as exc:
            self._last_error = str(exc)
            raise

    def move_pose(
        self, x: float, y: float, z: float, pitch: float = 0.0,
        roll: float = 0.0, claw: float = 0.0, duration_ms: int = 1000,
        *, allow_out_of_bounds: bool = False, wait: bool = False,
        wait_timeout: Optional[float] = None, position_tolerance_mm: float = 5.0,
        angle_tolerance_deg: float = 2.0, stable_samples: int = 3,
    ) -> Optional[Pose]:
        """Send atomically, then poll without monopolising the serial lock.

        A stop/new move may interrupt a wait between serial transactions. A
        request already using the serial protocol still has to finish first.
        """
        tolerances = (position_tolerance_mm, angle_tolerance_deg)
        if not all(math.isfinite(value) and value > 0 for value in tolerances):
            raise ValueError("completion tolerances must be finite and positive")
        if stable_samples < 1:
            raise ValueError("stable_samples must be >= 1")
        timeout = wait_timeout if wait_timeout is not None else max(8.0, duration_ms / 1000.0 + 5.0)
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("wait_timeout must be finite and positive")
        with self._lock:
            self._call_locked(
                "move_pose", x, y, z, pitch, roll, claw,
                duration_ms=duration_ms, allow_out_of_bounds=allow_out_of_bounds,
                wait=False,
            )
            self._motion_generation += 1
            generation = self._motion_generation
            sent_at = time.monotonic()
        if not wait:
            return None
        # Small targets may already be within the tolerance before the arm
        # starts moving. Do not accept that initial feedback as completion.
        not_before = sent_at + duration_ms / 1000.0
        deadline = sent_at + timeout
        matches = 0
        last_pose: Optional[Pose] = None
        errors: Optional[dict[str, Any]] = None
        while time.monotonic() < deadline:
            with self._lock:
                if generation != self._motion_generation:
                    raise MotionCancelled("feedback wait interrupted by a newer move or stop")
                last_pose = self._call_locked("get_pose")
            errors = NexArm._pose_errors(
                last_pose, x=x, y=y, z=z, pitch=pitch, roll=roll, claw=claw,
            )
            matched = (time.monotonic() >= not_before and
                       max(errors["position_mm"]) <= position_tolerance_mm and
                       max(errors["angle_deg"]) <= angle_tolerance_deg)
            matches = matches + 1 if matched else 0
            if matches >= stable_samples:
                with self._lock:
                    if generation != self._motion_generation:
                        raise MotionCancelled("feedback wait interrupted by a newer move or stop")
                return last_pose
            time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
        raise NexArmTimeout(
            f"Pose did not reach target within {timeout:.1f}s; "
            f"last_pose={last_pose.as_dict() if last_pose else None}, errors={errors}"
        )

    def status(self) -> dict[str, Any]:
        with self._lock:
            connected = bool(self._arm is not None and self._arm.connected)
            return {
                "connected": connected,
                "port": self._arm.port if self._arm is not None else self.port,
                "last_error": self._last_error,
            }

    def close(self) -> None:
        with self._lock:
            if self._arm is not None:
                self._arm.close()
                self._arm = None


def _require_number(body: dict[str, Any], name: str, default: Any = None) -> float:
    if name not in body:
        if default is not None:
            return float(default)
        raise ValueError(f"missing field: {name}")
    value = body[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"field {name} must be a number")
    return float(value)


def _pose_request(body: dict[str, Any]) -> tuple[float, float, float, float, float, float]:
    return (
        _require_number(body, "x"),
        _require_number(body, "y"),
        _require_number(body, "z"),
        _require_number(body, "pitch", 0.0),
        _require_number(body, "roll", 0.0),
        _require_number(body, "claw", 0.0),
    )


def _integer(body: dict[str, Any], name: str, default: int) -> int:
    value = body.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"field {name} must be an integer")
    if int(value) != value:
        raise ValueError(f"field {name} must be an integer")
    return int(value)


def _boolean(body: dict[str, Any], name: str, default: bool) -> bool:
    value = body.get(name, default)
    if not isinstance(value, bool):
        raise ValueError(f"field {name} must be a boolean")
    return value


def _optional_finite_number(body: dict[str, Any], name: str) -> Optional[float]:
    value = body.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"field {name} must be a finite number")
    return float(value)


class BridgeRequestHandler(BaseHTTPRequestHandler):
    """Request handler; attributes are supplied by ``make_server``."""

    server_version = "NexArmBridge/1"
    protocol_version = "HTTP/1.1"
    service: ArmService
    token: str

    def log_message(self, format: str, *args: Any) -> None:
        LOG.info("%s - %s", self.address_string(), format % args)

    def _write_json(self, status: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True

    def _error(self, status: int, code: str, message: str) -> None:
        self._write_json(status, {"ok": False, "error": {"code": code, "message": message}})

    def _authenticated(self) -> bool:
        path = urlsplit(self.path).path
        if path == "/health":
            return True
        value = self.headers.get("Authorization", "")
        supplied = value[7:] if value.startswith("Bearer ") else ""
        if not self.token or not hmac.compare_digest(supplied.encode("utf-8"), self.token.encode("utf-8")):
            self._error(HTTPStatus.UNAUTHORIZED, "unauthorized", "invalid or missing bearer token")
            return False
        return True

    def _read_json(self) -> dict[str, Any]:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise ValueError("Content-Length is required")
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise ValueError("invalid Content-Length") from exc
        if length < 0 or length > MAX_BODY_BYTES:
            raise ValueError("request body is too large")
        data = self.rfile.read(length)
        try:
            value = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("request body must be valid UTF-8 JSON") from exc
        if not isinstance(value, dict):
            raise ValueError("request body must be a JSON object")
        return value

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        if not self._authenticated():
            return
        path = urlsplit(self.path).path.rstrip("/") or "/"
        try:
            if path == "/health":
                self._write_json(HTTPStatus.OK, {"ok": True, "service": "nexarm-bridge", "api_version": API_VERSION})
            elif path == "/v1/health":
                self._write_json(HTTPStatus.OK, {"ok": True, "api_version": API_VERSION, "arm": self.service.status()})
            elif path == "/v1/pose":
                self._write_json(HTTPStatus.OK, {"ok": True, "pose": _jsonable(self.service.call("get_pose"))})
            elif path == "/v1/feedback":
                self._write_json(HTTPStatus.OK, {"ok": True, "feedback": _jsonable(self.service.call("get_feedback"))})
            elif path == "/v1/battery":
                self._write_json(HTTPStatus.OK, {"ok": True, "volts": self.service.call("get_battery")})
            elif path == "/v1/version":
                self._write_json(HTTPStatus.OK, {"ok": True, "version": _jsonable(self.service.call("get_firmware_version"))})
            else:
                self._error(HTTPStatus.NOT_FOUND, "not_found", "unknown endpoint")
        except Exception as exc:  # central mapping keeps the handler small
            self._handle_exception(exc)

    def do_POST(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        if not self._authenticated():
            return
        path = urlsplit(self.path).path.rstrip("/") or "/"
        try:
            body = self._read_json()
            if path == "/v1/fk":
                joints = tuple(_require_number(body, key) for key in ("j1", "j2", "j3", "j4"))
                result = self.service.call("solve_fk", *joints,
                                           roll=_require_number(body, "roll", 0.0),
                                           claw=_require_number(body, "claw", 0.0))
                self._write_json(HTTPStatus.OK, {"ok": True, "result": _jsonable(result)})
            elif path == "/v1/ik":
                pose = _pose_request(body)
                result = self.service.call(
                    "solve_ik",
                    *pose,
                    duration_ms=_integer(body, "duration_ms", 1000),
                    allow_out_of_bounds=_boolean(body, "allow_out_of_bounds", False),
                )
                self._write_json(HTTPStatus.OK, {
                    "ok": True,
                    "result": {
                        "pose": result.pose.as_dict(),
                        "servo_positions": list(result.servo_positions),
                    },
                })
            elif path == "/v1/move":
                pose = _pose_request(body)
                wait = _boolean(body, "wait", False)
                result = self.service.call(
                    "move_pose",
                    *pose,
                    duration_ms=_integer(body, "duration_ms", 1000),
                    allow_out_of_bounds=_boolean(body, "allow_out_of_bounds", False),
                    wait=wait,
                    wait_timeout=_optional_finite_number(body, "wait_timeout"),
                    position_tolerance_mm=_require_number(body, "position_tolerance_mm", 5.0),
                    angle_tolerance_deg=_require_number(body, "angle_tolerance_deg", 2.0),
                    stable_samples=_integer(body, "stable_samples", 3),
                )
                self._write_json(HTTPStatus.OK, {"ok": True, "accepted": True, "waited": wait, "pose": _jsonable(result)})
            elif path == "/v1/reset":
                result = self.service.call(
                    "reset_default",
                    duration_ms=_integer(body, "duration_ms", 2500),
                    wait=_boolean(body, "wait", True),
                )
                self._write_json(HTTPStatus.OK, {"ok": True, "accepted": True, "pose": _jsonable(result)})
            elif path == "/v1/stop":
                result = self.service.call(
                    "soft_stop", duration_ms=_integer(body, "duration_ms", 20)
                )
                self._write_json(HTTPStatus.OK, {"ok": True, "pose": _jsonable(result)})
            else:
                self._error(HTTPStatus.NOT_FOUND, "not_found", "unknown endpoint")
        except Exception as exc:
            self._handle_exception(exc)

    def _handle_exception(self, exc: Exception) -> None:
        if isinstance(exc, (ValueError, TypeError)):
            self._error(HTTPStatus.BAD_REQUEST, "invalid_request", str(exc))
        elif isinstance(exc, NexArmIKError):
            self._error(HTTPStatus.UNPROCESSABLE_ENTITY, "ik_error", str(exc))
        elif isinstance(exc, MotionCancelled):
            self._error(HTTPStatus.CONFLICT, "motion_cancelled", str(exc))
        elif isinstance(exc, NexArmTimeout):
            self._error(HTTPStatus.GATEWAY_TIMEOUT, "timeout", str(exc))
        elif isinstance(exc, NexArmConnectionError):
            self._error(HTTPStatus.SERVICE_UNAVAILABLE, "connection_error", str(exc))
        elif isinstance(exc, NexArmProtocolError):
            self._error(HTTPStatus.BAD_GATEWAY, "protocol_error", str(exc))
        elif isinstance(exc, NexArmError):
            self._error(HTTPStatus.BAD_GATEWAY, "arm_error", str(exc))
        else:
            LOG.exception("unexpected bridge error")
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "internal_error", "internal bridge error")


def make_server(bind: str, port: int, token: str, service: ArmService) -> ThreadingHTTPServer:
    """Create a configured server without starting its event loop."""

    if not token:
        raise ValueError("a nonempty bearer token is required")

    class ConfiguredHandler(BridgeRequestHandler):
        pass

    ConfiguredHandler.service = service
    ConfiguredHandler.token = token
    server = ThreadingHTTPServer((bind, port), ConfiguredHandler)
    server.daemon_threads = True
    return server


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve a locally attached NexArm over an authenticated HTTP API")
    parser.add_argument("--bind", default="127.0.0.1", help="listen address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="listen port (default: 8765)")
    parser.add_argument("--arm-port", help="local serial port; otherwise auto-detect")
    parser.add_argument("--timeout", type=float, default=1.0, help="serial response timeout in seconds")
    parser.add_argument("--token", default=os.environ.get("NEXARM_TOKEN"), help="bearer token (or NEXARM_TOKEN); generated if omitted")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    token = args.token or secrets.token_urlsafe(32)
    service = ArmService(port=args.arm_port, timeout=args.timeout)
    server = make_server(args.bind, args.port, token, service)
    print(f"NexArm bridge listening on http://{args.bind}:{server.server_address[1]}", flush=True)
    print(f"NEXARM_TOKEN={token}", flush=True)
    print("The serial device is opened lazily; no motion is sent at startup.", flush=True)

    def stop_handler(signum: int, _frame: Any) -> None:
        LOG.info("received signal %s; stopping bridge", signum)
        # BaseServer.shutdown waits for serve_forever to leave its loop and
        # therefore must run from a different thread than the signal handler.
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, stop_handler)
    signal.signal(signal.SIGTERM, stop_handler)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        service.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
