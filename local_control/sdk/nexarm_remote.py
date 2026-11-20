"""Client for :mod:`nexarm_bridge`.

The public methods mirror the safe, high-level parts of ``NexArm`` while the
serial protocol remains entirely on the computer next to the hardware.  The
client uses only Python's standard library and is suitable for the remote
server behind an SSH tunnel or private network.
"""

from __future__ import annotations

import json
import socket
from typing import Any, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, ProxyHandler, build_opener, urlopen

from nexarm_sdk import (
    ControllerFeedback,
    FirmwareVersion,
    FKResult,
    IKResult,
    NexArmConnectionError,
    NexArmError,
    NexArmIKError,
    NexArmProtocolError,
    NexArmTimeout,
    Pose,
)


class NexArmRemoteError(NexArmError):
    """The bridge rejected a request for a reason not covered by SDK errors."""


def _pose(value: Any) -> Pose:
    if not isinstance(value, dict):
        raise NexArmProtocolError("bridge returned an invalid pose")
    try:
        return Pose(
            float(value["x"]), float(value["y"]), float(value["z"]),
            float(value["pitch"]), float(value["roll"]), float(value["claw"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise NexArmProtocolError("bridge returned an invalid pose") from exc


class NexArmRemote:
    """Authenticated HTTP client for a locally attached NexArm.

    ``base_url`` should point to the bridge, for example
    ``http://127.0.0.1:8765`` after an SSH reverse tunnel is established.
    """

    def __init__(self, base_url: str = "http://127.0.0.1:8765", token: str = "", timeout: float = 10.0):
        base_url = base_url.rstrip("/")
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        if not token:
            raise ValueError("token is required")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.base_url = base_url
        self.token = token
        self.timeout = float(timeout)

    @property
    def connected(self) -> bool:
        """Return the last known bridge connection state without I/O.

        Use :meth:`health` when a current status is needed.  The property is
        kept for compatibility with code that checks a local ``NexArm``.
        """

        return getattr(self, "_last_connected", False)

    def connect(self) -> "NexArmRemote":
        # A liveness response alone cannot prove the USB device is present.
        # Read-only pose feedback validates both HTTP and serial connections.
        self.get_pose()
        return self

    def close(self) -> None:
        self._last_connected = False

    def __enter__(self) -> "NexArmRemote":
        return self.connect()

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def _request(self, method: str, path: str, body: Optional[dict[str, Any]] = None,
                 *, timeout: Optional[float] = None) -> dict[str, Any]:
        data = None if body is None else json.dumps(body, separators=(",", ":"), allow_nan=False).encode("utf-8")
        request_timeout = self.timeout if timeout is None else max(self.timeout, timeout)
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/json",
        }
        if data is not None:
            headers["Content-Type"] = "application/json"
        request = Request(self.base_url + path, data=data, headers=headers, method=method)
        # A reverse SSH tunnel terminates on localhost.  Bypass inherited
        # HTTP proxy environment variables for that endpoint; otherwise a
        # corporate proxy can intercept a request that should never leave the
        # remote server.
        hostname = urlsplit(self.base_url).hostname
        opener = build_opener(ProxyHandler({})) if hostname in {"127.0.0.1", "localhost", "::1"} else None
        try:
            response_context = (opener.open(request, timeout=request_timeout)
                                if opener is not None else urlopen(request, timeout=request_timeout))
            with response_context as response:
                raw = response.read()
                status = response.status
        except HTTPError as exc:
            raw = exc.read()
            status = exc.code
        except (URLError, OSError, socket.timeout, TimeoutError) as exc:
            raise NexArmConnectionError(f"cannot reach NexArm bridge: {exc}") from exc

        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise NexArmProtocolError("bridge returned non-JSON data") from exc
        if not isinstance(payload, dict):
            raise NexArmProtocolError("bridge returned a non-object JSON value")
        if status < 200 or status >= 300 or payload.get("ok") is False:
            error = payload.get("error")
            if isinstance(error, dict):
                code = str(error.get("code", "remote_error"))
                message = str(error.get("message", "bridge rejected request"))
            else:
                code, message = "remote_error", f"bridge returned HTTP {status}"
            if code == "timeout" or status == 504:
                raise NexArmTimeout(message)
            if code == "ik_error" or status == 422:
                raise NexArmIKError(message)
            if code == "connection_error" or status == 503:
                raise NexArmConnectionError(message)
            if code == "protocol_error":
                raise NexArmProtocolError(message)
            raise NexArmRemoteError(f"{code}: {message}")
        if path in {"/v1/pose", "/v1/feedback", "/v1/battery", "/v1/version", "/v1/ik", "/v1/fk", "/v1/move", "/v1/reset", "/v1/stop"}:
            self._last_connected = True
        return payload

    def health(self) -> dict[str, Any]:
        result = self._request("GET", "/v1/health")
        self._last_connected = bool(result.get("arm", {}).get("connected", False))
        return result

    def get_pose(self) -> Pose:
        return _pose(self._request("GET", "/v1/pose")["pose"])

    def get_feedback(self) -> ControllerFeedback:
        """Read one controller packet; never fall back to IK target values."""
        value = self._request("GET", "/v1/feedback").get("feedback")
        if not isinstance(value, dict):
            raise NexArmProtocolError("bridge returned invalid controller feedback")
        servos = value.get("servo_positions")
        response_id = value.get("response_id")
        raw_hex = value.get("raw_args_hex")
        if (value.get("command") != 11 or value.get("servo_units") != "raw_counts"
                or type(response_id) is not int or not 0 <= response_id <= 255
                or not isinstance(raw_hex, str)):
            raise NexArmProtocolError("bridge returned invalid feedback metadata")
        if servos is not None and (not isinstance(servos, list) or len(servos) != 6
                or any(type(v) is not int or not -32768 <= v <= 32767 for v in servos)):
            raise NexArmProtocolError("bridge returned invalid feedback servo positions")
        try:
            raw = bytes.fromhex(raw_hex)
        except ValueError as exc:
            raise NexArmProtocolError("bridge returned invalid feedback payload") from exc
        if len(raw) < 12 or (servos is None and len(raw) != 12) or (servos is not None and len(raw) < 24):
            raise NexArmProtocolError("bridge returned an incomplete feedback payload")
        return ControllerFeedback(_pose(value.get("pose")),
                                  None if servos is None else tuple(servos), response_id, raw_hex)

    def get_battery(self) -> float:
        value = self._request("GET", "/v1/battery").get("volts")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise NexArmProtocolError("bridge returned an invalid battery voltage")
        return float(value)

    def get_firmware_version(self) -> FirmwareVersion:
        value = self._request("GET", "/v1/version").get("version")
        if not isinstance(value, dict):
            raise NexArmProtocolError("bridge returned an invalid firmware version")
        try:
            esp32 = tuple(int(part) for part in str(value["esp32"]).split("."))
            at32 = tuple(int(part) for part in str(value["at32"]).split("."))
        except (KeyError, TypeError, ValueError) as exc:
            raise NexArmProtocolError("bridge returned an invalid firmware version") from exc
        if len(esp32) != 3 or len(at32) != 3:
            raise NexArmProtocolError("bridge returned an invalid firmware version")
        return FirmwareVersion(esp32, at32)

    @staticmethod
    def _pose_body(x: float, y: float, z: float, pitch: float, roll: float, claw: float, duration_ms: int) -> dict[str, Any]:
        return {
            "x": x, "y": y, "z": z, "pitch": pitch, "roll": roll,
            "claw": claw, "duration_ms": duration_ms,
        }

    def solve_ik(self, x: float, y: float, z: float, pitch: float = 0.0, roll: float = 0.0,
                 claw: float = 0.0, duration_ms: int = 1000, *, allow_out_of_bounds: bool = False) -> IKResult:
        body = self._pose_body(x, y, z, pitch, roll, claw, duration_ms)
        body["allow_out_of_bounds"] = allow_out_of_bounds
        result = self._request("POST", "/v1/ik", body).get("result")
        if not isinstance(result, dict):
            raise NexArmProtocolError("bridge returned an invalid IK result")
        # IKResult.as_dict() in the local SDK intentionally returns the pose
        # fields at the top level alongside servo_positions.
        pose_value = result.get("pose", result)
        pose = _pose(pose_value)
        servos = result.get("servo_positions")
        if not isinstance(servos, list) or len(servos) != 6:
            raise NexArmProtocolError("bridge returned invalid IK servo positions")
        try:
            servo_positions = tuple(int(value) for value in servos)
        except (TypeError, ValueError) as exc:
            raise NexArmProtocolError("bridge returned invalid IK servo positions") from exc
        return IKResult(pose, servo_positions)  # type: ignore[arg-type]

    def solve_fk(self, j1: float, j2: float, j3: float, j4: float,
                 roll: float = 0.0, claw: float = 0.0) -> FKResult:
        """Calculate only; never call a motion method with the returned pose."""
        body = dict(zip(("j1", "j2", "j3", "j4", "roll", "claw"),
                        (j1, j2, j3, j4, roll, claw)))
        value = self._request("POST", "/v1/fk", body).get("result")
        if not isinstance(value, dict):
            raise NexArmProtocolError("bridge returned invalid FK result")
        servos = value.get("servo_positions")
        if (not isinstance(servos, list) or len(servos) != 6
                or any(type(v) is not int or not -32768 <= v <= 32767 for v in servos)):
            raise NexArmProtocolError("bridge returned invalid FK servo positions")
        return FKResult(_pose(value.get("pose", value)), tuple(servos))

    def move_pose(self, x: float, y: float, z: float, pitch: float = 0.0, roll: float = 0.0,
                  claw: float = 0.0, duration_ms: int = 1000, *, allow_out_of_bounds: bool = False,
                  wait: bool = False, wait_timeout: Optional[float] = None,
                  position_tolerance_mm: float = 5.0, angle_tolerance_deg: float = 2.0,
                  stable_samples: int = 3) -> Optional[Pose]:
        body = self._pose_body(x, y, z, pitch, roll, claw, duration_ms)
        body.update({
            "allow_out_of_bounds": allow_out_of_bounds, "wait": wait,
            "wait_timeout": wait_timeout, "position_tolerance_mm": position_tolerance_mm,
            "angle_tolerance_deg": angle_tolerance_deg, "stable_samples": stable_samples,
        })
        # Allow the server's entire feedback wait plus time for IK/serial I/O.
        # Never automatically retry a motion after an HTTP timeout: it may
        # already have reached the arm even if its response was lost.
        wait_budget = wait_timeout if wait_timeout is not None else max(8.0, duration_ms / 1000.0 + 5.0)
        value = self._request("POST", "/v1/move", body,
                              timeout=wait_budget + 10.0 if wait else None).get("pose")
        return None if value is None else _pose(value)

    def soft_stop(self, duration_ms: int = 20) -> Pose:
        return _pose(self._request("POST", "/v1/stop", {"duration_ms": duration_ms})["pose"])

    def reset_default(self, duration_ms: int = 2500, *, wait: bool = True) -> Optional[Pose]:
        wait_budget = max(8.0, duration_ms / 1000.0 + 5.0)
        value = self._request("POST", "/v1/reset", {"duration_ms": duration_ms, "wait": wait},
                              timeout=wait_budget + 10.0 if wait else None).get("pose")
        return None if value is None else _pose(value)


__all__ = ["NexArmRemote", "NexArmRemoteError"]
