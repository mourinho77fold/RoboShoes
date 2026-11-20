"""Native ESP-NOW expert target capture through the ACT follower firmware.

Unlike hardware.py's Cartesian SDK, this module's state/action are SIX RAW
SERVO COUNTS. No degree/FK conversion or Cartesian IK is attempted. Only the
matching ACT JSONL firmware is supported. Import/construction has no I/O.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import select
import secrets
import termios
import time
from typing import Any
import numpy as np

from .hardware import (AdvisoryLock, Command, HardwareError, MotionDisabledError,
                       SafetyError, SafetyLimits, vector6)

PROTOCOL = "nexarm-act-counts-v1"
COUNT_NAMES = tuple(f"servo_{i}_count" for i in range(1, 7))


def counts6(value, name="servo counts"):
    result = vector6(value, name)
    if np.any(result != np.rint(result)) or np.any(result < 0) or np.any(result > 4096):
        raise ValueError(f"{name} must be six integer raw counts in [0,4096]")
    return result.astype(np.int32)


def _bounded_int(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low},{high}]")
    return value


class _SerialJSON:
    """One outstanding JSONL request. Never retries an ambiguous request."""
    def __init__(self, port, timeout_s):
        self.port, self.timeout_s = port, timeout_s
        self.fd = None
        self.buffer = bytearray()
    def connect(self):
        if self.fd is not None:
            return
        fd = os.open(self.port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            attrs = termios.tcgetattr(fd)
            attrs[0], attrs[1], attrs[2], attrs[3] = 0, 0, termios.CS8 | termios.CREAD | termios.CLOCAL, 0
            attrs[4] = attrs[5] = termios.B115200
            attrs[6][termios.VMIN], attrs[6][termios.VTIME] = 0, 0
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
            # Opening USB UART can reset ESP32. Boot is observe-only; no motion.
            time.sleep(.3)
            termios.tcflush(fd, termios.TCIFLUSH)
            self.fd = fd
        except BaseException:
            os.close(fd)
            raise
    def request(self, request):
        if self.fd is None:
            raise HardwareError("serial bridge not connected")
        payload = (json.dumps(request, separators=(",", ":"), allow_nan=False) + chr(10)).encode()
        deadline = time.monotonic() + self.timeout_s
        offset = 0
        while offset < len(payload):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise HardwareError("serial request write timeout; result unknown, no retry")
            if select.select([], [self.fd], [], remaining)[1]:
                offset += os.write(self.fd, payload[offset:])
        while time.monotonic() < deadline:
            while bytes([10]) in self.buffer:
                line, _, rest = self.buffer.partition(bytes([10]))
                self.buffer = bytearray(rest)
                if not line.strip().startswith(b"{"):
                    continue  # ESP ROM boot text only; never a protocol response.
                try:
                    def reject_constant(item):
                        raise ValueError(item)
                    response = json.loads(line, parse_constant=reject_constant)
                except (ValueError, UnicodeDecodeError) as exc:
                    raise HardwareError("malformed JSON response; no retry") from exc
                if not isinstance(response, dict):
                    raise HardwareError("firmware response must be a JSON object")
                if response.get("id") == request["id"]:
                    return response
                raise HardwareError("firmware response id mismatch; no retry")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if select.select([self.fd], [], [], remaining)[0]:
                chunk = os.read(self.fd, 4096)
                if not chunk:
                    raise HardwareError("serial bridge disconnected; result unknown")
                self.buffer.extend(chunk)
                if len(self.buffer) > 16384:
                    raise HardwareError("serial response exceeds 16 KiB limit")
        raise HardwareError("serial response timeout; motion result may be unknown, never retry")
    def close(self):
        if self.fd is not None:
            fd, self.fd = self.fd, None
            os.close(fd)
        self.buffer.clear()


class EspNowArmAdapter:
    """Single follower USB resource: state, selected wireless target and writes.

    connect performs READ only. take_control is explicit and sends NO motion.
    EspNowLeaderSource pins the token it selected; later feedback READ calls
    never replace this token. Firmware checks the exact pinned snapshot.
    """
    is_mock = False
    control_mode = "servo_counts"
    def __init__(self, config, *, transport=None):
        self.config = dict(config.get("robot", config))
        port = self.config.get("port")
        if not isinstance(port, str) or not port.strip():
            raise ValueError("espnow_serial requires an explicit follower port")
        self.port = str(Path(port).expanduser().resolve())
        self.identity = "serial:" + self.port
        timeout = self.config.get("timeout_s", .5)
        if isinstance(timeout, bool) or not isinstance(timeout, (int,float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout_s must be finite and positive")
        self.transport = transport or _SerialJSON(self.port, float(timeout))
        self._lock = AdvisoryLock(self.identity, self.config.get("lock_directory"))
        self.connected = False
        self.mode = "observe"
        self._next_id = 1
        self._client_session = secrets.token_hex(8)
        self._selected_target = None
        self.last_snapshot = None
        self.selected_snapshot = None
        self.last_ack = None
        self._faulted = False
    def _request(self, cmd, **values):
        if not self.connected:
            raise HardwareError("ESP-NOW arm not connected")
        if self._faulted:
            raise HardwareError("ESP-NOW transport faulted; new process and operator review required")
        request_id = self._next_id
        self._next_id += 1
        request = {"id": request_id, "client_session": self._client_session, "cmd": cmd, **values}
        before = time.monotonic()
        try:
            response = self.transport.request(request)
            after = time.monotonic()
            if not isinstance(response, dict) or response.get("id") != request_id or response.get("protocol") != PROTOCOL:
                raise HardwareError("not the matching ACT raw-count firmware/protocol")
            if response.get("ok") is not True:
                raise HardwareError(f"firmware rejected {cmd}: {response.get('error', 'unknown')}")
            response = dict(response, local_request_monotonic_s=before, local_response_monotonic_s=after)
            self.mode = response.get("mode", self.mode)
            return response
        except BaseException:
            self._faulted = True
            raise
    def connect(self):
        if self.connected:
            return self
        self._lock.acquire()
        try:
            self.transport.connect()
            self.connected = True
            self.read_snapshot()
        except BaseException:
            self.close()
            raise
        return self
    def read_snapshot(self):
        response = self._request("READ", refresh=True)
        try:
            counts6(response["state_counts"], "firmware state_counts")
            age = response["feedback_age_ms"]
            if type(age) not in (int, float) or not math.isfinite(age) or age < 0:
                raise ValueError("feedback age invalid")
            if response.get("target_counts") is not None:
                counts6(response["target_counts"], "firmware target_counts")
        except (KeyError, TypeError, ValueError) as exc:
            self._faulted = True
            raise HardwareError(f"invalid firmware snapshot: {exc}") from exc
        self.last_snapshot = response
        return response
    def read_feedback(self):
        snapshot = self.read_snapshot()
        state = counts6(snapshot["state_counts"]).astype(np.float32)
        max_age = self.config.get("feedback_max_age_ms", 200)
        if snapshot["feedback_age_ms"] > max_age:
            raise HardwareError("firmware feedback is stale")
        return state, tuple(int(x) for x in state)
    def read_state(self):
        return self.read_feedback()[0]
    def take_control(self, mode="gated", *, limits=None, lease_ms=None):
        if mode not in ("gated", "auto"):
            raise ValueError("mode must be gated or auto")
        if limits is None:
            raise SafetyError("take_control requires validated count safety limits")
        limits = limits if isinstance(limits, SafetyLimits) else SafetyLimits.from_config(limits)
        if not limits.validated_on_hardware:
            raise SafetyError("raw-count safety limits must be validated on hardware")
        low, high = counts6(limits.lower), counts6(limits.upper)
        step = counts6(limits.max_step)
        if np.any(step < 1) or np.any(low >= high):
            raise ValueError("invalid count limits")
        lease = _bounded_int(lease_ms if lease_ms is not None else self.config.get("lease_ms", 600), "lease_ms", 100, 2000)
        channel = _bounded_int(self.config.get("channel", 2), "channel", 1, 13)
        mac = self.config.get("leader_mac")
        if mode == "gated":
            if not isinstance(mac, str) or len(mac.split(":")) != 6:
                raise ValueError("gated mode requires the physical leader MAC")
            try:
                if any(len(part) != 2 for part in mac.split(":")):
                    raise ValueError
                bytes.fromhex(mac.replace(":", ""))
            except ValueError as exc:
                raise ValueError("leader_mac must be six hexadecimal octets") from exc
        response = self._request("TAKE_CONTROL", mode=mode, lease_ms=lease, channel=channel,
            leader_mac=mac if mode == "gated" else None,
            lower_counts=low.tolist(), upper_counts=high.tolist(), max_step_counts=step.tolist(),
            feedback_max_age_ms=_bounded_int(self.config.get("feedback_max_age_ms", 200), "feedback_max_age_ms", 1, 1000),
            target_max_age_ms=_bounded_int(self.config.get("target_max_age_ms", 250), "target_max_age_ms", 1, 1000),
            speed_counts_per_s=_bounded_int(self.config.get("speed_counts_per_s", 100), "speed_counts_per_s", 1, 1000))
        self.mode = mode
        self._selected_target = None
        self.selected_snapshot = None
        self.last_ack = response
        return response
    def select_target(self):
        snapshot = self.read_snapshot()
        target, token = snapshot.get("target_counts"), snapshot.get("target_token")
        age = snapshot.get("target_age_ms")
        if snapshot.get("mode") != "gated" or target is None or type(token) is not int or token < 1 or type(age) not in (int,float) or not math.isfinite(age):
            raise HardwareError("no valid mapped ESP-NOW target in gated mode")
        if age < 0 or age > self.config.get("target_max_age_ms", 250):
            raise HardwareError("ESP-NOW expert target is stale")
        action = counts6(target)
        self._selected_target = (token, action.copy())
        self.selected_snapshot = snapshot.copy()
        return action.astype(np.float32), snapshot
    def move(self, action, duration_ms):
        action = counts6(action)
        _bounded_int(duration_ms, "duration_ms", 20, 2000)
        payload = {"action_counts": action.tolist(), "duration_ms": duration_ms}
        if self.mode == "gated":
            selected = self._selected_target
            if selected is None or not np.array_equal(action, selected[1]):
                raise SafetyError("gated write needs exact target selected by EspNowLeaderSource")
            payload["target_token"] = selected[0]
        elif self.mode != "auto":
            raise SafetyError("take_control is required before any raw-count command")
        try:
            response = self._request("COMMAND", **payload)
            ack = counts6(response.get("sent_counts"), "ack sent_counts")
            if not np.array_equal(ack, action):
                self._faulted = True
                raise HardwareError("firmware ACK does not match exact sent raw-count target")
            self.last_ack = response
        finally:
            self._selected_target = None
    def release(self):
        if self.connected and not self._faulted and self.mode != "observe":
            response = self._request("RELEASE")
            self.mode = "observe"
            self.last_ack = response
        self._selected_target = None
    def close(self):
        # No RELEASE command during ambiguous faults: watchdog expires, no retry.
        # On normal close RELEASE changes authorization only, never servo target.
        try:
            if self.connected and not self._faulted:
                self.release()
        finally:
            self.connected = False
            self.transport.close()
            self._lock.release()


class EspNowLeaderSource:
    """Mapped follower count targets received from the actual wireless leader."""
    def __init__(self, arm: EspNowArmAdapter):
        self.arm = arm
    def read(self, observation=None):
        action, snapshot = self.arm.select_target()
        return Command(action, snapshot["local_response_monotonic_s"],
                       "espnow_mapped_follower_raw_counts", snapshot["local_request_monotonic_s"])
    def close(self):
        # Shared follower transport is owned by the CLI, not by this source.
        pass


class CountsSafeExecutor:
    """Raw-count safety only. No geometric/collision/IK assurance is implied."""
    def __init__(self, arm, limits, *, enable_motion=False):
        self.arm = arm
        self.limits = limits if isinstance(limits, SafetyLimits) else SafetyLimits.from_config(limits)
        counts6(self.limits.lower, "safety.lower")
        counts6(self.limits.upper, "safety.upper")
        step = counts6(self.limits.max_step, "safety.max_step")
        if np.any(step <= 0):
            raise ValueError("raw count max_step must be positive integer")
        if type(enable_motion) is not bool:
            raise ValueError("enable_motion must be boolean")
        self.enable_motion = enable_motion
        self.faulted = False
        self.last_action = None
    def prepare(self, action):
        try:
            original = vector6(action, "policy action")
            if np.any(original < self.limits.lower) or np.any(original > self.limits.upper):
                raise SafetyError("count target outside calibrated servo limits")
            target = counts6(np.rint(original), "quantized action")
        except ValueError as exc:
            raise SafetyError(str(exc)) from exc
        if np.any(target < self.limits.lower) or np.any(target > self.limits.upper):
            raise SafetyError("count target outside calibrated servo limits")
        return target.astype(np.float32)
    def execute(self, action, duration_ms=200, *, deadline_monotonic_s=None):
        if self.faulted:
            raise SafetyError("count executor faulted; operator review required")
        if not self.enable_motion:
            raise MotionDisabledError("raw-count motion explicitly disabled")
        if not self.arm.is_mock and not self.limits.validated_on_hardware:
            raise SafetyError("raw-count limits not hardware validated")
        _bounded_int(duration_ms, "duration_ms", 20, 2000)
        if deadline_monotonic_s is not None and (isinstance(deadline_monotonic_s, bool)
                or not isinstance(deadline_monotonic_s, (int, float))
                or not math.isfinite(deadline_monotonic_s) or deadline_monotonic_s <= 0):
            raise ValueError("deadline_monotonic_s must be finite and positive")
        target = self.prepare(action)
        try:
            start = time.monotonic()
            if deadline_monotonic_s is not None and start > deadline_monotonic_s:
                raise SafetyError("count command deadline expired before feedback")
            state = counts6(self.arm.read_state(), "feedback").astype(np.float32)
            checked = time.monotonic()
            if checked - start > self.limits.max_feedback_age_s:
                raise SafetyError("count feedback request exceeded freshness bound")
            if deadline_monotonic_s is not None and checked > deadline_monotonic_s:
                raise SafetyError("count command deadline expired before write")
            if np.any(np.abs(target-state) > self.limits.max_step):
                raise SafetyError("count step from feedback exceeds max_step")
            if self.last_action is not None:
                if np.any(np.abs(target-self.last_action) > self.limits.max_step):
                    raise SafetyError("count step from last target exceeds max_step")
                if np.any(np.abs(state-self.last_action) > self.limits.max_tracking_error):
                    raise SafetyError("count tracking error exceeds limit")
            self.arm.move(target, duration_ms)
            self.last_action = target.copy()
            return target.copy()
        except BaseException:
            self.faulted = True
            raise
    def close(self):
        self.arm.close()
