"""Factory raw-count control, guarded locally; tutorial (2) pp.17-19.

Registers 0x29..0x2f follow HX_30HM.cpp/write_pos_ex. Six individual
ID-passthrough frames form one batch; this is NOT synchronized motion.
"""
from __future__ import annotations

from collections import deque
import json
import io
import math
from pathlib import Path
import struct
import threading
import time
import zipfile
from uuid import uuid4

import numpy as np

from .hardware import AdvisoryLock, HardwareError, SafetyError, vector6

PROTOCOL = "nexarm-factory-act-deploy-v1"


def encode_observation(image, metadata):
    """Lossless raw RGB, avoiding PNG codec latency in the control loop."""
    images=image if isinstance(image,dict) else {"front":image}
    if not images or any(name not in ("front","wrist") for name in images):
        raise HardwareError("deployment observations support front/wrist RGB views")
    if any(rgb.dtype!=np.uint8 or rgb.shape!=(480,640,3) for rgb in images.values()):
        raise HardwareError("raw deployment RGB must be uint8 [480,640,3]")
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
        for name,rgb in images.items():archive.writestr(name+".u8",rgb.tobytes())
        archive.writestr("metadata.json", json.dumps(metadata, allow_nan=False))
    return stream.getvalue()


def decode_observation(payload, expected_camera_keys=None):
    if len(payload) > 2_000_000:
        raise HardwareError("deployment RGB packet too large")
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            entries=archive.infolist()
            names={"front.u8","metadata.json"} if expected_camera_keys is None else {
                key.rsplit(".",1)[-1]+".u8" for key in expected_camera_keys}|{"metadata.json"}
            if (len(entries)!=len(names) or {e.filename for e in entries}!=names
                    or any(e.compress_type!=zipfile.ZIP_STORED or e.flag_bits&1 for e in entries)
                    or archive.getinfo("metadata.json").file_size>65536):
                raise ValueError("invalid raw RGB archive")
            images={name[:-3]:np.frombuffer(archive.read(name),dtype=np.uint8).reshape(480,640,3).copy()
                    for name in names if name.endswith(".u8")}
            if any(archive.getinfo(name).file_size!=480*640*3 for name in names if name.endswith(".u8")):
                raise ValueError("invalid image size")
            meta=json.loads(archive.read("metadata.json"))
            if not isinstance(meta,dict): raise ValueError("invalid metadata")
            return (next(iter(images.values())) if expected_camera_keys is None else images),meta
    except (ValueError,KeyError,zipfile.BadZipFile) as exc:
        raise HardwareError("invalid raw deployment observation") from exc


def frame(device_id, command, args=b""):
    length = len(args) + 2
    return b"\xff\xff" + bytes((device_id, length, command)) + args + bytes((~(device_id + length + command + sum(args)) & 255,))


def position_frames(counts, speed, acceleration):
    values = vector6(counts, "follower target counts")
    if np.any(values != np.rint(values)) or np.any(values < 0) or np.any(values > 4096):
        raise ValueError("wire target must contain six integer counts in [0,4096]")
    if type(speed) is not int or not 1 <= speed <= 3400:
        raise ValueError("speed must be nonzero and in [1,3400]")
    if type(acceleration) is not int or not 1 <= acceleration <= 254:
        raise ValueError("acceleration must be in [1,254]")
    return b"".join(frame(i + 1, 3, struct.pack("<BBHHH", 41, acceleration, int(pos), 0, speed))
                    for i, pos in enumerate(values))


def validated_limits(config):
    safety = config["safety"]
    arrays = {name: vector6(safety.get(name), name) for name in
              ("lower", "upper", "max_step", "max_tracking_error", "max_velocity_counts_s")}
    if (np.any(arrays["lower"] < 0) or np.any(arrays["upper"] > 4096)
            or np.any(arrays["lower"] >= arrays["upper"])):
        raise ValueError("invalid servo count bounds")
    for name in ("max_step", "max_tracking_error", "max_velocity_counts_s"):
        if np.any(arrays[name] <= 0):
            raise ValueError(name + " must be positive")
    for name in ("lease_s", "max_observation_age_s", "max_feedback_s", "max_pair_skew_s", "max_cycle_s"):
        v = safety.get(name)
        if type(v) not in (int, float) or not math.isfinite(v) or not 0 < v <= 1:
            raise ValueError(name + " must be in (0,1] seconds")
    position_frames([2048] * 6, config["robot"]["speed_field"], config["robot"]["acceleration_field"])
    if type(config.get("fps")) is not int or config["fps"] not in (5, 30):
        raise ValueError("Deployment requires an explicit supported recorded rate: 5 or 30 Hz")
    if config.get('camera', {}).get('fps') != config['fps']:
        raise ValueError('Deployment camera fps must match the configured action rate')
    if config.get("control_mode") != "servo_counts":
        raise ValueError("Only absolute follower servo_counts are supported")
    return arrays


class FactorySerial:
    """Own an explicit serial device. Never auto-detect, reconnect or retry motion."""
    def __init__(self, config):
        self.config = config
        self.arm = None
        self.lock = AdvisoryLock("serial:" + str(Path(config["port"]).expanduser().resolve()))

    def connect(self):
        from ._factory_sdk import NexArm
        port = self.config["port"]
        if not isinstance(port, str) or not port.startswith("/dev/"):
            raise ValueError("explicit /dev serial path required")
        self.lock.acquire()
        try:
            self.arm = NexArm(port=port, timeout=self.config.get("timeout_s", .08), baudrate=1_000_000)
            self.arm.connect()
            import fcntl, termios
            fcntl.ioctl(self.arm._fd, termios.TIOCEXCL)
        except BaseException:
            self.close()
            raise
        return self

    def feedback(self):
        from ._factory_sdk import CMD_GET_CUR_COORDS, ControllerFeedback, _decode_pose, _decode_servo_positions
        response = self.arm._request(CMD_GET_CUR_COORDS, retries=0)
        if len(response.args) < 24:
            raise HardwareError("feedback lacks six measured servo counts")
        return ControllerFeedback(_decode_pose(response.args), _decode_servo_positions(response.args),
                                  response.device_id, response.args.hex()).as_dict()

    @property
    def connected(self):
        """Detect stale descriptors after USB removal without querying servos."""
        import os
        import stat
        try:
            opened = os.fstat(self.arm._fd)
            current = os.stat(self.config['port'])
            return (stat.S_ISCHR(opened.st_mode) and opened.st_nlink > 0
                    and opened.st_rdev == current.st_rdev)
        except (OSError, AttributeError, TypeError, ValueError):
            return False

    def write(self, payload, *, deadline):
        import os, select
        view = memoryview(payload)
        while view:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise HardwareError("serial deadline; write may be partial, no retry")
            if not select.select([], [self.arm._fd], [], remaining)[1]:
                raise HardwareError("serial write timeout; outcome unknown")
            try:
                n = os.write(self.arm._fd, view)
            except BlockingIOError:
                continue
            if n <= 0:
                raise HardwareError("serial write failed")
            view = view[n:]

    def close(self):
        if self.arm is not None:
            self.arm.close()
            self.arm = None
        self.lock.release()


class FactoryController:
    def __init__(self, config, transport, *, allow_motion=False, leader_off=False,
                 clock=time.monotonic, audit_path=None, skip_commissioning=False):
        if skip_commissioning and not (allow_motion and leader_off):
            raise ValueError("--skip-commissioning requires --enable-motion --leader-off")
        self.config, self.transport = config, transport
        self.limits = validated_limits(config)
        self.clock = clock
        self.allow_motion, self.leader_off = allow_motion, leader_off
        self.skip_commissioning = bool(skip_commissioning)
        self.lock = threading.RLock()
        self.epoch = uuid4().hex
        self.lease = None
        self.lease_scope = None
        self.expires = 0.
        self.last_action, self.last_send = None, None
        self.last_sequence = -1
        self.seen = deque(maxlen=512)
        self.snapshots = deque(maxlen=64)
        self.fault = None
        self.reset_required = False
        self.last_tracking_stop = None
        self.reset_active = False
        self.motion_batches_sent = 0
        self.audit = None
        if audit_path is not None:
            path = Path(audit_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.audit = path.open("x", buffering=1)
        if self.skip_commissioning:
            self.log({"event":"commissioning_skipped","hardware_validation_passed":False,
                      "runtime_guards_enabled":True},durable=True)

    def log(self, value, *, durable=False):
        if self.audit is not None:
            self.audit.write(json.dumps({"local_monotonic_s": self.clock(), **value}, allow_nan=False) + "\n")
            if durable:
                import os
                self.audit.flush()
                os.fsync(self.audit.fileno())

    def read(self):
        from .remote_wire import feedback_counts
        with self.lock:
            before = self.clock()
            raw = self.transport.feedback()
            after = self.clock()
            state = np.array(feedback_counts(raw), dtype=np.float64)
            if not 0 <= after - before <= self.config["safety"]["max_feedback_s"]:
                raise HardwareError("feedback query exceeded local latency bound")
            return state, raw, before, after

    def remember(self, sequence, capture, receive, state):
        with self.lock:
            token = uuid4().hex
            self.snapshots.append((token, sequence, capture, receive, np.asarray(state).copy()))
            return token

    def disarm(self, reason="operator"):
        with self.lock:
            self.lease, self.last_action, self.last_send = None, None, None
            self.lease_scope = None
            self.log({"event": "disarm", "reason": reason})
            return {"ok": True, "armed": False, "motion_complete": False}

    def arm(self, *, scope="policy"):
        with self.lock:
            if scope not in ("policy","initial_pose","policy_step","policy_chunk"):
                raise SafetyError("invalid authorization scope")
            if self.reset_active:
                raise SafetyError("local initial-pose return is active")
            if self.fault:
                raise SafetyError("local controller faulted; restart after operator review")
            if self.reset_required and scope != "initial_pose":
                raise SafetyError("tracking stop: explicit initial-pose reset required before policy motion")
            if self.lease is not None and self.clock() < self.expires:
                raise SafetyError("already armed; disarm first")
            if not self.allow_motion or not self.leader_off:
                raise SafetyError("local --enable-motion --leader-off required")
            qualified = (self.config["safety"].get("validated_on_hardware") is True
                         and bool(self.config.get("calibration_id")))
            if scope == "initial_pose" and not qualified:
                from .factory_commission import reset_io_qualified
                qualified = reset_io_qualified(self.config)
            qualified = qualified or self.skip_commissioning
            if not qualified:
                raise SafetyError("local safety limits require hardware validation and calibration_id")
            state, _, _, _ = self.read()
            self._bounds(state)
            self.lease, self.expires = uuid4().hex, self.clock() + self.config["safety"]["lease_s"]
            self.lease_scope = scope
            self.last_action = state.copy()
            self.last_send = self.clock()
            self.last_sequence = -1
            self.snapshots.clear()
            self.log({"event": "armed", "state": state.tolist()})
            return {"ok": True, "lease": self.lease, "service_epoch": self.epoch, "state": state.tolist()}

    def _bounds(self, value):
        if np.any(value < self.limits["lower"]) or np.any(value > self.limits["upper"]):
            raise SafetyError("target or measured state outside calibrated count limits")

    def command(self, body):
        with self.lock:
            try:
                if self.reset_active:
                    raise SafetyError("local initial-pose return is active; policy commands rejected")
                if self.lease_scope != "policy":
                    raise SafetyError("local initial-pose-only authorization cannot execute policy commands")
                if self.fault or self.lease is None or body.get("lease") != self.lease or self.clock() >= self.expires:
                    raise SafetyError("inactive or expired local lease")
                if body.get("service_epoch") != self.epoch:
                    raise SafetyError("service restarted")
                rid = body.get("request_id")
                if not isinstance(rid, str) or len(rid) != 32 or rid in self.seen:
                    raise SafetyError("invalid or replayed request")
                self.seen.append(rid)
                snapshot = next((s for s in self.snapshots if s[0] == body.get("observation_token")), None)
                if snapshot is None or snapshot[1] <= self.last_sequence:
                    raise SafetyError("observation missing, reused or out of order")
                deadline = min(snapshot[2], snapshot[3]) + self.config["safety"]["max_observation_age_s"]
                if self.clock() > deadline:
                    raise SafetyError("local camera/feedback observation expired")
                if self.clock() - self.last_send > self.config["safety"]["max_cycle_s"]:
                    raise SafetyError("local command interval exceeds control-cycle budget")
                original = vector6(body.get("action"), "ACT proposal")
                self._bounds(original)
                target = np.rint(original)
                self._bounds(target)
                current, _, _, _ = self.read()
                self._bounds(current)
                cycle_deadline = self.last_send + self.config["safety"]["max_cycle_s"]
                if self.clock() > min(deadline, self.expires, cycle_deadline):
                    raise SafetyError("deadline expired during feedback query")
                if np.any(np.abs(target - current) > self.limits["max_step"]):
                    raise SafetyError("target step from measured feedback exceeds max_step")
                if np.any(np.abs(current - self.last_action) > self.limits["max_tracking_error"]):
                    raise SafetyError("tracking error exceeds limit")
                dt = min(max(0., self.clock() - self.last_send), 1 / self.config["fps"])
                allowed = np.minimum(self.limits["max_step"], self.limits["max_velocity_counts_s"] * dt)
                if np.any(np.abs(target - self.last_action) > allowed):
                    raise SafetyError("target rate exceeds configured velocity/step limit")
                payload = position_frames(target, self.config["robot"]["speed_field"], self.config["robot"]["acceleration_field"])
                self.log({"event": "send_attempt", "request_id": rid, "sequence": snapshot[1],
                          "requested": original.tolist(), "target": target.tolist(), "state": current.tolist()}, durable=True)
                if self.clock() > min(deadline, self.expires, cycle_deadline):
                    raise SafetyError("deadline expired while writing audit log")
                self.transport.write(payload, deadline=min(deadline, self.expires, cycle_deadline))
                self.last_action, self.last_send, self.last_sequence = target.copy(), self.clock(), snapshot[1]
                self.expires = self.clock() + self.config["safety"]["lease_s"]
                self.motion_batches_sent += 1
                result = {"ok": True, "sent_counts": target.astype(int).tolist(),
                          "request_id": rid, "service_epoch": self.epoch,
                          "wire_written": True, "controller_acknowledged": False,
                          "motion_complete": False, "synchronized_servo_write": False}
                self.log({"event": "wire_written", **result})
                return result
            except BaseException as exc:
                self.fault = type(exc).__name__ + ": " + str(exc)
                self.disarm("command rejected or write failed")
                raise

    def close(self):
        self.disarm("service closed")
        self.transport.close()
        if self.audit is not None:
            self.audit.close()
