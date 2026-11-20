"""Explicit-I/O NexArm adapters, command sources, and guarded execution.

All 6-vectors are [x_mm,y_mm,z_mm,pitch_deg,roll_deg,claw_deg], NOT joint
angles. Construction never connects, starts cameras, or moves hardware.
"""
from __future__ import annotations
from dataclasses import dataclass
import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping
import numpy as np

POSE_NAMES = ("x_mm", "y_mm", "z_mm", "pitch_deg", "roll_deg", "claw_deg")
POSE_FIELDS = ("x", "y", "z", "pitch", "roll", "claw")

class HardwareError(RuntimeError):
    """Transport/acquisition/configuration failure."""
class SafetyError(HardwareError):
    """Target rejected before motion."""
class MotionDisabledError(SafetyError):
    pass

def vector6(value: Any, name="pose", *, names=POSE_NAMES) -> np.ndarray:
    try:
        raw = np.asarray(value)
        if raw.dtype.kind not in "iuf" or raw.shape != (6,):
            raise ValueError
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} needs six finite numbers in {names} order") from exc
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result.copy()

def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)

def _integer(value, name, low=1, high=65535):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value

def pose_array(pose):
    return vector6([getattr(pose, key) for key in POSE_FIELDS], "controller pose")

def quantize_action(action):
    """SDK wire format: mm/int degrees, except pitch uses 0.1 degree."""
    scale = np.array([1., 1., 1., 10., 1., 1.])
    return np.rint(vector6(action, "action") * scale) / scale

@dataclass(frozen=True)
class CameraFrame:
    image: np.ndarray
    capture_monotonic_s: float
    device_timestamp_ms: float | None = None
    device_timestamp_domain: str | None = None
    frame_number: int | None = None

@dataclass(frozen=True)
class Observation:
    state: np.ndarray
    image: np.ndarray
    capture_monotonic_s: float
    state_monotonic_s: float
    camera_timestamp_ms: float | None = None
    camera_timestamp_domain: str | None = None
    raw_servo_counts: tuple[int, ...] | None = None
    state_request_monotonic_s: float | None = None
    camera_frame_number: int | None = None

@dataclass(frozen=True)
class Command:
    action: np.ndarray
    source_monotonic_s: float
    source: str = "expert"
    request_monotonic_s: float | None = None

class AdvisoryLock:
    """Local cooperative Linux ownership; unrelated legacy clients bypass it."""
    def __init__(self, identity: str, directory=None):
        self.identity = identity
        self.path = Path(directory or f"/tmp/nexarm-act-{os.getuid()}") / (hashlib.sha256(identity.encode()).hexdigest() + ".lock")
        self._fd = None
    def acquire(self):
        if self._fd is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.ftruncate(fd, 0)
            os.write(fd, json.dumps({"pid": os.getpid(), "identity": self.identity}).encode())
        except OSError as exc:
            os.close(fd)
            raise HardwareError(f"resource owned or lock unavailable: {self.identity}") from exc
        self._fd = fd
    def release(self):
        if self._fd is not None:
            fd, self._fd = self._fd, None
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
    def __enter__(self):
        self.acquire()
        return self
    def __exit__(self, *_):
        self.release()

def device_identity(config):
    cfg = config.get("robot", config)
    backend = cfg.get("backend", "mock")
    if backend == "serial":
        port = cfg.get("port")
        if not isinstance(port, str) or not port.strip():
            raise ValueError("serial backend requires an explicit stable port")
        return "serial:" + str(Path(port).expanduser().resolve())
    if backend == "remote":
        url = cfg.get("base_url")
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            raise ValueError("remote backend requires base_url")
        return "remote:" + url.rstrip("/")
    if backend == "mock":
        return "mock:" + str(cfg.get("name", "arm"))
    raise ValueError(f"unknown robot backend: {backend}")

class NexArmAdapter:
    """Existing SDK/bridge. Controller-reported Cartesian pose is state.

    Raw servo counts remain diagnostics and are never called joint angles.
    The local lock does not ensure exclusive ownership of a remote bridge.
    """
    is_mock = False
    def __init__(self, config, *, sdk_dir=None, client=None):
        self.config = dict(config.get("robot", config))
        self.identity = device_identity(self.config)
        default_sdk = Path(__file__).resolve().parents[2] / "sdk"
        self.sdk_dir = Path(sdk_dir or self.config.get("sdk_dir") or default_sdk).expanduser().resolve()
        self.client = client
        self.connected = False
        self._lock = AdvisoryLock(self.identity, self.config.get("lock_directory"))
    def _load_client(self):
        if not (self.sdk_dir / "nexarm_sdk.py").is_file():
            raise HardwareError(f"NexArm SDK not found at {self.sdk_dir}")
        sys.path.insert(0, str(self.sdk_dir))
        sdk = importlib.import_module("nexarm_sdk")
        if Path(sdk.__file__).resolve() != self.sdk_dir / "nexarm_sdk.py":
            raise HardwareError("another nexarm_sdk already loaded; use a fresh process")
        timeout = _positive(self.config.get("timeout_s", 1.0), "timeout_s")
        if self.config["backend"] == "serial":
            return sdk.NexArm(port=self.config["port"], timeout=timeout)
        remote = importlib.import_module("nexarm_remote")
        env = self.config.get("token_env", "NEXARM_TOKEN")
        token = os.environ.get(env, "")
        if not token:
            raise HardwareError(f"set bearer token in {env}")
        return remote.NexArmRemote(self.config["base_url"], token=token, timeout=timeout)
    def connect(self):
        if self.connected:
            return self
        self._lock.acquire()
        try:
            if self.client is None:
                self.client = self._load_client()
            self.client.connect()
            self.connected = True
        except BaseException:
            self._lock.release()
            raise
        return self
    def _require(self):
        if not self.connected:
            raise HardwareError("arm not connected; call connect() explicitly")
        return self.client
    def read_feedback(self):
        feedback = self._require().get_feedback()
        state = pose_array(feedback.pose)
        counts = feedback.servo_positions
        if counts is not None:
            if len(counts) != 6 or any(type(item) is not int for item in counts):
                raise HardwareError("invalid raw servo counts")
            counts = tuple(counts)
        return state, counts
    def read_state(self):
        return self.read_feedback()[0]
    def solve_ik(self, action, duration_ms):
        return self._require().solve_ik(*vector6(action).tolist(), duration_ms=duration_ms)
    def move(self, action, duration_ms):
        self._require().move_pose(*vector6(action).tolist(), duration_ms=duration_ms, wait=False)
    def close(self):
        try:
            if self.client is not None and self.connected:
                self.client.close()
        finally:
            self.connected = False
            self._lock.release()
    def __enter__(self):
        return self.connect()
    def __exit__(self, *_):
        self.close()

class MockArm:
    """Instant memory model, no physical dynamics or real IK."""
    is_mock = True
    def __init__(self, initial_state=None):
        self._state = vector6(initial_state if initial_state is not None else [200, 0, 200, 0, 0, 0])
        self.commands = []
        self.ik_checks = []
        self.connected = False
        self.identity = "mock:arm"
        self.fail_on_move = False
    def connect(self):
        self.connected = True
        return self
    def read_feedback(self):
        if not self.connected:
            raise HardwareError("mock arm not connected")
        return self._state.copy(), None
    def read_state(self):
        return self.read_feedback()[0]
    def solve_ik(self, action, duration_ms):
        self.ik_checks.append(vector6(action))
        return {"simulation_only": True, "method": "no_physical_ik"}
    def move(self, action, duration_ms):
        if not self.connected:
            raise HardwareError("mock arm not connected")
        if self.fail_on_move:
            raise HardwareError("injected transport failure")
        self._state = vector6(action)
        self.commands.append({"action": self._state.copy(), "duration_ms": duration_ms, "wait": False})
    def close(self):
        self.connected = False

@dataclass(frozen=True)
class SafetyLimits:
    lower: np.ndarray
    upper: np.ndarray
    max_step: np.ndarray
    max_tracking_error: np.ndarray
    max_feedback_age_s: float = 0.25
    validated_on_hardware: bool = False
    @classmethod
    def from_config(cls, config):
        cfg = config.get("safety", config)
        names = (tuple(f"servo_{i}_count" for i in range(1, 7))
                 if config.get("control_mode") == "servo_counts" else POSE_NAMES)
        lower = vector6(cfg["lower"], "safety.lower", names=names)
        upper = vector6(cfg["upper"], "safety.upper", names=names)
        step = vector6(cfg["max_step"], "safety.max_step", names=names)
        tracking = vector6(cfg.get("max_tracking_error", step), "safety.max_tracking_error", names=names)
        if np.any(lower >= upper) or np.any(step <= 0) or np.any(tracking <= 0):
            raise ValueError("lower < upper and positive step/tracking limits required")
        validated = cfg.get("validated_on_hardware", False)
        if type(validated) is not bool:
            raise ValueError("validated_on_hardware must be boolean")
        return cls(lower, upper, step, tracking, _positive(cfg.get("max_feedback_age_s", .25), "max_feedback_age_s"), validated)

class SafeExecutor:
    """Reject unsafe targets, latch faults, send once, never auto-reset/release.

    prepare() is read-free. execute() requires explicit motion enablement and
    fresh controller feedback, max step bounds and IK. close() closes only;
    SDK soft_stop is itself a move and is not called implicitly.
    """
    def __init__(self, arm, limits, *, enable_motion=False):
        self.arm = arm
        self.limits = limits if isinstance(limits, SafetyLimits) else SafetyLimits.from_config(limits)
        if type(enable_motion) is not bool:
            raise ValueError("enable_motion must be boolean")
        self.enable_motion = enable_motion
        self.faulted = False
        self.last_action = None
    def prepare(self, action):
        try:
            original = vector6(action, "action")
        except ValueError as exc:
            raise SafetyError(str(exc)) from exc
        if np.any(original < self.limits.lower) or np.any(original > self.limits.upper):
            raise SafetyError("target outside configured workspace/orientation/claw bounds")
        target = quantize_action(original)
        if np.any(target < self.limits.lower) or np.any(target > self.limits.upper):
            raise SafetyError("wire-quantized target outside configured bounds")
        return target.astype(np.float32)
    def execute(self, action, duration_ms=200, *, deadline_monotonic_s=None):
        if self.faulted:
            raise SafetyError("executor faulted; operator inspection and fresh process required")
        if not self.enable_motion:
            raise MotionDisabledError("motion disabled; explicit enable required after preflight")
        if not self.arm.is_mock and not self.limits.validated_on_hardware:
            raise SafetyError("limits not validated on this hardware")
        duration_ms = _integer(duration_ms, "duration_ms", 20, 65535)
        if deadline_monotonic_s is not None:
            _positive(deadline_monotonic_s, "deadline_monotonic_s")
        target = self.prepare(action)
        try:
            start = time.monotonic()
            if deadline_monotonic_s is not None and start > deadline_monotonic_s:
                raise SafetyError("observation/command deadline expired before feedback request")
            state = vector6(self.arm.read_state(), "feedback")
            if time.monotonic() - start > self.limits.max_feedback_age_s:
                raise SafetyError("feedback read exceeded max_feedback_age_s")
            if np.any(np.abs(target - state) > self.limits.max_step):
                raise SafetyError("step from measured feedback exceeds max_step")
            if self.last_action is not None:
                if np.any(np.abs(target - self.last_action) > self.limits.max_step):
                    raise SafetyError("step from last command exceeds max_step")
                if np.any(np.abs(state - self.last_action) > self.limits.max_tracking_error):
                    raise SafetyError("tracking error exceeds configured limit")
            self.arm.solve_ik(target, duration_ms)
            checked = time.monotonic()
            if checked - start > self.limits.max_feedback_age_s:
                raise SafetyError("feedback expired during inverse kinematics check")
            if deadline_monotonic_s is not None and checked > deadline_monotonic_s:
                raise SafetyError("observation/command deadline expired during inverse kinematics check")
            self.arm.move(target, duration_ms)
            self.last_action = target.copy()
            return target.copy()
        except BaseException:
            self.faulted = True
            raise
    def close(self):
        self.arm.close()

class MockCamera:
    def __init__(self, width=320, height=240, fps=5):
        self.width = _integer(width, "width", 1, 4096)
        self.height = _integer(height, "height", 1, 4096)
        self.fps = _integer(fps, "fps", 1, 90)
        self.started = False
        self._index = 0
    def start(self):
        self.started = True
        return self
    def read(self):
        if not self.started:
            raise HardwareError("camera not started")
        rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        rgb[:, :, 0] = np.arange(self.width, dtype=np.uint16)[None, :] % 256
        rgb[:, :, 1] = self._index % 256
        rgb[self.height//3:2*self.height//3, self.width//3:2*self.width//3, 2] = 180
        self._index += 1
        return CameraFrame(rgb, time.monotonic(), frame_number=self._index, device_timestamp_domain="simulation_only")
    def close(self):
        self.started = False

class RealSenseCamera:
    """Persistent RGB stream; local receipt and exposure times stay distinct.

    roboshoes snapshots are short-lived RGB-D acquisitions; recording requires
    a persistent stream. Discard a baseline queued frame before accepting a
    new frame. This still does not prove hardware synchronization with pose.
    """
    def __init__(self, config, *, rs_module=None):
        cfg = dict(config.get("camera", config))
        self.width = _integer(cfg.get("width", 640), "camera.width", 1, 4096)
        self.height = _integer(cfg.get("height", 480), "camera.height", 1, 4096)
        self.fps = _integer(cfg.get("fps", 15), "camera.fps", 1, 90)
        self.timeout_ms = _integer(cfg.get("timeout_ms", 1500), "camera.timeout_ms", 1, 120000)
        self.warmup_frames = _integer(cfg.get("warmup_frames", 5), "camera.warmup_frames", 0, 100)
        self.serial = cfg.get("serial")
        if not isinstance(self.serial, str) or not self.serial.strip():
            raise ValueError("explicit RealSense serial required")
        self._rs = rs_module
        self._pipeline = None
        self._last_frame_number = -1
        self._lock = AdvisoryLock("realsense:" + self.serial, cfg.get("lock_directory"))
    def start(self):
        if self._pipeline is not None:
            return self
        self._lock.acquire()
        pipeline = None
        try:
            rs = self._rs or importlib.import_module("pyrealsense2")
            self._rs = rs
            pipeline = rs.pipeline()
            cfg = rs.config()
            cfg.enable_device(self.serial)
            cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.rgb8, self.fps)
            profile = pipeline.start(cfg)
            if profile.get_device().get_info(rs.camera_info.serial_number) != self.serial:
                raise HardwareError("RealSense stream selected a different serial")
            if profile.get_stream(rs.stream.color).fps() != self.fps:
                raise HardwareError("RealSense actual RGB profile fps differs from configuration")
            self._pipeline = pipeline
            for _ in range(self.warmup_frames):
                pipeline.wait_for_frames(self.timeout_ms)
            return self
        except BaseException:
            if pipeline is not None:
                try:
                    pipeline.stop()
                except Exception:
                    pass
            self._pipeline = None
            self._lock.release()
            raise
    def read(self):
        return self._read(discard_baseline=True)

    def read_next(self):
        """Continuous consumer: accept every new frame, without dropping one.

        Use read() once after an idle period to discard the queued baseline.
        The caller must keep consuming; a missed frame remains detectable by
        its frame number and device timestamp.
        """
        return self._read(discard_baseline=False)

    def _read(self, *, discard_baseline):
        if self._pipeline is None:
            raise HardwareError("camera not started")
        deadline = time.monotonic() + self.timeout_ms / 1000.
        baseline_number = self._last_frame_number
        if discard_baseline:
            baseline = self._pipeline.wait_for_frames(self.timeout_ms).get_color_frame()
            if baseline:
                baseline_number = int(baseline.get_frame_number())
        while time.monotonic() < deadline:
            frame = self._pipeline.wait_for_frames(max(1, int((deadline-time.monotonic())*1000))).get_color_frame()
            if not frame:
                continue
            number = int(frame.get_frame_number())
            if number <= max(self._last_frame_number, baseline_number):
                continue
            now = time.monotonic()
            rgb = np.asanyarray(frame.get_data()).copy()
            if rgb.dtype != np.uint8 or rgb.shape != (self.height, self.width, 3):
                raise HardwareError("RealSense frame must be configured uint8 HWC RGB")
            timestamp = float(frame.get_timestamp())
            if not math.isfinite(timestamp):
                raise HardwareError("nonfinite RealSense timestamp")
            self._last_frame_number = number
            return CameraFrame(rgb, now, timestamp, str(frame.get_frame_timestamp_domain()), number)
        raise HardwareError("no fresh RGB frame before timeout")
    def close(self):
        try:
            if self._pipeline is not None:
                self._pipeline.stop()
        finally:
            self._pipeline = None
            self._lock.release()

class ObservationReader:
    def __init__(self, arm, camera, *, max_pair_skew_s=.25):
        self.arm, self.camera = arm, camera
        self.max_pair_skew_s = _positive(max_pair_skew_s, "max_pair_skew_s")
    def read(self):
        frame = self.camera.read()
        request = time.monotonic()
        state, counts = self.arm.read_feedback()
        received = time.monotonic()
        if received - frame.capture_monotonic_s > self.max_pair_skew_s:
            raise HardwareError("image/state receipt skew exceeds max_pair_skew_s")
        image = np.asarray(frame.image)
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise HardwareError("image must be uint8 HWC RGB")
        return Observation(vector6(state).astype(np.float32), image.copy(), frame.capture_monotonic_s,
                           received, frame.device_timestamp_ms, frame.device_timestamp_domain,
                           counts, request, frame.frame_number)

class LeaderPoseSource:
    """Read-only physical leader pose -> follower target using calibrated map.

    Requires actual leader pose USB feedback and competing ESP-NOW follower
    writer disabled. No torque-off assumption or counts->degrees conversion.
    """
    def __init__(self, master_arm, scale, offset, *, max_age_s=.25, validated_on_hardware=False):
        self.master_arm = master_arm
        self.scale = vector6(scale, "leader.scale")
        self.offset = vector6(offset, "leader.offset")
        if np.any(self.scale == 0):
            raise ValueError("leader.scale cannot contain zero")
        if type(validated_on_hardware) is not bool:
            raise ValueError("leader validated_on_hardware must be boolean")
        if not master_arm.is_mock and not validated_on_hardware:
            raise SafetyError("leader mapping has not been validated on hardware")
        self.max_age_s = _positive(max_age_s, "leader.max_age_s")
    def read(self, observation=None):
        before = time.monotonic()
        state, _raw_counts = self.master_arm.read_feedback()
        after = time.monotonic()
        if after - before > self.max_age_s:
            raise HardwareError("leader feedback read exceeded max_age_s")
        action = vector6(state, "leader feedback") * self.scale + self.offset
        return Command(vector6(action).astype(np.float32), after, "leader_cartesian_feedback_mapped", before)
    def close(self):
        self.master_arm.close()

class JsonlCommandSource:
    """One explicit command/line; no claim that a file is physical teleop.

    Format: {"action":[six values],"source":"expert_cartesian_target"}.
    Files advance once per read, not by wall clock. Original metadata remains
    in last_record; returned source time is the local dispatch-read instant.
    """
    def __init__(self, path):
        self.path = Path(path)
        self._stream = None
        self.line_number = 0
        self.last_record = None
    def read(self, observation=None):
        if self._stream is None:
            self._stream = self.path.open(encoding="utf-8")
        line = self._stream.readline()
        if not line:
            raise EOFError("command source exhausted")
        self.line_number += 1
        try:
            def reject_constant(value):
                raise ValueError(value)
            record = json.loads(line, parse_constant=reject_constant)
            if not isinstance(record, dict):
                raise ValueError("line must be an object")
            action = vector6(record["action"], "JSONL action")
            source = record.get("source", "jsonl_cartesian_command")
            if not isinstance(source, str) or not source.strip():
                raise ValueError("source must be nonempty string")
        except (ValueError, TypeError, KeyError) as exc:
            raise HardwareError(f"invalid command {self.path}:{self.line_number}: {exc}") from exc
        self.last_record = record
        return Command(action.astype(np.float32), time.monotonic(), source)
    def close(self):
        if self._stream is not None:
            self._stream.close()
            self._stream = None

class KeyboardCommandSource:
    """Pure event adapter for a GUI's single cv2.waitKey reader.

    feed_key(int or str, obs) edits active target. set_active(True, obs)
    reclutches to actual state; False pauses. read() inactive returns None.
    This is a latched GUI enable, NOT a physical hold-to-run deadman.
    Keys a/d=x, s/w=y, f/r=z, j/l=pitch, k/i=roll, u/o=claw.
    Episode controls r/s/f/d conflict with jog keys and MUST be routed by the
    caller's mode; active recording should reserve chosen unambiguous keys.
    """
    _keys = {"a": (0,-1), "d": (0,1), "s": (1,-1), "w": (1,1), "f": (2,-1), "r": (2,1),
             "j": (3,-1), "l": (3,1), "k": (4,-1), "i": (4,1), "u": (5,-1), "o": (5,1)}
    def __init__(self, initial_action=None, step=None):
        self.target = None if initial_action is None else vector6(initial_action)
        self.step = vector6([1,1,1,1,1,1] if step is None else step, "keyboard.step")
        if np.any(self.step <= 0):
            raise ValueError("keyboard.step must be positive")
        self.active = False
    def start(self):
        return self
    def set_active(self, active, observation=None):
        if type(active) is not bool:
            raise ValueError("active must be boolean")
        if active and not self.active:
            if observation is None:
                raise HardwareError("reclutch needs measured follower observation")
            self.target = vector6(observation.state)
        self.active = active
    def feed_key(self, key, observation=None):
        if isinstance(key, int):
            if key < 0:
                return
            key = chr(key & 255)
        if self.active and key in self._keys:
            if self.target is None:
                raise HardwareError("keyboard source not initialized")
            index, direction = self._keys[key]
            self.target[index] += direction * self.step[index]
    def read(self, observation=None):
        if not self.active:
            return None
        if self.target is None:
            raise HardwareError("keyboard requires reclutch to measured pose")
        return Command(self.target.astype(np.float32).copy(), time.monotonic(), "keyboard_cartesian_expert")
    def close(self):
        self.active = False

def make_arm(config):
    cfg = config.get("robot", config)
    if cfg.get("backend", "mock") == "mock":
        arm = MockArm(cfg.get("initial_state"))
        arm.identity = device_identity(cfg)
        return arm
    return NexArmAdapter(cfg)

def make_camera(config):
    cfg = config.get("camera", config)
    backend = cfg.get("backend", "mock")
    if backend == "mock":
        return MockCamera(cfg.get("width", 320), cfg.get("height", 240), cfg.get("fps", 5))
    if backend == "realsense":
        return RealSenseCamera(cfg)
    raise ValueError(f"unknown camera backend: {backend}")
