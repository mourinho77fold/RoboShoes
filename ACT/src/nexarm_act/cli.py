"""NexArm ACT commands. Real motion is always an explicit run-time choice."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import time

import numpy as np

from .collection import CollectionSession
from .hardware import (Command, KeyboardCommandSource, LeaderPoseSource, JsonlCommandSource,
                       ObservationReader, SafeExecutor, SafetyLimits, device_identity, make_arm, make_camera)


def _json(path):
    return json.loads(Path(path).expanduser().read_text(encoding="utf-8"))


def _print(value):
    print(json.dumps(value, indent=2, ensure_ascii=False, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x)))


def _fps(config):
    value = config.get("fps", 5)
    if type(value) is not int or not 1 <= value <= 50:
        raise ValueError("fps must be an integer in [1,50]")
    if config.get("camera", {}).get("fps", value) < value:
        raise ValueError("camera fps must be >= dataset/policy fps")
    if config.get("robot", {}).get("backend") == "espnow_serial":
        lease = config["robot"].get("lease_ms", 600)
        if type(lease) is not int or not 100 <= lease <= 2000:
            raise ValueError("robot.lease_ms must be an integer in [100,2000]")
        jitter = config.get("collection", {}).get("max_period_error_s", .1)
        if not isinstance(jitter, (int, float)) or not np.isfinite(jitter) or jitter <= 0:
            raise ValueError("max_period_error_s must be finite and positive")
        if lease / 1000 <= 1 / value + jitter + .05:
            raise ValueError("firmware lease is too short for fps + cycle jitter; increase robot.lease_ms or use validated higher fps")
    return value


def _mode(config):
    value = config.get("control_mode", "cartesian_pose")
    if value not in ("cartesian_pose", "servo_counts"):
        raise ValueError("control_mode must be cartesian_pose or servo_counts")
    return value


def _arm(config):
    _validate_backend_mode(config)
    if config.get("robot", {}).get("backend") == "espnow_serial":
        if _mode(config) != "servo_counts":
            raise ValueError("ESP-NOW firmware requires servo_counts control_mode")
        from .espnow import EspNowArmAdapter
        return EspNowArmAdapter(config)
    return make_arm(config)


def _validate_backend_mode(config):
    mode = _mode(config)
    backend = config.get("robot", {}).get("backend")
    allowed = {"servo_counts": {"espnow_serial", "mock"},
               "cartesian_pose": {"serial", "remote", "mock"}}
    if backend not in allowed[mode]:
        raise ValueError(f"{mode} cannot use robot backend {backend!r}; expected {sorted(allowed[mode])}")


def _identity(config):
    _validate_backend_mode(config)
    if config.get("robot", {}).get("backend") == "espnow_serial":
        port = config["robot"].get("port")
        if not isinstance(port, str) or not port.strip():
            raise ValueError("ESP-NOW serial requires explicit port")
        return "serial:" + str(Path(port).expanduser().resolve())
    return device_identity(config)


def _executor(arm, config, enable_motion):
    if _mode(config) == "servo_counts":
        from .espnow import CountsSafeExecutor
        return CountsSafeExecutor(arm, config, enable_motion=enable_motion)
    return SafeExecutor(arm, config, enable_motion=enable_motion)


def _devices(config, stack):
    arm = _arm(config)
    stack.callback(arm.close)
    camera = make_camera(config)
    stack.callback(camera.close)
    arm.connect()
    camera.start()
    reader = ObservationReader(arm, camera, max_pair_skew_s=config.get("collection", {}).get("max_pair_skew_s", .25))
    return arm, camera, reader


def _check_real(config, *, enable_motion):
    _validate_backend_mode(config)
    if config.get("robot", {}).get("backend") != "mock":
        if not enable_motion:
            raise ValueError("Real collection requires --enable-motion; use doctor --connect for read-only checks")
        if not SafetyLimits.from_config(config).validated_on_hardware:
            raise ValueError("Fill and physically validate the safety configuration before enabling real motion")


def _check_runtime_contract(metadata, config):
    recorded = metadata.get("provenance", {})
    if _mode(config) == "servo_counts":
        speed = recorded.get("control", {}).get("fixed_speed_field")
        if speed is not None and speed != config.get("robot", {}).get("speed_counts_per_s", 100):
            raise ValueError("Deployment fixed speed must match recorded count-control semantics")
    for field in ("serial", "mount"):
        saved = recorded.get("camera", {}).get(field)
        actual = config.get("camera", {}).get(field)
        if saved is not None and saved != actual:
            raise ValueError(f"Deployment camera.{field} must match recorded hardware configuration")
    calibration = recorded.get("calibration_id")
    if calibration is not None and calibration != config.get("calibration_id"):
        raise ValueError("Deployment calibration_id must match the recorded configuration")


def _provenance(config, source, args):
    # Deliberately select fields. Never serialize tokens or arbitrary env values.
    return {
        "simulation_only": config.get("robot", {}).get("backend") == "mock",
        "control_mode": _mode(config),
        "source": source, "operator": getattr(args, "operator", None),
        "shoe_id": getattr(args, "shoe_id", None),
        "scene_id": getattr(args, "scene_id", None),
        "session_id": getattr(args, "session_id", None),
        "camera": {k: config.get("camera", {}).get(k) for k in ("backend", "serial", "width", "height", "fps", "mount")},
        "calibration_id": config.get("calibration_id"),
        "control": {"duration_ms_annotation": round(1000 / _fps(config)),
                    "fixed_speed_field": config.get("robot", {}).get("speed_counts_per_s") if _mode(config) == "servo_counts" else None},
        "safety": config.get("safety", {}),
    }


def doctor(args):
    config = _json(args.config)
    report = {"fps": _fps(config), "robot_identity": _identity(config), "control_mode": _mode(config),
              "motion_sent": False, "connected": False,
              "safety_validated": config.get("safety", {}).get("validated_on_hardware", False)}
    # Missing physical values are reported without inventing replacement limits.
    try:
        SafetyLimits.from_config(config)
        report["safety_configuration"] = "complete"
    except (ValueError, KeyError, TypeError) as exc:
        report["safety_configuration"] = str(exc)
    if args.connect:
        with ExitStack() as stack:
            arm, camera, reader = _devices(config, stack)
            durations = []
            obs = None
            for _ in range(args.samples):
                start = time.monotonic()
                obs = reader.read()
                durations.append(time.monotonic() - start)
            report.update(connected=True, state=obs.state, image_shape=list(obs.image.shape),
                          camera_time_domain=obs.camera_timestamp_domain,
                          observation_read_p95_s=float(np.percentile(durations, 95)),
                          hardware_synchronized=False)
            if args.preview_file:
                _preview(obs.image, args.preview_file)
    return report


def _preview(image, filename):
    from PIL import Image
    target = Path(filename)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".tmp.png")
    Image.fromarray(image).save(temp)
    temp.replace(target)


def _wait_espnow_target(arm, deadline):
    from .collection import TimingError
    while time.monotonic() < deadline:
        snapshot = arm.read_snapshot()
        if snapshot.get("mode") == "gated" and snapshot.get("target_counts") is not None:
            return
        time.sleep(.005)
    raise TimingError("No fresh ESP-NOW leader packet before control deadline; no command sent")


def record_mock(args):
    from .dataset import V21Recorder, validate_dataset
    config = _json(args.config)
    if config.get("robot", {}).get("backend") != "mock" or config.get("camera", {}).get("backend") != "mock":
        raise ValueError("record-mock accepts only mock robot and camera")
    if args.episodes < 1 or args.frames < 2:
        raise ValueError("use >=1 episode and >=2 frames")
    fps = _fps(config)
    class DemoSource:
        def __init__(self):
            self.index = 0
        def read(self, obs):
            action = obs.state.copy()
            action[0] += 1 if self.index % 8 < 4 else -1
            self.index += 1
            return Command(action, time.monotonic(), "synthetic_pipeline_smoke_only")
    with ExitStack() as stack:
        arm, camera, reader = _devices(config, stack)
        recorder = V21Recorder(args.repo_id, args.root, fps, control_mode=_mode(config),
            image_shape=(camera.height, camera.width, 3), provenance=_provenance(config, "synthetic", args))
        stack.callback(recorder.finalize, discard_pending=True)
        from .audit import CommandAudit
        audit = CommandAudit(recorder.root / "meta/nexarm")
        stack.callback(audit.close)
        executor = _executor(arm, config, True)
        session = CollectionSession(reader, executor, DemoSource(), recorder, fps=fps, audit=audit, **{
            k: v for k, v in config.get("collection", {}).items()
            if k in {"max_observation_age_s", "max_source_age_s", "max_period_error_s"}})
        for ep in range(args.episodes):
            session.start()
            for i in range(args.frames):
                start = time.monotonic()
                session.step()
                time.sleep(max(0, 1 / fps - (time.monotonic() - start)))
            session.save(success=True, metadata={"simulation_only": True, "physical_grasp_verified": False})
    return validate_dataset(args.root, deep=True)


def record(args):
    from .dataset import V21Recorder
    from .terminal import TerminalKeys
    config = _json(args.config)
    fps = _fps(config)
    _check_real(config, enable_motion=args.enable_motion)
    limits = SafetyLimits.from_config(config)
    if args.source == "espnow" and config.get("robot", {}).get("backend") != "espnow_serial":
        raise ValueError("--source espnow requires the native espnow_serial firmware adapter")
    if config.get("robot", {}).get("backend") == "espnow_serial" and args.source != "espnow":
        raise ValueError("native hardware recording requires --source espnow for verified expert target labels")
    if args.source == "leader" and _mode(config) != "cartesian_pose":
        raise ValueError("USB pose leader source is only for cartesian_pose control mode")
    if args.source == "keyboard" and _mode(config) != "cartesian_pose":
        raise ValueError("keyboard Cartesian jog source cannot label servo_counts data")
    if args.source == "leader":
        master_cfg = config.get("leader", {})
        # Verify mapping and independent ownership before opening either device.
        if device_identity(master_cfg.get("robot", {})) == device_identity(config):
            raise ValueError("leader and follower must be different devices")
        if master_cfg.get("scale") is None or master_cfg.get("offset") is None:
            raise ValueError("leader scale and offset require physical calibration")
    if args.source == "jsonl" and not args.commands:
        raise ValueError("--source jsonl requires --commands")
    with TerminalKeys() as keys, ExitStack() as stack:
        arm, camera, reader = _devices(config, stack)
        if args.source == "keyboard":
            source = KeyboardCommandSource(step=config.get("keyboard", {}).get("step"))
        elif args.source == "espnow":
            from .espnow import EspNowLeaderSource
            source = EspNowLeaderSource(arm)
        elif args.source == "leader":
            master = make_arm(master_cfg["robot"])
            stack.callback(master.close)
            source = LeaderPoseSource(master, master_cfg["scale"], master_cfg["offset"],
                max_age_s=master_cfg.get("max_age_s", .25),
                validated_on_hardware=master_cfg.get("validated_on_hardware", False))
            master.connect()
        else:
            source = JsonlCommandSource(args.commands)
        stack.callback(source.close)
        recorder = V21Recorder(args.repo_id, args.root, fps, control_mode=_mode(config), image_shape=(camera.height, camera.width, 3),
                               resume=args.resume, provenance=_provenance(config, args.source, args))
        stack.callback(recorder.finalize, discard_pending=True)
        from .audit import CommandAudit
        audit = CommandAudit(recorder.root / "meta/nexarm")
        stack.callback(audit.close)
        executor = _executor(arm, config, args.enable_motion or arm.is_mock)
        session = CollectionSession(reader, executor, source, recorder, fps=fps, audit=audit, **{
            k: v for k, v in config.get("collection", {}).items()
            if k in {"max_observation_age_s", "max_source_age_s", "max_period_error_s"}})
        print("Enter: start | V: save success | B: save failure | X: discard | Esc: exit")
        print("Hold/repeat Space to keep control enabled.")
        if args.source == "keyboard":
            print("Keyboard jog: a/d x, s/w y, f/r z, j/l pitch, k/i roll, u/o claw")
        print("Releasing control ends the current episode as inconclusive. No automatic reset/open/stop command.")
        last_control = -float("inf")
        lease_s = config.get("collection", {}).get("control_lease_s", .6)
        if not isinstance(lease_s, (int, float)) or not .1 <= lease_s <= 1.0:
            raise ValueError("control_lease_s must be between 0.1 and 1.0")
        try:
            while True:
                start = time.monotonic()
                obs = reader.read()
                now = time.monotonic()
                controls = keys.poll()
                quit_requested = False
                for key in controls:
                    if key == "\x1b":
                        quit_requested = True
                        break
                    if key == " " or (isinstance(source, KeyboardCommandSource) and key in KeyboardCommandSource._keys):
                        last_control = now
                        if isinstance(source, KeyboardCommandSource):
                            source.set_active(True, obs)
                            source.feed_key(key, obs)
                    elif key in ("\r", "\n") and not session.active:
                        if now - last_control > lease_s:
                            print("Press Space first, then Enter to record.")
                            continue
                        if args.source == "espnow":
                            arm.take_control("gated", limits=limits)
                            _wait_espnow_target(arm, last_control + lease_s)
                            obs = reader.read()
                        session.start()
                        print(f"recording episode {recorder.episode_index}")
                    elif key in ("V", "B") and session.frames:
                        if args.source == "espnow":
                            arm.release()
                        index = session.save(success=key == "V")
                        print(f"saved episode {index}, success={key == 'V'}")
                    elif key == "X":
                        if args.source == "espnow":
                            arm.release()
                        session.discard()
                        print("episode discarded")
                if quit_requested:
                    break
                if now - last_control > lease_s:
                    if isinstance(source, KeyboardCommandSource):
                        source.set_active(False, obs)
                    if session.frames:
                        if args.source == "espnow":
                            arm.release()
                        session.save(success=None, outcome="control_lease_expired")
                        print("control expired: saved inconclusive, no further command")
                    elif session.active:
                        if args.source == "espnow":
                            arm.release()
                        session.discard()
                elif session.active:
                    session.step(obs, control_deadline_monotonic_s=last_control + lease_s)
                if args.preview_file:
                    _preview(obs.image, args.preview_file)
                # Episode encoding is outside any active control interval.
                time.sleep(max(0, 1 / fps - (time.monotonic() - start)))
        except BaseException as exc:
            audit.write("record_aborted", error_type=type(exc).__name__, error=str(exc),
                        episode_index=recorder.episode_index, pending_frames=recorder.pending_frames)
            if args.source == "espnow":
                try:
                    arm.release()
                except Exception as release_exc:
                    audit.write("release_failed", error_type=type(release_exc).__name__, error=str(release_exc))
            if recorder.pending_frames:
                session.save(success=None, outcome="aborted", metadata={"error_type": type(exc).__name__})
            raise
        if args.source == "espnow":
            arm.release()
        if recorder.pending_frames:
            session.save(success=None, outcome="operator_exit")
    return {"root": str(Path(args.root).resolve()), "status": "recording_finished"}


def run_policy(args):
    from .deploy import rollout
    from .policy import ACTInference
    config = _json(args.config)
    _validate_backend_mode(config)
    if args.execute and not args.enable_motion:
        raise ValueError("execution requires --execute --enable-motion")
    if args.execute:
        _check_real(config, enable_motion=args.enable_motion)
    fps = _fps(config)
    camera = config.get("camera", {})
    policy = ACTInference(args.checkpoint, device=args.device, expected_fps=fps,
                          expected_image_shape=(camera.get("height", 480), camera.get("width", 640), 3),
                          expected_control_mode=_mode(config))
    if args.execute and policy.metadata.get("provenance", {}).get("simulation_only") is True and config.get("robot", {}).get("backend") != "mock":
        raise ValueError("A synthetic smoke-test checkpoint cannot control real hardware")
    _check_runtime_contract(policy.metadata, config)
    with ExitStack() as stack:
        arm, _, reader = _devices(config, stack)
        if args.execute and config.get("robot", {}).get("backend") == "espnow_serial":
            arm.take_control("auto", limits=SafetyLimits.from_config(config))
        executor = _executor(arm, config, args.execute and args.enable_motion)
        return rollout(policy, reader, executor, fps=fps, steps=args.steps, log_path=args.log,
                       execute=args.execute, max_age_s=config.get("collection", {}).get("max_observation_age_s", .5),
                       max_inference_s=args.max_inference_s)


def build_parser():
    parser = argparse.ArgumentParser(description="NexArm ACT / LeRobot dataset v2.1")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("doctor", help="configuration/read-only hardware diagnostics")
    p.add_argument("--config", required=True); p.add_argument("--connect", action="store_true")
    p.add_argument("--samples", type=int, default=5); p.add_argument("--preview-file")
    p = sub.add_parser("record-mock", help="synthetic data pipeline check, no hardware")
    p.add_argument("--config", default="configs/counts.mock.json"); p.add_argument("--root", required=True)
    p.add_argument("--repo-id", default="local/nexarm-act-smoke")
    p.add_argument("--episodes", type=int, default=3); p.add_argument("--frames", type=int, default=10)
    p = sub.add_parser("record", help="local expert teleoperation and synchronized episode recording")
    for key in ("config", "root", "repo-id"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--source", choices=("espnow", "leader", "keyboard", "jsonl"), default="espnow")
    p.add_argument("--commands"); p.add_argument("--resume", action="store_true")
    p.add_argument("--enable-motion", action="store_true"); p.add_argument("--preview-file")
    for name in ("operator", "shoe-id", "scene-id", "session-id"):
        p.add_argument("--" + name)
    p = sub.add_parser("inspect", help="offline metadata and data/video validation")
    p.add_argument("--root", required=True); p.add_argument("--deep", action="store_true")
    p = sub.add_parser("train", help="train official ACT with episode-held-out data")
    p.add_argument("--config", required=True)
    p = sub.add_parser("rollout", help="shadow inference by default")
    for name in ("config", "checkpoint", "log"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--device", default="cpu"); p.add_argument("--steps", type=int, default=30)
    p.add_argument("--execute", action="store_true"); p.add_argument("--enable-motion", action="store_true")
    p.add_argument("--max-inference-s", type=float, default=.2)
    p = sub.add_parser("evaluate", help="offline held-out first-action error report")
    p.add_argument("--root", required=True); p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True); p.add_argument("--device", default="cpu")
    p.add_argument("--split", choices=("train", "validation", "test"), default="test")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "doctor":
            if args.samples < 1:
                raise ValueError("samples must be positive")
            report = doctor(args)
        elif args.command == "record-mock":
            report = record_mock(args)
        elif args.command == "record":
            report = record(args)
        elif args.command == "inspect":
            from .dataset import validate_dataset
            report = validate_dataset(args.root, deep=args.deep)
        elif args.command == "train":
            from .train import TrainConfig, train
            report = train(TrainConfig.from_json(args.config))
        elif args.command == "rollout":
            report = run_policy(args)
        else:
            from .evaluation import evaluate
            report = evaluate(args.root, args.checkpoint, args.output, device=args.device, split=args.split)
        _print(report)
        return 2 if report.get("valid") is False else 0
    except KeyboardInterrupt:
        print("Interrupted; native authorization released if transport is healthy; no reset/open or motion retry.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
