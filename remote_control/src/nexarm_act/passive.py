"""Factory teleoperation observer. The USB transport permits only command 11.

Vendored _factory_sdk.py is an unchanged copy of nex_arm/nexarm_sdk.py,
SHA256 b7460211d77baba7d0a071a8e12e9723dc7896e02d8b5283848e98e95d37d44b.
No controller movement, reset, takeover or soft-stop is sent here.
"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import numpy as np

from . import _factory_sdk as sdk
from .dataset import V21Recorder
from .hardware import AdvisoryLock, CameraFrame, HardwareError, make_camera
from .terminal import TerminalKeys


class ReadOnlyClient(sdk.NexArm):
    """Enforce a read-only command allowlist at the final SDK send boundary."""

    def _send(self, command, args=b""):
        if command != sdk.CMD_GET_CUR_COORDS or args:
            raise HardwareError("Factory observer only permits empty command-11 queries")
        return super()._send(command, args)

    def _request(self, command, args=b"", *, timeout=None, retries=0):
        # Never retry: bounded query duration is essential for frame timing.
        return super()._request(command, args, timeout=timeout, retries=0)


class FactoryObserver:
    def __init__(self, config):
        cfg = config["robot"]
        self.port = str(Path(cfg["port"]).expanduser().resolve())
        self.client = ReadOnlyClient(port=self.port, timeout=cfg["timeout_s"], baudrate=cfg["baudrate"])
        self.lock = AdvisoryLock("serial:" + self.port)
        self.last_response = None

    def connect(self):
        from .local_setup import serial_holders
        self.lock.acquire()
        try:
            holders = serial_holders(self.port)
            if holders:
                raise HardwareError(f"串口已被占用，请退出旧 link/监视器：{holders}")
            self.client.connect()
            return self
        except BaseException:
            self.lock.release()
            raise

    def read(self):
        start = time.monotonic()
        self.last_response = self.client.get_feedback()
        end = time.monotonic()
        counts = self.last_response.servo_positions
        if counts is None:
            raise HardwareError("原厂响应只有位姿，没有六路实测 count；不能使用 count 采集器。"
                                f"实际响应：{self.last_response.as_dict()}")
        if len(counts) != 6 or any(type(v) is not int or not 0 <= v <= 4096 for v in counts):
            raise HardwareError("原厂反馈不是有效的六路原始 count")
        return np.asarray(counts, dtype=np.float32), start, end

    def close(self):
        try:
            self.client.close()
        finally:
            self.lock.release()


class MockObserver:
    """Deterministic moving feedback; no robot transport is constructed."""
    def __init__(self):
        self.index = 0

    def connect(self):
        return self

    def read(self):
        now = time.monotonic()
        self.index += 1
        return np.full(6, 2000 + self.index % 100, dtype=np.float32), now, time.monotonic()

    def close(self):
        pass


@dataclass
class Sample:
    state: np.ndarray
    image: np.ndarray | dict[str,np.ndarray]
    timing: dict


GRIPPER_CLOSED_THRESHOLD = 1965


def action_label(horizon, gripper_threshold=GRIPPER_CLOSED_THRESHOLD):
    return {"source": "future_measured_state", "offset_frames": horizon,
            "actual_controller_command_observed": False, "pairing": "within_episode_only",
            "gripper_label": {"feature": "gripper_closed", "closed_value": 1,
                               "open_value": 0, "threshold_count": gripper_threshold,
                               "rule": "future servo_6_count > threshold => closed; <= threshold => open"}}


def label_gripper_closed(count, threshold=GRIPPER_CLOSED_THRESHOLD):
    """Return 1 for the high-count closed cluster, 0 for the open cluster."""
    if not isinstance(count, (int, float, np.integer, np.floating)) or not np.isfinite(count):
        raise ValueError("gripper count must be finite")
    if type(threshold) is not int or not 0 < threshold <= 4096:
        raise ValueError("gripper threshold must be an integer in [1,4096]")
    return int(float(count) > threshold)


class PassiveEpisode:
    """Bounded lookahead queue; no final-frame duplication or cross-episode pair."""
    def __init__(self, recorder, horizon, gripper_threshold=GRIPPER_CLOSED_THRESHOLD):
        if type(horizon) is not int or not 1 <= horizon <= 100:
            raise ValueError("action_offset_frames must be an integer in [1,100]")
        self.recorder, self.horizon = recorder, horizon
        self.gripper_threshold = gripper_threshold
        self.queue = deque()
        self.observations = 0
        self.termination = {}

    def append(self, sample):
        self.queue.append(sample)
        self.observations += 1
        if len(self.queue) <= self.horizon:
            return
        source = self.queue.popleft()
        dt = sample.timing["state_receive_monotonic_s"] - source.timing["state_receive_monotonic_s"]
        if not math.isfinite(dt) or dt <= 0:
            raise HardwareError("nonmonotonic feedback timestamps")
        timing = {**source.timing, "action_label": "future_measured_state",
                  "action_offset_frames": self.horizon, "action_observation_offset_s": dt,
                  "action_state_request_monotonic_s": sample.timing["state_request_monotonic_s"],
                  "action_state_receive_monotonic_s": sample.timing["state_receive_monotonic_s"],
                  "motion_command_sent": False}
        action = sample.state.copy()
        if getattr(self.recorder, "control_mode", None) == "servo_counts_binary_gripper":
            action[5] = label_gripper_closed(sample.state[5], self.gripper_threshold)
            timing["gripper_closed_label"] = int(action[5])
            timing["gripper_label_source_count"] = float(sample.state[5])
            timing["gripper_label_threshold_count"] = self.gripper_threshold
        self.recorder.add_frame(source.state, action, source.image, timing=timing)

    def finish(self, *, success=None, outcome=None, discard=False):
        label = action_label(self.horizon, self.gripper_threshold)
        if getattr(self.recorder, "control_mode", None) != "servo_counts_binary_gripper":
            label.pop("gripper_label")
        metadata = {"raw_observations": self.observations, "unlabeled_tail_frames": len(self.queue),
                    "motion_commands_sent": 0, "action_label": label,
                    **self.termination}
        if discard or not self.recorder.pending_frames:
            self.recorder.discard_episode()
            index = None
        else:
            index = self.recorder.save_episode(success=success, outcome=outcome, metadata=metadata)
        self.queue.clear()
        self.observations = 0
        return index


def validate_config(config):
    if config.get("recording_mode") != "factory_passive":
        raise ValueError("需要独立的 recording_mode=factory_passive 配置，不使用 espnow.local.json")
    if config.get("control_mode") != "servo_counts":
        raise ValueError("factory observer currently requires servo_counts")
    if config.get('action_schema', 'servo_counts_binary_gripper') not in ('servo_counts', 'servo_counts_binary_gripper'):
        raise ValueError('action_schema must be servo_counts or servo_counts_binary_gripper')
    threshold = config.get('gripper', {}).get('closed_threshold_count', GRIPPER_CLOSED_THRESHOLD)
    label_gripper_closed(0, threshold)
    if type(config.get("fps")) is not int or not 1 <= config["fps"] <= 30:
        raise ValueError("fps must be an integer in [1,30]")
    duration = config.get("max_episode_duration_s", 600)
    if type(duration) not in (int, float) or not math.isfinite(duration) or not 0 < duration <= 600:
        raise ValueError("max_episode_duration_s must be finite and in (0,600]")
    robot = config.get("robot", {})
    if robot.get("backend") == "factory_remote":
        from .remote_factory import validate_remote
        validate_remote(config)
    else:
        if robot.get("backend") != "factory_serial" or not isinstance(robot.get("port"), str) or not robot["port"]:
            raise ValueError("explicit factory_serial port required")
        if robot.get("baudrate") != 1000000:
            raise ValueError("factory USB binary protocol requires baudrate=1000000")
    if config.get("camera", {}).get("fps", 0) < config["fps"]:
        raise ValueError("camera fps must be >= recording fps")
    for value, name in [(robot.get("timeout_s"), "robot.timeout_s"),
                        (config.get("max_pair_skew_s"), "max_pair_skew_s"),
                        (config.get("max_period_error_s"), "max_period_error_s")]:
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    offset = config.get("action_offset_frames")
    if type(offset) is not int or not 1 <= offset <= 100:
        raise ValueError("action_offset_frames must be an integer in [1,100]")


def read_sample(observer, camera, config):
    if getattr(observer, "paired_remote", False):
        return observer.read_sample(config)
    start = time.monotonic()
    frame: CameraFrame = camera.read()
    state, requested, received = observer.read()
    if received - frame.capture_monotonic_s > config["max_pair_skew_s"]:
        raise HardwareError("相机与反馈接收时间差过大；本集停止，不补帧")
    return Sample(state, frame.image, {
        "loop_start_s": start, "capture_monotonic_ns": round(frame.capture_monotonic_s * 1e9),
        "camera_receive_monotonic_s": frame.capture_monotonic_s,
        "camera_device_timestamp_ms": frame.device_timestamp_ms,
        "camera_timestamp_domain": frame.device_timestamp_domain,
        "camera_frame_number": frame.frame_number, "state_request_monotonic_s": requested,
        "state_receive_monotonic_s": received, "state_query_duration_s": received - requested,
        "hardware_synchronized": False,
    })


def diagnose(observer, camera, config, samples, *, trace=None, live=False):
    """Keep per-query evidence; unchanged feedback alone is not a fault verdict.

    Host receipt times and original response arguments do not establish encoder
    freshness, leader targets, or the controller's actual acquisition timestamp.
    Flush each row so completed samples survive a later query failure or Ctrl+C.
    """
    durations, states = [], []
    times, pair_skews, frame_times = [], [], []
    request_times=[]
    dual_timings=[]
    last_sample = None
    deadline = time.monotonic()
    for index in range(samples):
        if not getattr(observer, "device_paced", False):
            time.sleep(max(0, deadline - time.monotonic()))
        start = time.monotonic()
        if camera is None:
            state, requested, received = observer.read()
            timing = {"state_request_monotonic_s": requested, "state_receive_monotonic_s": received,
                      "state_query_duration_s": received - requested}
        else:
            last_sample = read_sample(observer, camera, config)
            state, timing = last_sample.state, last_sample.timing
            if timing.get("cameras"):dual_timings.append(timing)
        duration = time.monotonic() - start
        states.append(state)
        durations.append(duration)
        times.append(timing["state_receive_monotonic_s"])
        request_times.append(timing["state_request_monotonic_s"])
        if "camera_receive_monotonic_s" in timing:
            pair_skews.append(timing["state_receive_monotonic_s"] - timing["camera_receive_monotonic_s"])
            frame_times.append(timing["camera_device_timestamp_ms"] / 1000)
        response = getattr(observer, "last_response", None)
        row = {"sample_index": index, "state_counts": state.tolist(), **timing,
               "motion_command_sent": False,
               "raw_feedback": None if response is None else response.as_dict()}
        if trace is not None:
            trace.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            trace.flush()
        if live:
            print(f"[{index + 1:04d}/{samples}] counts=" + " ".join(f"{v:4.0f}" for v in state)
                  + f" | query={timing['state_query_duration_s'] * 1000:.1f} ms", flush=True)
        deadline = start + 1 / config["fps"]
    minimum, maximum = np.min(states, axis=0), np.max(states, axis=0)
    summary = {"samples": samples, "state_counts": states[-1].tolist(),
               "first_state_counts": states[0].tolist(),
               "minimum_counts_in_test": minimum.tolist(), "maximum_counts_in_test": maximum.tolist(),
               "count_range_in_test": (maximum - minimum).tolist(),
               "unchanged_feedback_channels": [i + 1 for i in range(6) if maximum[i] == minimum[i]],
               "feedback_freshness_verified": False,
               "observation_read_p95_s": float(np.percentile(durations, 95))}
    summary.update(target_sampling_hz=config["fps"], camera_fps=config.get("camera", {}).get("fps"),
                   device_paced=getattr(observer, "device_paced", False))
    if len(times) > 1:
        intervals = np.diff(times)
        summary.update(measured_sampling_hz=None if times[-1] <= times[0] else float((len(times) - 1) / (times[-1] - times[0])),
                       sample_period_p95_s=float(np.percentile(intervals, 95)),
                       sample_period_max_error_s=float(np.max(np.abs(intervals - 1 / config["fps"]))))
        if frame_times and frame_times[-1] > frame_times[0]:
            summary["measured_camera_fps"] = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
        cadence=np.diff(request_times) if dual_timings else intervals
        summary["sampling_rate_validated"] = bool(np.all(cadence > 0) and np.all(np.abs(cadence - 1 / config["fps"]) <= config.get("max_period_error_s", .15)))
        if dual_timings:
            summary["sampling_interval_basis"]="local_feedback_request"
            summary["request_period_max_error_s"]=float(np.max(np.abs(cadence-1/config["fps"])))
    if pair_skews:
        summary["pair_skew_p95_s"] = float(np.percentile(pair_skews, 95))
    if dual_timings:
        summary["cameras"]={}
        for name,cfg in config["cameras"].items():
            rows=[r["cameras"][name] for r in dual_timings]
            device_dt=np.diff([r["device_timestamp_ms"] for r in rows])/1000
            summary["cameras"][name]={"serial":cfg["serial"],"stored_fps":config["fps"],
                "native_fps":cfg["native_fps"],"unique_frame_numbers":len({r["frame_number"] for r in rows}),
                "measured_stored_fps":None if not len(device_dt) else float(1/np.mean(device_dt))}
        summary["camera_pair_receive_skew_max_s"]=max(r["camera_pair_skew_s"] for r in dual_timings)
        summary["camera_pair_device_skew_max_s"]=max((r["camera_device_pair_skew_s"] for r in dual_timings if r["camera_device_pair_skew_s"] is not None),default=None)
        summary["image_feedback_span_max_s"]=max(r["image_feedback_span_s"] for r in dual_timings)
        summary["local_service_revision"]=observer.health.get("service_revision")
    return summary, last_sample


def interactive(recorder, observer, camera, config, keys):
    """Terminal state machine, injectable for tests; only observation APIs used."""
    episode = None
    capturing = False
    next_sample = 0.0
    last_start = None
    period = 1 / config["fps"]
    last_status = 0.0
    max_duration = config.get("max_episode_duration_s", 600)
    max_observations = max(1, math.floor(max_duration * config["fps"]))
    gripper_threshold = config.get("gripper", {}).get("closed_threshold_count", GRIPPER_CLOSED_THRESHOLD)
    episode_started = None
    device_paced = getattr(observer, "device_paced", False)
    def stop_acquisition():
        if device_paced:
            observer.end_episode()
    def pause_acquisition(reason):
        nonlocal capturing
        capturing = False
        if episode is not None:
            episode.termination.update(pause_reason=reason, max_episode_duration_s=max_duration)
        if device_paced:
            remaining = observer.pause_episode()
            if remaining:
                print(f"\n已停止本地采样，正在收取剩余 {remaining} 帧，请稍候……", flush=True)
            for _ in range(remaining):
                if episode.observations >= max_observations:
                    break
                episode.append(read_sample(observer, camera, config))
            stop_acquisition()
    def failed_acquisition(exc):
        nonlocal capturing
        capturing = False
        episode.termination.update(stop_reason="read_or_timing_error", stop_detail=str(exc))
        try:
            stop_acquisition()
        except Exception:
            pass
        print(f"\n采集异常，已暂停：{exc}。已有 {recorder.pending_frames} 帧尚未保存；S 成功保存 / F 失败保存 / D 丢弃。", flush=True)
    print("Enter 开始/暂停一集；S 保存成功；F 保存失败；D 丢弃；Q/Esc 退出。", flush=True)
    print(f"单集最长 {max_duration:g} 秒；到时暂停，等待 S/F/D，不自动判为成功。", flush=True)
    print("终端只记录；主臂继续控制从臂。保存/退出不会停止机械臂。", flush=True)
    try:
        while True:
            for key in keys.poll():
                key = key.lower()
                if key in ("q", "\x1b"):
                    return
                if key in ("\r", "\n"):
                    if episode is None:
                        if device_paced:
                            observer.begin_episode()
                        episode = PassiveEpisode(recorder, config["action_offset_frames"], gripper_threshold)
                        capturing, next_sample, last_start = True, time.monotonic(), None
                        episode_started = next_sample
                        print(f"\n录制第 {recorder.episode_index} 集。", flush=True)
                    elif capturing:
                        try:
                            pause_acquisition("operator_pause")
                            print("\n已暂停：S 成功保存 / F 失败保存 / D 丢弃。", flush=True)
                        except Exception as exc:
                            failed_acquisition(exc)
                    else:
                        print("先按 S/F/D 处理本集，再按 Enter 开始下一集。", flush=True)
                elif key in ("s", "f", "d") and episode is not None:
                    if capturing and key != "d":
                        try:
                            pause_acquisition("operator_save")
                        except Exception as exc:
                            failed_acquisition(exc)
                            continue
                    stop_acquisition()
                    count = recorder.pending_frames
                    index = episode.finish(success=key == "s", discard=key == "d")
                    episode, capturing = None, False
                    print(f"\n{'已丢弃（或有效帧不足）' if index is None else f'已保存第 {index} 集：{count} 帧'}；Enter 下一集。", flush=True)
            if not capturing:
                time.sleep(.02)
                continue
            now = time.monotonic()
            if episode.observations >= max_observations or now - episode_started >= max_duration:
                try:
                    pause_acquisition("duration_limit")
                    print(f"\n已达到单集上限 {max_duration:g} 秒，已暂停；S 成功保存 / F 失败保存 / D 丢弃。", flush=True)
                except Exception as exc:
                    failed_acquisition(exc)
                continue
            if not device_paced and now < next_sample:
                time.sleep(min(.02, next_sample - now))
                continue
            try:
                if not device_paced and last_start is not None and abs(now - last_start - period) > config["max_period_error_s"]:
                    raise HardwareError("采样周期偏差过大；请降低 fps，检查磁盘/USB 负载")
                last_start = now
                next_sample = now + period
                episode.append(read_sample(observer, camera, config))
            except Exception as exc:
                failed_acquisition(exc)
                continue
            if now - last_status >= 1 and episode is not None:
                elapsed = episode.observations / config["fps"]
                print(f"\r第 {recorder.episode_index} 集 | {elapsed:.1f}/{max_duration:g} 秒 | 已采 {episode.observations} | 可保存 {recorder.pending_frames} 帧", end="", flush=True)
                last_status = now
    finally:
        try:
            stop_acquisition()
        except Exception as exc:
            print(f"本地观察流关闭未确认：{type(exc).__name__}；关闭本地 link 可释放设备。", flush=True)
        if episode is not None:
            index = episode.finish(success=None, outcome=episode.termination.get("stop_reason", "interrupted_or_quit"))
            print(f"\n未标记的本集保存为未知结果：{index}。", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="原厂遥操作旁路记录；只查询反馈，不控制机械臂")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("doctor", "record"):
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path, default=Path("configs/factory.local.json"))
        p.add_argument("--mock", action="store_true", help="模拟从臂和相机；不打开任何设备")
        if name == "doctor":
            p.add_argument("--samples", type=int, default=30)
            p.add_argument("--camera", action="store_true", help="同时启动 D455；默认只查从臂")
            p.add_argument("--preview-file", type=Path)
            p.add_argument("--live", action="store_true", help="逐次打印六路 count；不发送运动命令")
            p.add_argument("--trace-file", type=Path, help="保存逐次反馈与原始响应 JSONL；拒绝覆盖")
        else:
            p.add_argument("--root", type=Path, required=True)
            p.add_argument("--repo-id", default="local/nexarm-shoes-factory")
            p.add_argument("--task", default="pick up the shoe")
            p.add_argument("--resume", action="store_true")
            for field in ("operator", "shoe-id", "scene-id", "session-id"):
                p.add_argument("--" + field)
    args = parser.parse_args(argv)
    config = json.loads(args.config.expanduser().read_text())
    validate_config(config)
    if args.command == "doctor" and not 1 <= args.samples <= 10000:
        parser.error("samples must be in [1,10000]")
    if args.command == "doctor" and args.preview_file and not args.camera:
        parser.error("--preview-file requires --camera")
    if args.mock:
        config["camera"] = {"backend": "mock", "width": 320, "height": 240, "fps": config["fps"]}
    remote = not args.mock and config["robot"]["backend"] == "factory_remote"
    if remote:
        print("服务器通过 SSH 链路接收本地配对 RGB/六路反馈；本工具不发送运动指令。", flush=True)
    elif not args.mock:
        print("打开 USB 可能复位原厂固件。首次检查请支撑从臂、断开舵机动力；本工具只查询 command 11。", flush=True)
    try:
        with ExitStack() as stack:
            trace = None
            if args.command == "doctor" and args.trace_file:
                trace_path = args.trace_file.expanduser()
                trace_path.parent.mkdir(parents=True, exist_ok=True)
                trace = stack.enter_context(trace_path.open("x", encoding="utf-8"))
            if remote:
                from .remote_factory import RemoteFactoryObserver
                observer = RemoteFactoryObserver(config)
            else:
                observer = MockObserver() if args.mock else FactoryObserver(config)
            stack.callback(observer.close)
            observer.connect()
            state, _, _ = observer.read()  # Fail before creating a dataset if six-count feedback is unavailable.
            camera = None
            if remote:
                camera = observer  # One paired request, not separate network reads.
            elif args.command == "record" or args.camera:
                camera = make_camera(config)
                stack.callback(camera.close)
                camera.start()
            if args.command == "doctor":
                if getattr(observer, "device_paced", False):
                    observer.begin_episode()
                try:
                    summary, sample = diagnose(observer, camera, config, args.samples, trace=trace, live=args.live)
                finally:
                    if getattr(observer, "device_paced", False):
                        observer.end_episode()
                if sample is not None and args.preview_file:
                    from PIL import Image
                    args.preview_file.parent.mkdir(parents=True, exist_ok=True)
                    images=sample.image if isinstance(sample.image,dict) else {"front":sample.image}
                    for key,rgb in images.items():
                        name=key.rsplit(".",1)[-1]
                        path=(args.preview_file.with_name(args.preview_file.stem+"-"+name+args.preview_file.suffix)
                              if isinstance(sample.image,dict) else args.preview_file)
                        Image.fromarray(rgb).save(path)
                print(json.dumps({"recording_mode": "factory_passive", "connected": True,
                    "simulation_only": args.mock or getattr(observer, "simulation_only", False), "motion_commands_sent": 0, **summary,
                    "trace_file": None if trace is None else str(trace_path),
                    "recommended_period_s": 1 / config["fps"],
                    "camera_started": camera is not None, "hardware_synchronized": False,
                    "teleoperation_coexistence": "requires_operator_observation",
                    "image_shape": None if sample is None else (
                        {key:list(rgb.shape) for key,rgb in sample.image.items()}
                        if isinstance(sample.image,dict) else list(sample.image.shape))}, indent=2))
                return 0
            # Validate TTY before reserving the new dataset root.
            keys = stack.enter_context(TerminalKeys())
            first = read_sample(observer, camera, config)
            robot_provenance = {"backend": "mock" if args.mock else config["robot"]["backend"]}
            if remote:
                robot_provenance["base_url"] = config["robot"]["base_url"]
            else:
                robot_provenance["port"] = config["robot"].get("port")
            binary_gripper = config.get("action_schema", "servo_counts_binary_gripper") == "servo_counts_binary_gripper"
            gripper_threshold = config.get("gripper", {}).get("closed_threshold_count", GRIPPER_CLOSED_THRESHOLD)
            if type(gripper_threshold) is not int or not 0 < gripper_threshold <= 4096:
                raise ValueError("gripper.closed_threshold_count must be integer in [1,4096]")
            labels = action_label(config["action_offset_frames"], gripper_threshold)
            if not binary_gripper:
                labels.pop("gripper_label")
            provenance = {"source": "factory_passive", "simulation_only": args.mock or getattr(observer, "simulation_only", False),
                "action_label": labels,
                "operator": args.operator, "shoe_id": args.shoe_id, "scene_id": args.scene_id,
                "session_id": args.session_id, "camera": config["camera"],
                "robot": robot_provenance,
                "motion_commands_sent": 0, "hardware_synchronized": False}
            if config.get("cameras") and not args.mock:provenance["cameras"]=config["cameras"]
            image_shape=next(iter(first.image.values())).shape if isinstance(first.image,dict) else first.image.shape
            camera_keys=tuple(first.image) if isinstance(first.image,dict) else None
            recorder = V21Recorder(args.repo_id, args.root, config["fps"], image_shape=image_shape,
                camera_keys=camera_keys,
                task=args.task, resume=args.resume, provenance=provenance,
                control_mode="servo_counts_binary_gripper" if binary_gripper else "servo_counts",
                image_writer_threads=4 if getattr(observer, "device_paced", False) else 0)
            stack.callback(recorder.finalize)
            interactive(recorder, observer, camera, config, keys)
        return 0
    except (KeyboardInterrupt, EOFError):
        print("\n记录结束；未发送停止、复位或运动命令。", flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
