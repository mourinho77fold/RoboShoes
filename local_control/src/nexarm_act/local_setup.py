"""Local enumeration and explicit READ-only native bridge diagnostics."""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from pathlib import Path
import secrets
import socket
import sys

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/espnow.local.json"


def initialize(config):
    config = Path(config).expanduser()
    payload = (ROOT / "configs/espnow.local-link.example.json").read_bytes()
    config.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(config, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return {"config": str(config), "created": False, "existing_preserved": True}
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        config.unlink(missing_ok=True)
        raise
    return {"config": str(config), "created": True, "safety_validated": False}


def serial_inventory():
    paths = sorted(set(glob.glob("/dev/serial/by-id/*") +
                       glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*")))
    return [{"path": name, "device": str(Path(name).resolve()),
             "read_write_access": os.access(name, os.R_OK | os.W_OK)} for name in paths]


def serial_holders(port):
    """Visible Linux processes only; this cannot prove exclusive access."""
    target = str(Path(port).expanduser().resolve())
    holders = []
    for directory in Path("/proc").glob("[0-9]*"):
        try:
            for fd in (directory / "fd").iterdir():
                try:
                    match = os.readlink(fd) == target
                except OSError:
                    continue
                if match:
                    holders.append({"pid": int(directory.name),
                                    "name": (directory / "comm").read_text().strip()})
                    break
        except (OSError, ValueError):
            continue
    return holders


def camera_inventory():
    try:
        import pyrealsense2 as rs
        cameras = []
        for device in rs.context().query_devices():
            item = {}
            for name in ("name", "serial_number", "firmware_version", "usb_type_descriptor"):
                key = getattr(rs.camera_info, name)
                if device.supports(key):
                    item[name] = device.get_info(key)
            cameras.append(item)
        return {"devices": cameras, "stream_started": False}
    except (ImportError, RuntimeError, OSError) as exc:
        return {"devices": [], "stream_started": False, "error": str(exc)}


def old_link_ports():
    ports = []
    for port in (8765, 8766):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=.15):
                ports.append(port)
        except OSError:
            pass
    return ports


def validate_snapshot(response, max_age):
    from .espnow import PROTOCOL
    if not isinstance(response, dict) or response.get("protocol") != PROTOCOL:
        raise RuntimeError("不是 ACT nexarm-act-counts-v1 固件；旧 SDK 固件不能记录专家动作")
    if type(response.get("id")) is not int or response["id"] != 1:
        raise RuntimeError("ACT READ response id mismatch")
    if response.get("ok") is not True:
        raise RuntimeError("ACT READ rejected: " + str(response.get("error", "unknown")))
    if response.get("mode") != "observe":
        raise RuntimeError("控制器处于其他控制会话；本检查器不会抢占或 RELEASE")
    counts = response.get("state_counts")
    if not isinstance(counts, list) or len(counts) != 6 or any(type(x) is not int or not 0 <= x <= 4096 for x in counts):
        raise RuntimeError("state_counts must contain six integer raw counts in [0,4096]")
    age = response.get("feedback_age_ms")
    if type(age) not in (int, float) or not math.isfinite(age) or not 0 <= age <= max_age:
        raise RuntimeError("ACT feedback age missing, stale, or invalid")
    for name in ("feedback_seq", "firmware_ms"):
        if type(response.get(name)) is not int or response[name] < 0:
            raise RuntimeError("invalid " + name)
    return {key: response[key] for key in
            ("protocol", "mode", "state_counts", "feedback_age_ms", "feedback_seq", "firmware_ms")}


def read_native(port, robot, timeout=None, transport_factory=None):
    from .espnow import _SerialJSON
    from .hardware import AdvisoryLock
    resolved = str(Path(port).expanduser().resolve())
    holders = serial_holders(resolved)
    if holders:
        raise RuntimeError(f"串口已被进程占用；请先退出旧 link/串口监视器：{holders}")
    wait = robot.get("timeout_s", .5) if timeout is None else timeout
    max_age = robot.get("feedback_max_age_ms", 200)
    for value, name in ((wait, "timeout_s"), (max_age, "feedback_max_age_ms")):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(name + " must be finite and positive")
    transport = (transport_factory or _SerialJSON)(resolved, wait)
    lock = AdvisoryLock("serial:" + resolved, robot.get("lock_directory"))
    lock.acquire()
    try:
        transport.connect()
        response = transport.request({"id": 1, "client_session": secrets.token_hex(8),
                                      "cmd": "READ", "refresh": True})
        return validate_snapshot(response, max_age)
    finally:
        try:
            # A read-only observer must never RELEASE another session.
            transport.close()
        finally:
            lock.release()


def configuration_issues(config):
    issues = []
    if config.get("control_mode") != "servo_counts" or config.get("robot", {}).get("backend") != "espnow_serial":
        issues.append("本入口要求 servo_counts + espnow_serial")
    if not config.get("robot", {}).get("leader_mac"):
        issues.append("缺少实测主臂 leader_mac")
    if not config.get("calibration_id"):
        issues.append("缺少实测 calibration_id")
    if config.get("safety", {}).get("validated_on_hardware") is not True:
        issues.append("safety.validated_on_hardware 尚未完成实机验收")
    missing = [name for name in ("lower", "upper", "max_step", "max_tracking_error")
               if config.get("safety", {}).get(name) is None]
    if missing:
        issues.append("缺少六路 servo_1_count … servo_6_count 实测限制：" + ", ".join(missing))
    try:
        from .cli import _fps
        from .hardware import SafetyLimits
        _fps(config)
        if not missing:
            SafetyLimits.from_config(config)
    except (ImportError, ValueError, KeyError, TypeError) as exc:
        issues.append(str(exc))
    return issues


def inspect(config_path, port=None, timeout=None):
    report = {"host": socket.gethostname(), "python": sys.version.split()[0],
              "config": str(config_path), "motion_commands_sent": 0,
              "control_authorization_sent": False, "native_read_requested": bool(port),
              "serial_devices": serial_inventory(), "camera": camera_inventory(),
              "old_link_ports_listening": old_link_ports(), "collection_started": False,
              "hardware_validated_by_this_tool": False}
    try:
        config = json.loads(Path(config_path).expanduser().read_text())
        if not isinstance(config, dict) or any(not isinstance(config.get(k, {}), dict) for k in ("robot", "camera", "safety")):
            raise ValueError("config and robot/camera/safety must be JSON objects")
        report["configuration_issues"] = configuration_issues(config)
        report["configured_devices"] = {"port": config.get("robot", {}).get("port"),
                                         "camera_serial": config.get("camera", {}).get("serial")}
    except (OSError, ValueError, TypeError) as exc:
        report["config_error"] = str(exc)
        return report, 2
    if port:
        if report["old_link_ports_listening"]:
            report["native_bridge_error"] = "先在旧 start_robot_link 终端按 Ctrl+C，再执行显式串口 READ"
            return report, 2
        print("注意：打开 USB 串口可能复位 ESP32。固定机械臂并确认旧固件复位行为；只发送 READ。", file=sys.stderr, flush=True)
        try:
            report["native_bridge"] = read_native(port, config.get("robot", {}), timeout)
        except (OSError, RuntimeError, ValueError) as exc:
            report["native_bridge_error"] = str(exc)
            return report, 2
    return report, 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("init", "inspect"):
        child = sub.add_parser(command)
        child.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        if command == "inspect":
            child.add_argument("--port", help="explicit native READ; stop old link first; USB open may reset ESP32")
            child.add_argument("--timeout-s", type=float)
    args = parser.parse_args(argv)
    if args.command == "init":
        report, status = initialize(args.config), 0
    else:
        report, status = inspect(args.config, args.port, args.timeout_s)
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
