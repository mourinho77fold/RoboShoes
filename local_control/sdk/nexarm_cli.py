#!/usr/bin/env python3
"""Interactive terminal controller for NexArm.

The CLI never moves the arm at startup. Every move and reset command
first calculates IK and asks for an explicit confirmation. Commands and
feedback are recorded as JSON Lines so a session can be reviewed later.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any, Optional

from nexarm_sdk import (
    DEFAULT_POSE,
    IKResult,
    NexArm,
    NexArmError,
    NexArmIKError,
    Pose,
)
from nexarm_remote import NexArmRemote


DEFAULT_DURATION_MS = 3000


class SessionLog:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", encoding="utf-8")

    def write(self, event: str, **fields: Any) -> None:
        record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **{key: self._serialise(value) for key, value in fields.items()},
        }
        self._file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._file.flush()

    @staticmethod
    def _serialise(value: Any) -> Any:
        if is_dataclass(value):
            return asdict(value)
        if isinstance(value, Path):
            return str(value)
        return value

    def close(self) -> None:
        self._file.close()


def _default_log_path() -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path("nexarm_logs") / f"session-{stamp}.jsonl"


def _print_help() -> None:
    print(
        """可用命令：
  pose
      读取并记录当前末端位姿
  battery
      读取电池电压
  version
      读取 ESP32/AT32 固件版本
  ik X Y Z PITCH ROLL [CLAW]
      只计算逆运动学，不运动
  move X Y Z PITCH ROLL [CLAW] [DURATION_MS]
      计算 IK，确认后移动到目标位姿
  reset
      确认后移动到默认位姿 (200, 0, 200, 0, 0, 0)
  stop
      发送“软停止”：保持当前反馈位姿，不是安全级急停
  help
      显示帮助
  quit / exit
      软停止后退出程序

坐标单位：x/y/z 为 mm，其余角度为度。输入 move 或 reset 后必须输入
大写 MOVE 或 RESET 才会执行实体运动。"""
    )


def _pose_text(pose: Pose) -> str:
    return (
        f"x={pose.x:.1f}, y={pose.y:.1f}, z={pose.z:.1f}, "
        f"pitch={pose.pitch:.1f}, roll={pose.roll:.1f}, claw={pose.claw:.1f}"
    )


def _print_ik(result: IKResult) -> None:
    print("IK 位姿:", _pose_text(result.pose))
    print("舵机目标:", list(result.servo_positions))


def _number(parts: list[str], index: int, name: str, default: Optional[float] = None) -> float:
    if index >= len(parts):
        if default is not None:
            return default
        raise ValueError(f"缺少参数 {name}")
    try:
        return float(parts[index])
    except ValueError as exc:
        raise ValueError(f"参数 {name} 不是数字: {parts[index]}") from exc


def _integer(parts: list[str], index: int, name: str, default: Optional[int] = None) -> int:
    if index >= len(parts):
        if default is not None:
            return default
        raise ValueError(f"缺少参数 {name}")
    try:
        return int(parts[index])
    except ValueError as exc:
        raise ValueError(f"参数 {name} 不是整数: {parts[index]}") from exc


def _read_pose(arm: NexArm, log: SessionLog) -> Pose:
    pose = arm.get_pose()
    print("当前位姿:", _pose_text(pose))
    log.write("pose", pose=pose)
    return pose


def _read_ik(arm: NexArm, log: SessionLog, values: tuple[float, ...]) -> IKResult:
    result = arm.solve_ik(*values)
    _print_ik(result)
    log.write("ik", request={
        "x": values[0], "y": values[1], "z": values[2],
        "pitch": values[3], "roll": values[4], "claw": values[5],
    }, result=result)
    return result


def _confirm(token: str) -> bool:
    answer = input(f"确认实体机械臂执行吗？请输入 {token}: ").strip()
    return answer == token


def run_cli(arm: NexArm | NexArmRemote, log: SessionLog) -> None:
    print("NexArm 交互控制程序已连接。")
    print(f"日志文件: {log.path}")
    print("启动时不会移动机械臂。输入 help 查看命令。")
    _read_pose(arm, log)
    battery = arm.get_battery()
    print(f"电池电压: {battery:.3f} V")
    log.write("battery", volts=battery)

    while True:
        try:
            line = input("nexarm> ").strip()
        except EOFError:
            line = "quit"
        if not line:
            continue
        parts = line.split()
        command = parts[0].lower()

        try:
            if command in ("help", "?"):
                _print_help()
                log.write("help")
                continue

            if command == "pose":
                _read_pose(arm, log)
                continue

            if command == "battery":
                battery = arm.get_battery()
                print(f"电池电压: {battery:.3f} V")
                log.write("battery", volts=battery)
                continue

            if command == "version":
                version = arm.get_firmware_version()
                print("固件:", version.as_dict())
                log.write("version", version=version)
                continue

            if command == "ik":
                if len(parts) not in (6, 7):
                    raise ValueError("用法: ik X Y Z PITCH ROLL [CLAW]")
                values = (
                    _number(parts, 1, "x"), _number(parts, 2, "y"),
                    _number(parts, 3, "z"), _number(parts, 4, "pitch"),
                    _number(parts, 5, "roll"), _number(parts, 6, "claw", 0.0),
                )
                _read_ik(arm, log, values)
                continue

            if command == "move":
                if len(parts) not in (6, 7, 8):
                    raise ValueError(
                        "用法: move X Y Z PITCH ROLL [CLAW] [DURATION_MS]"
                    )
                values = (
                    _number(parts, 1, "x"), _number(parts, 2, "y"),
                    _number(parts, 3, "z"), _number(parts, 4, "pitch"),
                    _number(parts, 5, "roll"), _number(parts, 6, "claw", 0.0),
                )
                duration = _integer(parts, 7, "duration_ms", DEFAULT_DURATION_MS)
                result = _read_ik(arm, log, values)
                if not _confirm("MOVE"):
                    print("已取消运动。")
                    log.write("move_cancelled", request=values, duration_ms=duration)
                    continue
                final_pose = arm.move_pose(
                    *values, duration_ms=duration, wait=True
                )
                print("运动完成:", _pose_text(final_pose))
                log.write(
                    "move", request=values, duration_ms=duration,
                    ik=result, final_pose=final_pose,
                )
                continue

            if command == "reset":
                print("默认位姿:", DEFAULT_POSE)
                result = _read_ik(arm, log, DEFAULT_POSE)
                if not _confirm("RESET"):
                    print("已取消复位。")
                    log.write("reset_cancelled")
                    continue
                final_pose = arm.reset_default(
                    duration_ms=DEFAULT_DURATION_MS, wait=True
                )
                print("复位完成:", _pose_text(final_pose))
                log.write(
                    "reset", target=DEFAULT_POSE, ik=result,
                    final_pose=final_pose,
                )
                continue

            if command == "stop":
                pose = arm.soft_stop()
                print("已发送软停止，保持位姿:", _pose_text(pose))
                print("注意：这不是安全级急停；危险情况请使用实体电源/急停装置。")
                log.write("soft_stop", pose=pose)
                continue

            if command in ("quit", "exit"):
                print("退出前发送软停止请求……")
                try:
                    pose = arm.soft_stop()
                    log.write("soft_stop_on_exit", pose=pose)
                except NexArmError as exc:
                    print(f"退出前软停止失败: {exc}", file=sys.stderr)
                    log.write("soft_stop_on_exit_error", error=str(exc))
                log.write("session_exit")
                return

            print("未知命令，输入 help 查看帮助。")
            log.write("unknown_command", input=line)
        except NexArmIKError as exc:
            print(f"IK 无有效解，已禁止运动: {exc}", file=sys.stderr)
            log.write("ik_error", command=line, error=str(exc))
        except (ValueError, NexArmError) as exc:
            print(f"操作失败: {exc}", file=sys.stderr)
            log.write("error", command=line, error=str(exc))


def main() -> int:
    parser = argparse.ArgumentParser(description="NexArm interactive terminal controller")
    connection = parser.add_mutually_exclusive_group()
    connection.add_argument(
        "--port", help="local serial port, e.g. /dev/ttyUSB0"
    )
    connection.add_argument(
        "--url",
        help="remote bridge URL, e.g. http://127.0.0.1:8765",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("NEXARM_TOKEN"),
        help="remote bridge bearer token (or NEXARM_TOKEN)",
    )
    parser.add_argument("--timeout", type=float, default=1.0)
    parser.add_argument("--log", type=Path, help="JSONL log path")
    args = parser.parse_args()

    if args.url and not args.token:
        parser.error("--url requires --token or NEXARM_TOKEN")

    log = SessionLog(args.log or _default_log_path())
    if args.url:
        # Remote calls include a potentially long-running wait-for-feedback
        # operation.  Keep the historical one-second serial timeout for local
        # mode while giving the HTTP client enough time for a normal move.
        arm: NexArm | NexArmRemote = NexArmRemote(
            base_url=args.url,
            token=args.token,
            timeout=max(10.0, args.timeout),
        )
        # Never include the bearer token in session logs.
        log.write("session_start", url=args.url, timeout=max(10.0, args.timeout))
    else:
        arm = NexArm(port=args.port, timeout=args.timeout)
        log.write("session_start", port=arm.port, timeout=args.timeout)
    try:
        arm.connect()
        run_cli(arm, log)
        return 0
    except KeyboardInterrupt:
        print("\n检测到 Ctrl+C，尝试发送软停止……")
        try:
            pose = arm.soft_stop()
            print("软停止请求已发送:", _pose_text(pose))
            log.write("soft_stop_keyboard_interrupt", pose=pose)
        except NexArmError as exc:
            print(f"软停止失败: {exc}", file=sys.stderr)
            log.write("soft_stop_keyboard_interrupt_error", error=str(exc))
        return 130
    except NexArmError as exc:
        print(f"连接/通信失败: {exc}", file=sys.stderr)
        log.write("fatal_error", error=str(exc))
        return 1
    finally:
        arm.close()
        log.write("session_closed")
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
