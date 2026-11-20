#!/usr/bin/env python3
"""Receive aligned RGB and depth frames from an Intel RealSense camera.

Keys in the display window:
  s       Save the current RGB image, raw depth and metadata.
  q / ESC Stop the program.

The program never connects to or commands the robot arm.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Optional

import cv2
import numpy as np
import pyrealsense2 as rs


@dataclass(frozen=True)
class StreamMode:
    width: int
    height: int
    fps: int

    def __str__(self) -> str:
        return f"{self.width}x{self.height}@{self.fps}fps"


def camera_info(device: rs.device) -> dict[str, str]:
    fields = {
        "name": rs.camera_info.name,
        "serial_number": rs.camera_info.serial_number,
        "firmware_version": rs.camera_info.firmware_version,
        "usb_type": rs.camera_info.usb_type_descriptor,
        "physical_port": rs.camera_info.physical_port,
    }
    return {
        key: device.get_info(info)
        for key, info in fields.items()
        if device.supports(info)
    }


def find_camera(serial: Optional[str]) -> tuple[rs.device, dict[str, str]]:
    devices = list(rs.context().query_devices())
    if serial is not None:
        devices = [
            device for device in devices
            if device.supports(rs.camera_info.serial_number)
            and device.get_info(rs.camera_info.serial_number) == serial
        ]
    if not devices:
        suffix = f" with serial number {serial}" if serial else ""
        raise RuntimeError(f"No Intel RealSense camera found{suffix}")
    device = devices[0]
    return device, camera_info(device)


def candidate_modes(requested: Optional[StreamMode], usb_type: str) -> list[StreamMode]:
    modes: list[StreamMode] = []
    if requested is not None:
        modes.append(requested)
    # USB 2.x cannot reliably carry the normal 30 fps RGB + depth pair.
    defaults = (
        [StreamMode(640, 480, 15), StreamMode(640, 480, 5)]
        if usb_type.startswith("2")
        else [StreamMode(640, 480, 30), StreamMode(640, 480, 15),
              StreamMode(640, 480, 5)]
    )
    for mode in defaults:
        if mode not in modes:
            modes.append(mode)
    return modes


def start_camera(
    serial: str,
    modes: list[StreamMode],
) -> tuple[rs.pipeline, rs.pipeline_profile, StreamMode]:
    errors: list[str] = []
    for mode in modes:
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(
            rs.stream.color, mode.width, mode.height, rs.format.bgr8, mode.fps
        )
        config.enable_stream(
            rs.stream.depth, mode.width, mode.height, rs.format.z16, mode.fps
        )
        try:
            profile = pipeline.start(config)
            return pipeline, profile, mode
        except RuntimeError as exc:
            errors.append(f"{mode}: {exc}")
            try:
                pipeline.stop()
            except RuntimeError:
                pass
    details = "\n  ".join(errors)
    raise RuntimeError(f"Could not start RGB + depth streams:\n  {details}")


def intrinsics_dict(profile: rs.video_stream_profile) -> dict:
    intrinsics = profile.get_intrinsics()
    return {
        "width": intrinsics.width,
        "height": intrinsics.height,
        "fx": intrinsics.fx,
        "fy": intrinsics.fy,
        "ppx": intrinsics.ppx,
        "ppy": intrinsics.ppy,
        "distortion_model": str(intrinsics.model),
        "coefficients": list(intrinsics.coeffs),
    }


def depth_at_center(depth_m: np.ndarray, radius: int = 2) -> float:
    """Return the median valid depth around the image centre, in metres."""
    height, width = depth_m.shape
    cx, cy = width // 2, height // 2
    patch = depth_m[
        max(0, cy - radius):min(height, cy + radius + 1),
        max(0, cx - radius):min(width, cx + radius + 1),
    ]
    valid = patch[patch > 0]
    return float(np.median(valid)) if valid.size else 0.0


def colorize_depth(depth_m: np.ndarray, max_depth_m: float) -> np.ndarray:
    clipped = np.clip(depth_m, 0.0, max_depth_m)
    depth_u8 = np.asarray(clipped * (255.0 / max_depth_m), dtype=np.uint8)
    colored = cv2.applyColorMap(depth_u8, cv2.COLORMAP_JET)
    colored[depth_m <= 0] = 0
    return colored


def save_frame(
    output_dir: Path,
    color_bgr: np.ndarray,
    depth_raw: np.ndarray,
    depth_color: np.ndarray,
    metadata: dict,
) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    frame_dir = output_dir / stamp
    frame_dir.mkdir(parents=True, exist_ok=False)

    if not cv2.imwrite(str(frame_dir / "rgb.png"), color_bgr):
        raise RuntimeError("Failed to save rgb.png")
    # This is a lossless 16-bit image. Pixel value * depth_scale = metres.
    if not cv2.imwrite(str(frame_dir / "depth_raw.png"), depth_raw):
        raise RuntimeError("Failed to save depth_raw.png")
    if not cv2.imwrite(str(frame_dir / "depth_color.png"), depth_color):
        raise RuntimeError("Failed to save depth_color.png")
    np.save(frame_dir / "depth_raw.npy", depth_raw)
    (frame_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return frame_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Display and save aligned RGB/depth frames from RealSense"
    )
    parser.add_argument("--serial", help="select a RealSense serial number")
    parser.add_argument("--width", type=int, help="requested stream width")
    parser.add_argument("--height", type=int, help="requested stream height")
    parser.add_argument("--fps", type=int, help="requested stream frame rate")
    parser.add_argument(
        "--max-depth", type=float, default=4.0,
        help="maximum distance shown in the depth colour map, metres (default: 4)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("realsense_data"),
        help="directory used by the S key (default: realsense_data)",
    )
    parser.add_argument(
        "--no-display", action="store_true",
        help="receive frames without opening OpenCV windows",
    )
    parser.add_argument(
        "--frames", type=int, default=0,
        help="stop after this many valid frames; 0 means run until Q/Ctrl+C",
    )
    parser.add_argument(
        "--save-every", type=int, default=0,
        help="automatically save every Nth frame; 0 disables automatic saving",
    )
    args = parser.parse_args()
    specified = (args.width, args.height, args.fps)
    if any(value is not None for value in specified) and not all(
        value is not None for value in specified
    ):
        parser.error("--width, --height and --fps must be supplied together")
    if args.frames < 0 or args.save_every < 0:
        parser.error("--frames and --save-every cannot be negative")
    if args.max_depth <= 0:
        parser.error("--max-depth must be positive")
    return args


def main() -> int:
    args = parse_args()
    pipeline: Optional[rs.pipeline] = None
    try:
        device, info = find_camera(args.serial)
        serial = info.get("serial_number", "")
        if not serial:
            raise RuntimeError("The RealSense camera did not report a serial number")

        print("RealSense camera:")
        for key, value in info.items():
            print(f"  {key}: {value}")
        usb_type = info.get("usb_type", "unknown")
        if usb_type.startswith("2"):
            print(
                "Warning: camera is using USB 2.x; starting with a low-bandwidth "
                "RGB + depth profile.",
                file=sys.stderr,
            )

        requested = None
        if args.width is not None:
            requested = StreamMode(args.width, args.height, args.fps)
        pipeline, profile, mode = start_camera(
            serial, candidate_modes(requested, usb_type)
        )
        print(f"Active RGB/depth mode: {mode}")

        depth_sensor = profile.get_device().first_depth_sensor()
        depth_scale = float(depth_sensor.get_depth_scale())
        color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
        depth_profile = profile.get_stream(rs.stream.depth).as_video_stream_profile()
        color_intrinsics = color_profile.get_intrinsics()
        base_metadata = {
            "camera": info,
            "stream_mode": {
                "width": mode.width,
                "height": mode.height,
                "fps": mode.fps,
            },
            "depth_scale_metres_per_unit": depth_scale,
            "color_intrinsics": intrinsics_dict(color_profile),
            "depth_intrinsics_before_alignment": intrinsics_dict(depth_profile),
            "depth_aligned_to": "color",
        }
        align = rs.align(rs.stream.color)

        print("Controls: S=save RGB/depth, Q or ESC=quit, Ctrl+C=quit")
        frame_count = 0
        last_report = time.monotonic()
        while args.frames == 0 or frame_count < args.frames:
            frames = pipeline.wait_for_frames(5000)
            aligned = align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            color_bgr = np.asanyarray(color_frame.get_data()).copy()
            depth_raw = np.asanyarray(depth_frame.get_data()).copy()
            depth_m = depth_raw.astype(np.float32) * depth_scale
            center_m = depth_at_center(depth_m)
            depth_color = colorize_depth(depth_m, args.max_depth)
            frame_count += 1

            height, width = color_bgr.shape[:2]
            center_pixel = [width // 2, height // 2]
            center_point = None
            if center_m > 0:
                xyz = rs.rs2_deproject_pixel_to_point(
                    color_intrinsics, center_pixel, center_m
                )
                center_point = {
                    "x_right": float(xyz[0]),
                    "y_down": float(xyz[1]),
                    "z_forward": float(xyz[2]),
                }

            metadata = {
                **base_metadata,
                "saved_at": datetime.now().astimezone().isoformat(),
                "frame_number": int(color_frame.get_frame_number()),
                "camera_timestamp_ms": float(color_frame.get_timestamp()),
                "center_pixel": center_pixel,
                "center_depth_metres": center_m,
                "center_point_camera_metres": center_point,
                "rgb_shape": list(color_bgr.shape),
                "depth_shape": list(depth_raw.shape),
                "depth_dtype": str(depth_raw.dtype),
            }

            now = time.monotonic()
            if now - last_report >= 1.0:
                value = f"{center_m:.3f} m" if center_m > 0 else "no valid depth"
                print(f"frame={frame_count}, centre depth={value}")
                last_report = now

            save_requested = args.save_every > 0 and frame_count % args.save_every == 0
            key = -1
            if not args.no_display:
                display_color = color_bgr.copy()
                cv2.drawMarker(
                    display_color, tuple(center_pixel), (0, 255, 0),
                    cv2.MARKER_CROSS, 24, 2,
                )
                label = (
                    f"centre: {center_m:.3f} m"
                    if center_m > 0 else "centre: no depth"
                )
                cv2.putText(
                    display_color, label, (15, 32), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (0, 255, 0), 2, cv2.LINE_AA,
                )
                cv2.imshow("RealSense RGB", display_color)
                cv2.imshow("RealSense depth aligned to RGB", depth_color)
                key = cv2.waitKey(1) & 0xFF
                save_requested = save_requested or key in (ord("s"), ord("S"))

            if save_requested:
                saved = save_frame(
                    args.output_dir, color_bgr, depth_raw, depth_color, metadata
                )
                print(f"Saved frame: {saved}")
            if key in (ord("q"), ord("Q"), 27):
                break
        return 0
    except KeyboardInterrupt:
        print("\nStopped by user.")
        return 130
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"RealSense error: {exc}", file=sys.stderr)
        return 1
    finally:
        if pipeline is not None:
            try:
                pipeline.stop()
            except RuntimeError:
                pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
