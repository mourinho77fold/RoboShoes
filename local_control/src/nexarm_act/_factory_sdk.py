"""Small, dependency-free PC SDK for the NexArm USB protocol.

The NexArm controller speaks the binary protocol described in
``3. 运动控制教程(2).pdf``.  This module intentionally uses only Python's
standard library, so it can be used on a clean Ubuntu installation.

No motion command is sent when this module is imported or when ``NexArm`` is
constructed.  ``move_pose`` is the only method here that can make the arm
move.
"""

from __future__ import annotations

from dataclasses import dataclass
import glob
import math
import os
import select
import struct
import termios
import time
from typing import Optional, Tuple


DEFAULT_BAUDRATE = 1_000_000
DEFAULT_TIMEOUT = 1.0
DEFAULT_POSITION_TOLERANCE_MM = 5.0
DEFAULT_ANGLE_TOLERANCE_DEG = 2.0
DEFAULT_REQUEST_RETRIES = 2

FRAME_HEADER = b"\xff\xff"
SYSTEM_ID = 0xFF

CMD_FIRMWARE_VERSION_CHECK = 1
CMD_CHECK_BAT_LEVEL_CHECK = 2
CMD_FKINE_RESULT_GET = 6
CMD_IKINE_RESULT_GET = 7
CMD_COORDINATE_SET = 8
CMD_GET_CUR_COORDS = 11
CMD_ARM_MOVE_INC = 50

DEFAULT_POSE = (200.0, 0.0, 200.0, 0.0, 0.0, 0.0)


class NexArmError(RuntimeError):
    """Base class for SDK errors."""


class NexArmConnectionError(NexArmError):
    """The serial device cannot be opened or used."""


class NexArmTimeout(NexArmError):
    """The controller did not return the requested response in time."""


class NexArmProtocolError(NexArmError):
    """A malformed or unsupported NexArm frame was received."""


class NexArmIKError(NexArmError):
    """The controller did not return a valid inverse-kinematics solution."""


@dataclass(frozen=True)
class Pose:
    """End-effector pose returned by NexArm.

    ``x``, ``y`` and ``z`` are millimetres.  ``pitch``, ``roll`` and ``claw``
    are degrees.  The controller encodes pitch on the wire in tenths of a
    degree; the SDK exposes normal degree values.
    """

    x: float
    y: float
    z: float
    pitch: float
    roll: float
    claw: float

    def as_dict(self) -> dict:
        return {
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "pitch": self.pitch,
            "roll": self.roll,
            "claw": self.claw,
        }


@dataclass(frozen=True)
class IKResult:
    """Result of a calculate-only inverse-kinematics request."""

    pose: Pose
    servo_positions: Tuple[int, int, int, int, int, int]

    def as_dict(self) -> dict:
        result = self.pose.as_dict()
        result["servo_positions"] = list(self.servo_positions)
        return result


class FKResult(IKResult):
    """Calculate-only FK pose and equivalent servo counts; not current feedback."""


@dataclass(frozen=True)
class ControllerFeedback:
    """Pose and optional raw servo counts from ONE command-11 response.

    Servo counts are not calibrated joint angles. This packet alone does not
    establish encoder accuracy, acquisition time, or a full mounting-link pose.
    """

    pose: Pose
    servo_positions: Optional[Tuple[int, int, int, int, int, int]]
    response_id: int
    raw_args_hex: str

    def as_dict(self) -> dict:
        return {
            "pose": self.pose.as_dict(),
            "servo_positions": (None if self.servo_positions is None
                                else list(self.servo_positions)),
            "servo_units": "raw_counts",
            "command": CMD_GET_CUR_COORDS,
            "response_id": self.response_id,
            "raw_args_hex": self.raw_args_hex,
        }


@dataclass(frozen=True)
class FirmwareVersion:
    esp32: Tuple[int, int, int]
    at32: Tuple[int, int, int]

    def as_dict(self) -> dict:
        return {"esp32": ".".join(map(str, self.esp32)),
                "at32": ".".join(map(str, self.at32))}


@dataclass(frozen=True)
class _Frame:
    device_id: int
    command: int
    args: bytes


def _checksum(device_id: int, length: int, command: int,
              args: bytes) -> int:
    return (~(device_id + length + command + sum(args))) & 0xFF


def _pack_i16(value: float, *, scale: float = 1.0) -> bytes:
    integer = int(round(value * scale))
    if not -32768 <= integer <= 32767:
        raise ValueError(f"int16 value out of range: {value}")
    return struct.pack("<h", integer)


def _pack_u16(value: int) -> bytes:
    if not 0 <= int(value) <= 65535:
        raise ValueError(f"uint16 value out of range: {value}")
    return struct.pack("<H", int(value))


def _unpack_i16_pair(data: bytes, index: int) -> int:
    return struct.unpack_from("<h", data, index)[0]


def _decode_pose(args: bytes) -> Pose:
    if len(args) < 12:
        raise NexArmProtocolError(
            f"pose response has {len(args)} argument bytes; expected >= 12"
        )
    return Pose(
        x=float(_unpack_i16_pair(args, 0)),
        y=float(_unpack_i16_pair(args, 2)),
        z=float(_unpack_i16_pair(args, 4)),
        pitch=_unpack_i16_pair(args, 6) / 10.0,
        roll=float(_unpack_i16_pair(args, 8)),
        claw=float(_unpack_i16_pair(args, 10)),
    )


def _decode_servo_positions(args: bytes) -> Tuple[int, ...]:
    if len(args) < 24:
        raise NexArmProtocolError(
            f"response has {len(args)} argument bytes; expected >= 24"
        )
    return tuple(_unpack_i16_pair(args, 12 + 2 * i) for i in range(6))


class NexArm:
    """A small synchronous NexArm client.

    Parameters
    ----------
    port:
        Serial device.  If omitted, the stable CH340 ``/dev/serial/by-id``
        path is preferred, followed by ``/dev/ttyUSB*``.
    timeout:
        Default response timeout in seconds.
    baudrate:
        NexArm's PC protocol baud rate.  The supplied firmware uses 1 Mbps.
    """

    def __init__(self, port: Optional[str] = None,
                 timeout: float = DEFAULT_TIMEOUT,
                 baudrate: int = DEFAULT_BAUDRATE):
        self.port = port or self._find_port()
        self.timeout = float(timeout)
        self.baudrate = int(baudrate)
        self._fd: Optional[int] = None
        self._rx_buffer = bytearray()

    @staticmethod
    def _find_port() -> str:
        stable = sorted(glob.glob("/dev/serial/by-id/*"))
        if stable:
            return stable[0]
        usb = sorted(glob.glob("/dev/ttyUSB*"))
        if usb:
            return usb[0]
        acm = sorted(glob.glob("/dev/ttyACM*"))
        if acm:
            return acm[0]
        raise NexArmConnectionError(
            "No serial device found. Connect NexArm and pass port='...'."
        )

    @property
    def connected(self) -> bool:
        return self._fd is not None

    def connect(self) -> "NexArm":
        if self.connected:
            return self
        try:
            fd = os.open(self.port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            self._configure_serial(fd)
            self._fd = fd
            self._rx_buffer.clear()
            # Opening an ESP32 USB-UART can produce boot/debug text.  It is
            # not part of the binary protocol; discard only currently queued
            # bytes, never transmit anything here.
            termios.tcflush(fd, termios.TCIFLUSH)
            # Some CH340/ESP32 combinations toggle reset when the port is
            # opened.  Give the controller time to finish its boot sequence
            # before the first request is sent.
            time.sleep(0.15)
            termios.tcflush(fd, termios.TCIFLUSH)
            return self
        except OSError as exc:
            try:
                os.close(locals().get("fd", -1))
            except OSError:
                pass
            raise NexArmConnectionError(
                f"Cannot open {self.port}: {exc}"
            ) from exc

    def _configure_serial(self, fd: int) -> None:
        attrs = termios.tcgetattr(fd)
        attrs[0] = 0  # iflag: raw input
        attrs[1] = 0  # oflag
        attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        attrs[3] = 0  # lflag: raw mode
        speed = getattr(termios, f"B{self.baudrate}", None)
        if speed is None:
            raise NexArmConnectionError(
                f"Unsupported local baud rate: {self.baudrate}"
            )
        attrs[4] = speed
        attrs[5] = speed
        attrs[6][termios.VMIN] = 0
        attrs[6][termios.VTIME] = 0
        termios.tcsetattr(fd, termios.TCSANOW, attrs)

    def close(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            finally:
                self._fd = None
                self._rx_buffer.clear()

    def __enter__(self) -> "NexArm":
        return self.connect()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def _require_connection(self) -> int:
        if self._fd is None:
            self.connect()
        assert self._fd is not None
        return self._fd

    def _send(self, command: int, args: bytes = b"") -> None:
        if not 0 <= command <= 255:
            raise ValueError(f"command out of range: {command}")
        if len(args) > 248:
            raise ValueError("too many command argument bytes")
        length = 2 + len(args)  # command + arguments + checksum
        frame = (FRAME_HEADER + bytes((SYSTEM_ID, length, command)) + args +
                 bytes((_checksum(SYSTEM_ID, length, command, args),)))
        fd = self._require_connection()
        try:
            self._rx_buffer.clear()
            termios.tcflush(fd, termios.TCIFLUSH)
            view = memoryview(frame)
            while view:
                written = os.write(fd, view)
                view = view[written:]
            termios.tcdrain(fd)
        except OSError as exc:
            raise NexArmConnectionError(f"Write to {self.port} failed: {exc}") from exc

    def _read_available(self, deadline: float) -> None:
        fd = self._require_connection()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        ready, _, _ = select.select([fd], [], [], min(remaining, 0.05))
        if not ready:
            return
        try:
            data = os.read(fd, 4096)
        except BlockingIOError:
            return
        except OSError as exc:
            raise NexArmConnectionError(f"Read from {self.port} failed: {exc}") from exc
        if data:
            self._rx_buffer.extend(data)

    def _next_frame(self) -> Optional[_Frame]:
        """Extract one valid binary frame, ignoring interleaved debug text."""
        while True:
            start = self._rx_buffer.find(FRAME_HEADER)
            if start < 0:
                # Keep a possible first 0xff for a header split across reads.
                if self._rx_buffer[-1:] == b"\xff":
                    self._rx_buffer[:] = b"\xff"
                else:
                    self._rx_buffer.clear()
                return None
            if start:
                del self._rx_buffer[:start]
            if len(self._rx_buffer) < 4:
                return None
            length = self._rx_buffer[3]
            if length < 2 or length > 250:
                del self._rx_buffer[0]
                continue
            total = 4 + length
            if len(self._rx_buffer) < total:
                return None
            raw = bytes(self._rx_buffer[:total])
            del self._rx_buffer[:total]
            device_id, command = raw[2], raw[4]
            args = raw[5:3 + length]
            received_check = raw[3 + length]
            expected_check = _checksum(device_id, length, command, args)
            if received_check != expected_check:
                # Resynchronise at the next byte; debug output and periodic
                # frames can otherwise make a single bad byte sticky.
                continue
            return _Frame(device_id, command, args)

    def _request(self, command: int, args: bytes = b"",
                 *, timeout: Optional[float] = None,
                 retries: int = DEFAULT_REQUEST_RETRIES) -> _Frame:
        request_timeout = self.timeout if timeout is None else timeout
        for attempt in range(retries + 1):
            self._send(command, args)
            deadline = time.monotonic() + request_timeout
            while time.monotonic() < deadline:
                frame = self._next_frame()
                if frame is not None:
                    if frame.command == command:
                        return frame
                    continue  # ignore asynchronous status/diagnostic frames
                self._read_available(deadline)
            if attempt < retries:
                time.sleep(0.05)
        attempts = retries + 1
        raise NexArmTimeout(
            f"Timed out waiting for command 0x{command:02X} response "
            f"after {attempts} attempts"
        )

    def get_pose(self) -> Pose:
        """Read the current end-effector pose from the controller."""
        frame = self._request(CMD_GET_CUR_COORDS)
        return _decode_pose(frame.args)

    def get_feedback(self) -> ControllerFeedback:
        """Read pose plus available servo counts, without any motion command.

        The tutorial pp.25/28 and the supplied C++ parser place six servo
        values after the 12 pose bytes. Older pose-only replies remain usable
        with servo_positions=None; a partially returned servo block is an error.
        """
        frame = self._request(CMD_GET_CUR_COORDS)
        pose = _decode_pose(frame.args)
        if 12 < len(frame.args) < 24:
            raise NexArmProtocolError("feedback response contains a partial servo block")
        servos = _decode_servo_positions(frame.args) if len(frame.args) >= 24 else None
        return ControllerFeedback(pose, servos, frame.device_id, frame.args.hex())

    def get_battery(self) -> float:
        """Read battery voltage in volts."""
        frame = self._request(CMD_CHECK_BAT_LEVEL_CHECK)
        if len(frame.args) < 2:
            raise NexArmProtocolError("battery response has fewer than 2 bytes")
        millivolts = struct.unpack_from("<H", frame.args, 0)[0]
        return millivolts / 1000.0

    def get_firmware_version(self) -> FirmwareVersion:
        """Read ESP32 and AT32 firmware versions."""
        frame = self._request(CMD_FIRMWARE_VERSION_CHECK)
        if len(frame.args) < 6:
            raise NexArmProtocolError("firmware response has fewer than 6 bytes")
        return FirmwareVersion(
            tuple(frame.args[0:3]), tuple(frame.args[3:6])
        )

    @staticmethod
    def _pose_args(x: float, y: float, z: float, pitch: float,
                   roll: float, claw: float, duration_ms: int) -> bytes:
        return b"".join((
            _pack_i16(pitch, scale=10.0),
            _pack_i16(x),
            _pack_i16(y),
            _pack_i16(z),
            _pack_i16(roll),
            _pack_i16(claw),
            _pack_u16(duration_ms),
        ))

    @staticmethod
    def _validate_pose(x: float, y: float, z: float, pitch: float,
                       roll: float, claw: float, duration_ms: int,
                       *, allow_out_of_bounds: bool) -> None:
        values = (x, y, z, pitch, roll, claw)
        if not all(isinstance(v, (int, float)) for v in values):
            raise ValueError("pose values must be numbers")
        if not allow_out_of_bounds:
            # Conservative limits from Robot_Arm.h.  These are SDK-side
            # guards; the lower controller may have tighter mechanical limits.
            if not 100 <= x <= 400:
                raise ValueError("x must be in [100, 400] mm by default")
            if not -450 <= y <= 450:
                raise ValueError("y must be in [-450, 450] mm by default")
            if not 20 <= z <= 500:
                raise ValueError("z must be in [20, 500] mm by default")
        if not 20 <= int(duration_ms) <= 65535:
            raise ValueError("duration_ms must be in [20, 65535]")

    def solve_ik(self, x: float, y: float, z: float,
                 pitch: float = 0.0, roll: float = 0.0,
                 claw: float = 0.0, duration_ms: int = 1000,
                 *, allow_out_of_bounds: bool = False) -> IKResult:
        """Calculate IK without moving the arm.

        The response includes the normalised pose and six target servo
        positions.  ``duration_ms`` is carried in the protocol payload for
        compatibility with the controller but does not cause motion.
        """
        self._validate_pose(x, y, z, pitch, roll, claw, duration_ms,
                            allow_out_of_bounds=allow_out_of_bounds)
        args = self._pose_args(x, y, z, pitch, roll, claw, duration_ms)
        frame = self._request(CMD_IKINE_RESULT_GET, args)
        result = IKResult(
            _decode_pose(frame.args),
            _decode_servo_positions(frame.args),
        )
        self._validate_ik_result(
            result, x=x, y=y, z=z, pitch=pitch, roll=roll, claw=claw
        )
        return result

    def solve_fk(self, j1: float, j2: float, j3: float, j4: float,
                 roll: float = 0.0, claw: float = 0.0) -> FKResult:
        """Calculate FK only (tutorial pp.24/27); never command the result.

        Inputs are the four geometric joint angles used by request_fk_calc
        in Robot_Arm.cpp, in degrees. The first four wire fields use 0.1 deg.
        Returned servo counts describe these inputs, not measured joint values.
        """
        values = (j1, j2, j3, j4, roll, claw)
        if any(isinstance(v, bool) or not isinstance(v, (float, int))
               or not math.isfinite(v) for v in values):
            raise ValueError("FK inputs must be finite numbers")
        args = b"".join(_pack_i16(v, scale=10.0) for v in values[:4])
        args += _pack_i16(roll) + _pack_i16(claw)
        frame = self._request(CMD_FKINE_RESULT_GET, args)
        return FKResult(_decode_pose(frame.args), _decode_servo_positions(frame.args))

    @staticmethod
    def _validate_ik_result(result: IKResult, *, x: float, y: float,
                            z: float, pitch: float, roll: float,
                            claw: float) -> None:
        servos = result.servo_positions
        if len(servos) != 6:
            raise NexArmIKError(
                f"IK response contains {len(servos)} servo values; expected 6"
            )
        if all(value == 0 for value in servos):
            raise NexArmIKError(
                "IK has no valid solution: controller returned six zero servo "
                "positions. This pose will not be sent to the arm."
            )
        invalid_servos = [value for value in servos if not 0 <= value <= 4096]
        if invalid_servos:
            raise NexArmIKError(
                f"IK returned servo positions outside [0, 4096]: {invalid_servos}"
            )

        pose = result.pose
        position_errors = (
            abs(pose.x - x), abs(pose.y - y), abs(pose.z - z)
        )
        angle_errors = (
            abs(pose.pitch - pitch), abs(pose.roll - roll),
            abs(pose.claw - claw),
        )
        if max(position_errors) > 2.0 or max(angle_errors) > 1.0:
            raise NexArmIKError(
                "IK response does not match the requested pose: "
                f"returned={pose.as_dict()}, "
                f"position_errors_mm={tuple(round(v, 3) for v in position_errors)}, "
                f"angle_errors_deg={tuple(round(v, 3) for v in angle_errors)}"
            )

    def move_pose(self, x: float, y: float, z: float,
                  pitch: float = 0.0, roll: float = 0.0,
                  claw: float = 0.0, duration_ms: int = 1000,
                  *, allow_out_of_bounds: bool = False,
                  wait: bool = False, wait_timeout: Optional[float] = None,
                  position_tolerance_mm: float = DEFAULT_POSITION_TOLERANCE_MM,
                  angle_tolerance_deg: float = DEFAULT_ANGLE_TOLERANCE_DEG,
                  stable_samples: int = 3) -> Optional[Pose]:
        """Command a pose.  This is the SDK's only motion method.

        By default the method returns after the command is accepted by the
        serial link.  With ``wait=True`` it polls feedback until the reported
        pose is within the supplied tolerances and returns the final pose.
        The controller has no explicit motion-complete ACK, so feedback
        polling is the available completion check.
        """
        # Coordinate box limits are insufficient: reachability also depends
        # on pitch and joint limits.  Never issue physical motion unless the
        # controller has returned a valid IK solution for this exact target.
        self.solve_ik(
            x, y, z, pitch, roll, claw, duration_ms,
            allow_out_of_bounds=allow_out_of_bounds,
        )
        if position_tolerance_mm <= 0 or angle_tolerance_deg <= 0:
            raise ValueError("completion tolerances must be positive")
        if stable_samples < 1:
            raise ValueError("stable_samples must be >= 1")
        args = self._pose_args(x, y, z, pitch, roll, claw, duration_ms)
        self._send(CMD_COORDINATE_SET, args)
        if not wait:
            return None

        timeout = wait_timeout if wait_timeout is not None else max(
            8.0, float(duration_ms) / 1000.0 + 5.0
        )
        sent_at = time.monotonic()
        not_before = sent_at + duration_ms / 1000.0
        deadline = sent_at + timeout
        consecutive_matches = 0
        last_pose: Optional[Pose] = None
        while time.monotonic() < deadline:
            pose = self.get_pose()
            last_pose = pose
            errors = self._pose_errors(
                pose, x=x, y=y, z=z, pitch=pitch, roll=roll, claw=claw
            )
            matched = (
                time.monotonic() >= not_before and
                max(errors["position_mm"]) <= position_tolerance_mm and
                max(errors["angle_deg"]) <= angle_tolerance_deg
            )
            consecutive_matches = consecutive_matches + 1 if matched else 0
            if consecutive_matches >= stable_samples:
                return pose
            time.sleep(0.1)

        if last_pose is None:
            raise NexArmTimeout(
                "No pose feedback was received while waiting for the target"
            )
        errors = self._pose_errors(
            last_pose, x=x, y=y, z=z, pitch=pitch, roll=roll, claw=claw
        )
        raise NexArmTimeout(
            "Pose did not reach the requested target within "
            f"{timeout:.1f}s; last_pose={last_pose.as_dict()}, "
            f"position_errors_mm={errors['position_mm']}, "
            f"angle_errors_deg={errors['angle_deg']}, "
            f"tolerances=({position_tolerance_mm} mm, "
            f"{angle_tolerance_deg} deg)"
        )

    @staticmethod
    def _pose_errors(pose: Pose, *, x: float, y: float, z: float,
                     pitch: float, roll: float, claw: float) -> dict:
        return {
            "position_mm": (
                round(abs(pose.x - x), 3),
                round(abs(pose.y - y), 3),
                round(abs(pose.z - z), 3),
            ),
            "angle_deg": (
                round(abs(pose.pitch - pitch), 3),
                round(abs(pose.roll - roll), 3),
                round(abs(pose.claw - claw), 3),
            ),
        }

    def soft_stop(self, duration_ms: int = 20) -> Pose:
        """Best-effort stop by commanding the measured pose immediately.

        The supplied PC protocol does not document a dedicated arm emergency
        stop command.  This method reads the current pose and interrupts the
        active coordinate trajectory with a very short move to that pose.  It
        is useful for the interactive CLI, but it is *not* a safety-rated
        emergency stop; keep the physical power switch accessible.
        """
        if not 1 <= int(duration_ms) <= 65535:
            raise ValueError("duration_ms must be in [1, 65535]")
        current = self.get_pose()
        args = self._pose_args(
            current.x,
            current.y,
            current.z,
            current.pitch,
            current.roll,
            current.claw,
            int(duration_ms),
        )
        self._send(CMD_COORDINATE_SET, args)
        return current

    def reset_default(self, duration_ms: int = 2500,
                      *, wait: bool = True) -> Optional[Pose]:
        """Move to the documented/default demonstration pose."""
        return self.move_pose(
            *DEFAULT_POSE,
            duration_ms=duration_ms,
            wait=wait,
        )


__all__ = [
    "FirmwareVersion",
    "IKResult",
    "NexArm",
    "NexArmConnectionError",
    "NexArmError",
    "NexArmIKError",
    "NexArmProtocolError",
    "NexArmTimeout",
    "Pose",
    "DEFAULT_POSE",
]
