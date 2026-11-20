"""Exercise the HTTP boundary and the real SDK without physical hardware."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
import pty
import select
import struct
import threading
import time
import unittest
from unittest import mock
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from nexarm_bridge import ArmService, make_server
from nexarm_remote import NexArmRemote, NexArmRemoteError
from nexarm_sdk import (
    ControllerFeedback, FirmwareVersion, IKResult, NexArmConnectionError, NexArmError,
    NexArmIKError, NexArmProtocolError, NexArmTimeout, Pose,
)


TOKEN = "test-token"
INITIAL_POSE = Pose(200, 0, 200, 0, 0, 0)


@contextmanager
def running_bridge(service):
    server = make_server("127.0.0.1", 0, TOKEN, service)
    thread = threading.Thread(
        target=lambda: server.serve_forever(poll_interval=0.01), daemon=True,
    )
    thread.start()
    host, port = server.server_address
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        service.close()
        thread.join(timeout=2)


def request_json(base_url, path, body=None, *, token=TOKEN, raw=None):
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    data = raw if raw is not None else (
        None if body is None else json.dumps(body).encode("utf-8")
    )
    request = Request(
        base_url + path, data=data, headers=headers,
        method="GET" if data is None else "POST",
    )
    try:
        response = build_opener(ProxyHandler({})).open(request, timeout=5)
    except HTTPError as exc:
        response = exc
    with response:
        return response.code, json.loads(response.read().decode("utf-8"))


class FakeArm:
    port = "/dev/fake"

    def __init__(self, *, error=None, delay=0, update_on_move=True, **_kwargs):
        self.connected = False
        self.pose = INITIAL_POSE
        self.error = error
        self.delay = delay
        self.update_on_move = update_on_move
        self.moves = []
        self.stops = []
        self.feedback_started = threading.Event()
        self._counter_lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def connect(self):
        self.connected = True
        return self

    def close(self):
        self.connected = False

    @contextmanager
    def operation(self):
        with self._counter_lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if self.delay:
                time.sleep(self.delay)
            if self.error is not None:
                raise self.error
            yield
        finally:
            with self._counter_lock:
                self.active -= 1

    def get_pose(self):
        with self.operation():
            if self.moves:
                self.feedback_started.set()
            return self.pose

    def get_battery(self):
        with self.operation():
            return 12.34

    def get_feedback(self):
        with self.operation():
            counts = (2048, 2088, 1198, 1238, 2048, 2048)
            raw = SerialController.pose_bytes(self.pose) + struct.pack("<hhhhhh", *counts)
            return ControllerFeedback(self.pose, counts, 0x5A, raw.hex())

    def get_firmware_version(self):
        with self.operation():
            return FirmwareVersion((1, 0, 1), (1, 0, 2))

    def solve_ik(self, x, y, z, pitch=0, roll=0, claw=0, **_kwargs):
        with self.operation():
            return IKResult(Pose(x, y, z, pitch, roll, claw), (1, 2, 3, 4, 5, 6))

    def move_pose(self, x, y, z, pitch=0, roll=0, claw=0, **kwargs):
        with self.operation():
            self.moves.append((x, y, z, pitch, roll, claw, kwargs))
            if self.update_on_move:
                self.pose = Pose(x, y, z, pitch, roll, claw)
            return self.pose if kwargs.get("wait") else None

    def soft_stop(self, **kwargs):
        with self.operation():
            self.stops.append(kwargs)
            return self.pose


class RemoteBridgeTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeArm()
        self.service = ArmService(arm_factory=lambda **_kwargs: self.fake)
        self.bridge = running_bridge(self.service)
        self.base_url = self.bridge.__enter__()
        self.addCleanup(self.bridge.__exit__, None, None, None)
        self.arm = NexArmRemote(self.base_url, TOKEN)

    def test_health_does_not_open_hardware_and_private_routes_require_token(self):
        status, payload = request_json(self.base_url, "/health", token=None)
        self.assertEqual(status, 200)
        self.assertEqual(payload["service"], "nexarm-bridge")
        self.assertFalse(self.fake.connected)
        self.assertFalse(self.arm.health()["arm"]["connected"])
        for token in (None, "wrong-token", "tëst-token"):
            with self.subTest(token=token):
                status, payload = request_json(self.base_url, "/v1/pose", token=token)
                self.assertEqual(status, 401)
                self.assertEqual(payload["error"]["code"], "unauthorized")
        self.assertFalse(self.fake.connected)

    def test_client_reads_status_and_calculates_ik(self):
        self.assertIs(self.arm.connect(), self.arm)
        self.assertTrue(self.arm.connected)
        self.assertEqual(self.arm.get_pose(), INITIAL_POSE)
        self.assertAlmostEqual(self.arm.get_battery(), 12.34)
        self.assertEqual(
            self.arm.get_firmware_version().as_dict(),
            {"esp32": "1.0.1", "at32": "1.0.2"},
        )
        result = self.arm.solve_ik(210, 1, 201, 2, 3, 4)
        self.assertEqual(result.servo_positions, (1, 2, 3, 4, 5, 6))
        self.assertEqual(result.pose, Pose(210, 1, 201, 2, 3, 4))
        self.assertEqual(self.fake.moves, [])
        self.arm.close()
        self.assertFalse(self.arm.connected)

    def test_feedback_endpoint_is_authenticated_and_does_not_move(self):
        self.assertEqual(request_json(self.base_url, "/v1/feedback", token=None)[0], 401)
        self.assertFalse(self.fake.connected)
        result = self.arm.get_feedback()
        self.assertEqual(result.pose, INITIAL_POSE)
        self.assertEqual(result.servo_positions, (2048, 2088, 1198, 1238, 2048, 2048))
        self.assertEqual(result.response_id, 0x5A)
        self.assertTrue(self.arm.connected)
        self.assertEqual(self.fake.moves, [])
        self.assertEqual(self.fake.stops, [])

    def test_malformed_feedback_is_not_replaced_with_target_or_zero_values(self):
        good = self.fake.get_feedback().as_dict()
        for bad in (None, {}, {**good, "servo_positions": [0]},
                    {**good, "servo_positions": [True] * 6},
                    {**good, "raw_args_hex": "xx"},
                    {**good, "raw_args_hex": "00" * 12},
                    {**good, "servo_positions": None},
                    {**good, "response_id": True}):
            with self.subTest(value=bad), mock.patch.object(self.arm, "_request", return_value={"feedback": bad}):
                with self.assertRaises(NexArmProtocolError):
                    self.arm.get_feedback()

    def test_waited_move_returns_feedback_and_extends_http_timeout(self):
        # Completion requires three samples over >0.1s. A short ordinary HTTP
        # timeout must be extended to cover the explicit feedback wait budget.
        arm = NexArmRemote(self.base_url, TOKEN, timeout=0.05)
        result = arm.move_pose(220, 0, 210, duration_ms=500, wait=True, wait_timeout=1)
        self.assertEqual(result, Pose(220, 0, 210, 0, 0, 0))
        self.assertFalse(self.fake.moves[-1][6]["wait"])

    def test_small_move_cannot_complete_from_feedback_before_duration_elapsed(self):
        self.fake.update_on_move = False
        clock = [0.]
        drifted = Pose(190, 0, 190, -3, 0, 0)
        def sleep(seconds):
            clock[0] += seconds
        with mock.patch('nexarm_bridge.time.monotonic', side_effect=lambda: clock[0]), \
             mock.patch('nexarm_bridge.time.sleep', side_effect=sleep), \
             mock.patch.object(self.fake, 'get_pose', side_effect=lambda: INITIAL_POSE if clock[0] < .3 else drifted):
            with self.assertRaises(NexArmTimeout):
                self.service.move_pose(205, 0, 200, duration_ms=300, wait=True, wait_timeout=.9)
        self.assertEqual(len(self.fake.moves), 1)

    def test_reset_and_soft_stop_preserve_client_result_types(self):
        self.assertIsNone(self.arm.move_pose(220, 0, 210))
        self.assertEqual(self.arm.soft_stop(duration_ms=30), Pose(220, 0, 210, 0, 0, 0))
        self.assertEqual(self.fake.stops, [{"duration_ms": 30}])
        self.assertEqual(self.arm.reset_default(duration_ms=500), INITIAL_POSE)
        self.assertEqual(self.fake.moves[-1][:6], (200, 0, 200, 0, 0, 0))

    def test_invalid_request_does_not_open_or_move_hardware(self):
        target = {"x": 220, "y": 0, "z": 210}
        invalid_bodies = [
            {"x": 220, "y": 0},
            {**target, "x": True},
            {**target, "x": float("nan")},
            {**target, "wait": "false"},
            {**target, "allow_out_of_bounds": 1},
            {**target, "duration_ms": 20.5},
            {**target, "wait_timeout": -1},
            {**target, "wait_timeout": float("inf")},
            {**target, "stable_samples": 0},
            {**target, "position_tolerance_mm": 0},
        ]
        for body in invalid_bodies:
            with self.subTest(body=body):
                status, payload = request_json(self.base_url, "/v1/move", body)
                self.assertEqual(status, 400)
                self.assertEqual(payload["error"]["code"], "invalid_request")
        for raw in (b"{", b"[]", b"\xff"):
            with self.subTest(raw=raw):
                self.assertEqual(request_json(self.base_url, "/v1/move", raw=raw)[0], 400)
        self.assertFalse(self.fake.connected)
        self.assertEqual(self.fake.moves, [])

    def test_unknown_endpoint_is_explicit(self):
        status, payload = request_json(self.base_url, "/v1/unknown")
        self.assertEqual(status, 404)
        self.assertEqual(payload["error"]["code"], "not_found")
        self.assertFalse(self.fake.connected)

    def test_hardware_errors_keep_http_and_sdk_error_semantics(self):
        cases = (
            (NexArmIKError, 422, "ik_error", NexArmIKError),
            (NexArmTimeout, 504, "timeout", NexArmTimeout),
            (NexArmConnectionError, 503, "connection_error", NexArmConnectionError),
            (NexArmProtocolError, 502, "protocol_error", NexArmProtocolError),
            (NexArmError, 502, "arm_error", NexArmRemoteError),
        )
        for error_type, expected_status, code, client_error in cases:
            with self.subTest(code=code):
                self.fake.error = error_type("controller test failure")
                status, payload = request_json(self.base_url, "/v1/pose")
                self.assertEqual(status, expected_status)
                self.assertEqual(payload["error"]["code"], code)
                with self.assertRaises(client_error):
                    self.arm.get_pose()
        self.fake.error = None
        self.assertEqual(self.arm.get_pose(), INITIAL_POSE)

    def test_internal_exception_details_are_not_returned(self):
        self.fake.error = RuntimeError("private controller details")
        with mock.patch("nexarm_bridge.LOG.exception"):
            status, payload = request_json(self.base_url, "/v1/pose")
        self.assertEqual(status, 500)
        self.assertEqual(payload["error"]["code"], "internal_error")
        self.assertNotIn("private", json.dumps(payload))

    def test_concurrent_http_calls_never_overlap_serial_access(self):
        self.fake.delay = 0.03
        start = threading.Barrier(6)

        def read_pose():
            start.wait(timeout=2)
            return NexArmRemote(self.base_url, TOKEN).get_pose()

        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(read_pose) for _ in range(6)]
            self.assertEqual([future.result(timeout=3) for future in futures], [INITIAL_POSE] * 6)
        self.assertEqual(self.fake.max_active, 1)
        self.assertEqual(self.fake.active, 0)

    def test_stop_and_health_remain_responsive_during_wait(self):
        self.fake.update_on_move = False
        body = {"x": 250, "y": 0, "z": 250, "wait": True, "wait_timeout": 3}
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(request_json, self.base_url, "/v1/move", body)
            self.assertTrue(self.fake.feedback_started.wait(timeout=2))
            started = time.monotonic()
            self.assertTrue(self.arm.health()["arm"]["connected"])
            self.assertEqual(self.arm.soft_stop(), INITIAL_POSE)
            self.assertLess(time.monotonic() - started, 1.0)
            status, payload = pending.result(timeout=2)
        self.assertEqual(status, 409)
        self.assertEqual(payload["error"]["code"], "motion_cancelled")
        self.assertEqual(len(self.fake.stops), 1)
        self.assertEqual(self.fake.max_active, 1)

    def test_new_move_cancels_old_client_feedback_wait(self):
        self.fake.update_on_move = False
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(
                self.arm.move_pose, 250, 0, 250, wait=True, wait_timeout=3,
            )
            self.assertTrue(self.fake.feedback_started.wait(timeout=2))
            self.assertIsNone(NexArmRemote(self.base_url, TOKEN).move_pose(230, 0, 230))
            with self.assertRaisesRegex(NexArmRemoteError, "motion_cancelled"):
                pending.result(timeout=2)
        self.assertEqual(len(self.fake.moves), 2)

    def test_feedback_timeout_returns_last_observation(self):
        self.fake.update_on_move = False
        with self.assertRaises(NexArmTimeout) as raised:
            self.arm.move_pose(250, 0, 250, wait=True, wait_timeout=0.12)
        self.assertIn("last_pose", str(raised.exception))
        self.assertIn("position_mm", str(raised.exception))


class SerialController:
    """A PTY peer implementing wire bytes independently of SDK helpers."""

    def __init__(self, *, valid_ik=True, update_on_move=True):
        self.master, self.slave = pty.openpty()
        self.port = os.ttyname(self.slave)
        self.pose = INITIAL_POSE
        self.valid_ik = valid_ik
        self.update_on_move = update_on_move
        self.feedback_servo_positions = None
        self.frames = []
        self.errors = []
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @staticmethod
    def pose_bytes(pose):
        return struct.pack(
            "<hhhhhh", int(pose.x), int(pose.y), int(pose.z),
            int(round(pose.pitch * 10)), int(pose.roll), int(pose.claw),
        )

    def reply(self, command, args):
        payload = bytes((0x5A, len(args) + 2, command)) + args
        os.write(self.master, b"\xff\xff" + payload + bytes((~sum(payload) & 0xFF,)))

    def handle(self, command, args):
        if command == 6:
            struct.unpack("<hhhhhh", args)  # six int16, no duration or motion
            pose = Pose(210, -5, 180, -15, 4, 5)
            self.reply(command, self.pose_bytes(pose) + struct.pack("<hhhhhh", 2048, 2088, 1198, 1238, 2048, 2048))
        elif command in (7, 8):
            pitch, x, y, z, roll, claw, _duration = struct.unpack("<hhhhhhH", args)
            target = Pose(x, y, z, pitch / 10, roll, claw)
            if command == 7:
                servos = (2048, 2088, 1198, 1238, 2048, 2048) if self.valid_ik else (0,) * 6
                self.reply(command, self.pose_bytes(target) + struct.pack("<hhhhhh", *servos))
            elif self.update_on_move:
                self.pose = target
        elif command == 11:
            payload = self.pose_bytes(self.pose)
            if self.feedback_servo_positions is not None:
                payload += struct.pack("<hhhhhh", *self.feedback_servo_positions)
            self.reply(command, payload)
        elif command == 2:
            self.reply(command, struct.pack("<H", 12340))
        elif command == 1:
            self.reply(command, bytes((1, 0, 1, 1, 0, 2)))
        else:
            raise AssertionError(f"unexpected serial command: {command}")

    def _run(self):
        buffer = bytearray()
        try:
            while not self._stop.is_set():
                ready, _, _ = select.select([self.master], [], [], 0.05)
                if not ready:
                    continue
                buffer.extend(os.read(self.master, 4096))
                while len(buffer) >= 6:
                    if buffer[:2] != b"\xff\xff":
                        raise AssertionError(f"bad request header: {bytes(buffer)!r}")
                    length = buffer[3]
                    if length < 2:
                        raise AssertionError("bad frame length")
                    frame_size = length + 4
                    if len(buffer) < frame_size:
                        break
                    frame = bytes(buffer[:frame_size])
                    del buffer[:frame_size]
                    if frame[2] != 0xFF or (sum(frame[2:]) & 0xFF) != 0xFF:
                        raise AssertionError(f"bad request ID or checksum: {frame!r}")
                    command, args = frame[4], frame[5:-1]
                    self.handle(command, args)
                    with self._condition:
                        self.frames.append((command, args))
                        self._condition.notify_all()
        except Exception as exc:
            with self._condition:
                self.errors.append(exc)
                self._condition.notify_all()

    def wait_for_frames(self, count, timeout=2):
        deadline = time.monotonic() + timeout
        with self._condition:
            while len(self.frames) < count and not self.errors:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise AssertionError(f"expected {count} frames, got {self.frames}")
                self._condition.wait(remaining)
            if self.errors:
                raise AssertionError(f"serial controller failed: {self.errors}")
            return list(self.frames)

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2)
        os.close(self.master)
        os.close(self.slave)


class SerialBridgeIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.controller = SerialController()
        self.addCleanup(self.controller.close)
        # Default factory deliberately uses the actual serial SDK.
        self.service = ArmService(port=self.controller.port, timeout=0.3)
        self.bridge = running_bridge(self.service)
        self.base_url = self.bridge.__enter__()
        self.addCleanup(self.bridge.__exit__, None, None, None)
        self.arm = NexArmRemote(self.base_url, TOKEN)

    def tearDown(self):
        self.assertEqual(self.controller.errors, [])

    def test_real_serial_reads_cross_http_and_binary_protocol(self):
        self.assertEqual(self.arm.get_pose(), INITIAL_POSE)
        self.assertAlmostEqual(self.arm.get_battery(), 12.34)
        self.assertEqual(self.arm.get_firmware_version(), FirmwareVersion((1, 0, 1), (1, 0, 2)))
        frames = self.controller.wait_for_frames(3)
        self.assertEqual(frames, [(11, b""), (2, b""), (1, b"")])

    def test_servo_feedback_crosses_http_using_only_current_coordinate_requests(self):
        self.controller.pose = Pose(157, 0, 153, -66.7, 0, 0)
        self.controller.feedback_servo_positions = (2048, 2110, 1200, 1350, 2048, 2048)
        result = self.arm.get_feedback()
        self.assertEqual(result.pose, self.controller.pose)
        self.assertEqual(result.servo_positions, self.controller.feedback_servo_positions)
        self.assertEqual(result.raw_args_hex,
                         (self.controller.pose_bytes(self.controller.pose)
                          + struct.pack("<hhhhhh", *self.controller.feedback_servo_positions)).hex())
        self.assertEqual(self.controller.wait_for_frames(1), [(11, b"")])

    def test_fk_query_never_sends_result_back_as_a_motion(self):
        result = self.arm.solve_fk(12.3, 90, -150, 45, 4, 5)
        self.assertEqual(result.pose, Pose(210, -5, 180, -15, 4, 5))
        self.assertEqual(result.servo_positions, (2048, 2088, 1198, 1238, 2048, 2048))
        self.assertEqual(self.arm.get_pose(), INITIAL_POSE)
        self.assertEqual(self.controller.wait_for_frames(2), [
            (6, struct.pack("<hhhhhh", 123, 900, -1500, 450, 4, 5)), (11, b"")])

    def test_legacy_pose_only_feedback_remains_explicitly_without_servos(self):
        result = self.arm.get_feedback()
        self.assertEqual(result.pose, INITIAL_POSE)
        self.assertIsNone(result.servo_positions)
        self.assertEqual(self.controller.wait_for_frames(1), [(11, b"")])

    def test_move_validates_ik_before_sending_identical_motion_payload(self):
        self.assertIsNone(self.arm.move_pose(220, -10, 210, 12.3, 4, 5, duration_ms=600))
        frames = self.controller.wait_for_frames(2)
        expected = struct.pack("<hhhhhhH", 123, 220, -10, 210, 4, 5, 600)
        self.assertEqual(frames, [(7, expected), (8, expected)])
        self.assertEqual(self.arm.get_pose(), Pose(220, -10, 210, 12.3, 4, 5))

    def test_invalid_ik_never_sends_a_motion_frame(self):
        self.controller.valid_ik = False
        with self.assertRaises(NexArmIKError):
            self.arm.move_pose(220, 0, 210)
        # A subsequent successful read is a barrier through the serial peer;
        # assert no command 8 preceded it, without relying on a timing sleep.
        self.assertEqual(self.arm.get_pose(), INITIAL_POSE)
        self.assertEqual([cmd for cmd, _args in self.controller.wait_for_frames(2)], [7, 11])

    def test_out_of_bounds_request_is_rejected_before_serial_transmission(self):
        with self.assertRaisesRegex(NexArmRemoteError, "invalid_request"):
            self.arm.move_pose(90, 0, 210)
        self.assertEqual(self.arm.get_pose(), INITIAL_POSE)
        self.assertEqual(self.controller.wait_for_frames(1), [(11, b"")])

    def test_feedback_wait_and_soft_stop_use_real_pose_frames(self):
        target = Pose(220, -10, 210, 12.3, 4, 5)
        self.assertEqual(self.arm.move_pose(220, -10, 210, 12.3, 4, 5, wait=True), target)
        self.assertEqual(self.arm.soft_stop(), target)
        frames = self.controller.wait_for_frames(7)
        commands = [cmd for cmd, _args in frames]
        self.assertEqual(commands[:2], [7, 8])
        self.assertGreaterEqual(commands.count(11), 4)
        self.assertTrue(all(cmd == 11 for cmd in commands[2:-1]))
        self.assertEqual(commands[-1], 8)
        self.assertEqual(frames[-1][1], struct.pack("<hhhhhhH", 123, 220, -10, 210, 4, 5, 20))

    def test_stop_interrupts_real_sdk_feedback_wait(self):
        self.controller.update_on_move = False
        body = {"x": 250, "y": 0, "z": 250, "wait": True, "wait_timeout": 3}
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(request_json, self.base_url, "/v1/move", body)
            self.controller.wait_for_frames(3)  # IK, move, first feedback read.
            started = time.monotonic()
            self.assertEqual(self.arm.soft_stop(), INITIAL_POSE)
            self.assertLess(time.monotonic() - started, 1.0)
            status, payload = pending.result(timeout=2)
        self.assertEqual(status, 409)
        self.assertEqual(payload["error"]["code"], "motion_cancelled")
        frames = self.controller.wait_for_frames(5)
        self.assertEqual([cmd for cmd, _args in frames].count(8), 2)
        self.assertEqual(frames[-1], (8, struct.pack("<hhhhhhH", 0, 200, 0, 200, 0, 0, 20)))


if __name__ == "__main__":
    unittest.main()
