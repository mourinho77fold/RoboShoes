import struct
import unittest
from unittest import mock

import nexarm_sdk as sdk


def ik_args(pose, servos):
    x, y, z, pitch, roll, claw = pose
    return struct.pack(
        "<hhhhhhhhhhhh",
        int(x),
        int(y),
        int(z),
        int(round(pitch * 10)),
        int(roll),
        int(claw),
        *servos,
    )


class FakeArm(sdk.NexArm):
    def __init__(self, ik_pose, servos, feedback=()):
        super().__init__(port="/dev/fake")
        self.ik_frame = sdk._Frame(
            sdk.SYSTEM_ID,
            sdk.CMD_IKINE_RESULT_GET,
            ik_args(ik_pose, servos),
        )
        self.feedback = list(feedback)
        self.sent = []

    def _request(self, command, args=b"", **kwargs):
        if command != sdk.CMD_IKINE_RESULT_GET:
            raise AssertionError(f"unexpected request command: {command}")
        return self.ik_frame

    def _send(self, command, args=b""):
        self.sent.append((command, args))

    def get_pose(self):
        if not self.feedback:
            raise AssertionError("test did not provide enough pose feedback")
        return self.feedback.pop(0)


class NexArmIKSafetyTests(unittest.TestCase):
    target = (200.0, 0.0, 200.0, 0.0, 0.0, 0.0)
    valid_servos = (2048, 2088, 1198, 1238, 2048, 2048)

    def test_all_zero_ik_is_rejected(self):
        arm = FakeArm(self.target, (0, 0, 0, 0, 0, 0))

        with self.assertRaisesRegex(sdk.NexArmIKError, "six zero"):
            arm.solve_ik(*self.target)

    def test_invalid_ik_prevents_motion_command(self):
        arm = FakeArm(self.target, (0, 0, 0, 0, 0, 0))

        with self.assertRaises(sdk.NexArmIKError):
            arm.move_pose(*self.target)

        self.assertEqual(arm.sent, [])

    def test_valid_ik_allows_motion_command(self):
        arm = FakeArm(self.target, self.valid_servos)

        result = arm.move_pose(*self.target)

        self.assertIsNone(result)
        self.assertEqual(len(arm.sent), 1)
        self.assertEqual(arm.sent[0][0], sdk.CMD_COORDINATE_SET)

    def test_default_completion_tolerance_accepts_observed_reset_pose(self):
        observed = sdk.Pose(199.0, 1.0, 196.0, -1.0, 0.0, 0.0)
        arm = FakeArm(
            self.target,
            self.valid_servos,
            feedback=(observed, observed, observed, observed),
        )

        final_pose = arm.move_pose(
            *self.target, duration_ms=20, wait=True, wait_timeout=1.0
        )

        self.assertEqual(final_pose, observed)

    def test_small_move_cannot_complete_from_feedback_before_duration_elapsed(self):
        target = (205., 0., 200., 0., 0., 0.)
        initial = sdk.Pose(*self.target)
        drifted = sdk.Pose(195., 0., 190., -3., 0., 0.)
        arm = FakeArm(target, self.valid_servos)
        clock = [0.]
        def sleep(seconds):
            clock[0] += seconds
        with mock.patch.object(sdk.time, 'monotonic', side_effect=lambda: clock[0]), \
             mock.patch.object(sdk.time, 'sleep', side_effect=sleep), \
             mock.patch.object(arm, 'get_pose', side_effect=lambda: initial if clock[0] < .3 else drifted):
            with self.assertRaises(sdk.NexArmTimeout):
                arm.move_pose(*target, duration_ms=300, wait=True, wait_timeout=.9)
        self.assertEqual(len(arm.sent), 1)

    def test_timeout_reports_last_pose_and_errors(self):
        observed = sdk.Pose(180.0, 1.0, 170.0, -10.0, 0.0, 0.0)
        arm = FakeArm(self.target, self.valid_servos, feedback=(observed,))

        with self.assertRaises(sdk.NexArmTimeout) as raised:
            arm.move_pose(
                *self.target, duration_ms=20, wait=True, wait_timeout=0.01
            )

        message = str(raised.exception)
        self.assertIn("last_pose", message)
        self.assertIn("position_errors_mm=(20.0, 1.0, 30.0)", message)
        self.assertIn("angle_errors_deg=(10.0, 0.0, 0.0)", message)


class ControllerFeedbackTests(unittest.TestCase):
    def test_fk_only_requests_command_six_with_four_scaled_angles(self):
        arm = sdk.NexArm(port="/dev/unused")
        payload = ik_args((210, -5, 180, -15, 4, 5), (2048, 2088, 1198, 1238, 2048, 2048))
        with mock.patch.object(arm, "_request", return_value=sdk._Frame(0x5A, 6, payload)) as request, \
             mock.patch.object(arm, "_send") as send:
            result = arm.solve_fk(12.3, 90, -150, 45, 4, 5)
        request.assert_called_once_with(6, struct.pack("<hhhhhh", 123, 900, -1500, 450, 4, 5))
        send.assert_not_called()
        self.assertEqual(result.pose, sdk.Pose(210, -5, 180, -15, 4, 5))

    def test_nonfinite_fk_input_is_rejected_before_a_request(self):
        arm = sdk.NexArm(port="/dev/unused")
        with mock.patch.object(arm, "_request") as request:
            with self.assertRaises(ValueError):
                arm.solve_fk(0, 90, float("nan"), 45)
        request.assert_not_called()

    def test_one_read_keeps_pose_servo_counts_and_raw_payload_together(self):
        arm = sdk.NexArm(port="/dev/unused")
        pose = (157, 0, 153, -66.7, 0, 0)
        counts = (2048, 2123, 1100, 1300, 2048, 2048)
        payload = ik_args(pose, counts)
        with mock.patch.object(arm, "_request", return_value=sdk._Frame(0x5A, 11, payload)) as request:
            result = arm.get_feedback()
        request.assert_called_once_with(11)
        self.assertEqual(result.pose, sdk.Pose(*pose))
        self.assertEqual(result.servo_positions, counts)
        self.assertEqual(result.response_id, 0x5A)
        self.assertEqual(bytes.fromhex(result.raw_args_hex), payload)

    def test_pose_only_response_has_no_invented_servo_values(self):
        arm = sdk.NexArm(port="/dev/unused")
        payload = ik_args((200, 0, 200, 0, 0, 0), (0,) * 6)[:12]
        with mock.patch.object(arm, "_request", return_value=sdk._Frame(0x5A, 11, payload)):
            self.assertIsNone(arm.get_feedback().servo_positions)

    def test_truncated_pose_or_partial_servo_block_is_rejected(self):
        arm = sdk.NexArm(port="/dev/unused")
        for size in (0, 6, 11, 13, 18, 23):
            with self.subTest(size=size), mock.patch.object(arm, "_request", return_value=sdk._Frame(0x5A, 11, bytes(size))):
                with self.assertRaises(sdk.NexArmProtocolError):
                    arm.get_feedback()


if __name__ == "__main__":
    unittest.main()
