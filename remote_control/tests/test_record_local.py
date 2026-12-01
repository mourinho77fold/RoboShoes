import json
import socket
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from remote_control.record_local import local_devices


class LocalRecordingTest(unittest.TestCase):
    def test_local_services_exchange_feedback_and_release_port_after_error(self):
        from nexarm_act.remote_wire import request

        component = Path(__file__).resolve().parents[1]
        config = json.loads((component / "configs/factory.server.json").read_text())
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        config["robot"]["base_url"] = f"http://127.0.0.1:{port}"

        with ExitStack() as mocks:
            import sys
            mocks.enter_context(patch.object(sys, "path", [str(component.parent / "local_control/sdk"), *sys.path]))
            mocks.enter_context(patch("nexarm_act.remote_wire.token_file", return_value="test-camera"))
            mock_arm = mocks.enter_context(patch("nexarm_bridge.ArmService"))
            mock_arm.return_value.call.return_value = {"servo_positions": [1000] * 6}
            mocks.enter_context(patch("nexarm_act.hardware.RealSenseCamera"))
            mocks.enter_context(patch("nexarm_act.aurora_camera.AuroraCamera"))
            pair = mocks.enter_context(patch("nexarm_act.remote_capture.AuroraDualCamera"))

            # Exercise both real loopback servers, substituting only device I/O.
            def health(source):
                _, _, response = source._query_feedback()
                return response

            mocks.enter_context(patch("nexarm_act.remote_capture.CaptureSource.health", health))
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "recording interrupted"):
                    with local_devices(config):
                        result = request(config["robot"]["base_url"], "test-camera", "/v1/act/health")
                        self.assertEqual(result["feedback"]["servo_positions"], [1000] * 6)
                        mock_arm.return_value.call.assert_called_with("get_feedback")
                        raise RuntimeError("recording interrupted")
            self.assertEqual(mock_arm.return_value.close.call_count, 2)
            self.assertEqual(pair.return_value.close.call_count, 2)
