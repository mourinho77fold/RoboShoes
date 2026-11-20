from pathlib import Path
from types import SimpleNamespace
import time
import numpy as np
import pytest
from nexarm_pi05.config import load_config
from nexarm_pi05.hardware import ActRemoteCamera, act_modules, observe

def cfg():
    return load_config(Path(__file__).resolve().parents[1] / 'configs/mock.json')

def remote(monkeypatch):
    config = cfg()
    camera_cfg = dict(config['cameras'][0], backend='act_remote', serial='test-d455',
                      base_url='http://127.0.0.1:8766', token_env='PI05_TEST_CAMERA_TOKEN', timeout_s=1)
    monkeypatch.setenv('PI05_TEST_CAMERA_TOKEN', 'test-only-token')
    hw = act_modules(config)
    camera = ActRemoteCamera(camera_cfg, hw)
    wire = camera.wire
    health = {'protocol': wire.PROTOCOL, 'hardware_connected': True, 'camera_serial': 'test-d455',
              'image_shape': [48, 64, 3], 'persistent_rgb': True, 'paired_feedback': True,
              'simulation_only': True, 'service_epoch': 'test-epoch'}
    current = [1]
    def request(url, token, path, **kwargs):
        if path.endswith('/health'):
            return health
        assert path == '/v1/act/observation'
        assert token == 'test-only-token'
        meta = {'protocol': wire.PROTOCOL, 'request_id': kwargs['body']['request_id'],
                'service_epoch': 'test-epoch', 'camera_serial': 'test-d455', 'simulation_only': True,
                'motion_commands_sent': 0, 'clock_domain': 'laptop_monotonic', 'hardware_synchronized': False,
                'sequence': current[0], 'camera_frame_number': current[0],
                'camera_receive_monotonic_s': 900000, 'state_request_monotonic_s': 900000.01,
                'state_receive_monotonic_s': 900000.02, 'raw_feedback': {}}
        return wire.encode_packet(np.zeros((48, 64, 3), dtype=np.uint8), meta)
    monkeypatch.setattr(wire, 'request', request)
    monkeypatch.setattr(wire, 'feedback_counts', lambda _: [2048] * 6)
    return camera, health, current

def test_remote_camera_never_compares_different_computer_clocks(monkeypatch):
    camera, _, current = remote(monkeypatch)
    try:
        camera.start()
        before = time.monotonic()
        frame = camera.read()
        assert before <= frame.capture_monotonic_s <= time.monotonic()
        assert camera.simulation_only is True
        assert frame.image.shape == (48, 64, 3)
        current[0] += 1
        assert camera.read().frame_number == 2
    finally:
        camera.close()

def test_remote_camera_rejects_duplicate_frames(monkeypatch):
    camera, _, _ = remote(monkeypatch)
    try:
        camera.start()
        camera.read()
        with pytest.raises(RuntimeError, match='duplicated'):
            camera.read()
    finally:
        camera.close()

def test_remote_camera_rejects_wrong_serial(monkeypatch):
    camera, health, _ = remote(monkeypatch)
    health['camera_serial'] = 'wrong'
    with pytest.raises(RuntimeError, match='configuration'):
        camera.start()
    camera.close()

def test_observation_rejects_stale_camera():
    config = cfg()
    frames = {'front': SimpleNamespace(image=np.zeros((10, 10, 3), dtype=np.uint8), capture_monotonic_s=time.monotonic() - 5)}
    arm = SimpleNamespace(read_feedback=lambda: (np.zeros(6), None))
    with pytest.raises(RuntimeError, match='skew'):
        observe(config, arm, SimpleNamespace(read=lambda: frames))

def test_observation_rejects_future_camera():
    config = cfg()
    frames = {'front': SimpleNamespace(capture_monotonic_s=time.monotonic() + 5)}
    arm = SimpleNamespace(read_feedback=lambda: (np.zeros(6), None))
    with pytest.raises(RuntimeError, match='future'):
        observe(config, arm, SimpleNamespace(read=lambda: frames))
