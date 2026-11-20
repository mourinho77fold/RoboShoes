from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from nexarm_pi05.cli import parser
from nexarm_pi05.config import load_config, require_execution, validate
from nexarm_pi05.contract import Contract
from nexarm_pi05.hardware import act_modules, build_io, observe
from nexarm_pi05.pipeline import run

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture
def cfg():
    return load_config(ROOT / 'configs/server.shadow.json')

def metadata():
    return {'policy_type': 'pi05', 'action_dim': 6, 'state_key': 'observation.state', 'state_shape': [6],
            'image_key': 'observation.images.front', 'image_format': 'RGB uint8 HWC (480,640,3)',
            'state_units': 'absolute servo counts, original training joint order',
            'action_units': 'absolute servo counts, not deltas or normalized values', 'fps': 5}

def test_saved_server_endpoint_and_default_cli(cfg):
    assert cfg['model']['host'] == '127.0.0.1'
    assert cfg['model']['port'] == 8005
    assert cfg['robot']['base_url'] == 'http://127.0.0.1:18768'
    assert cfg['control']['fps'] == cfg['cameras'][0]['fps'] == 5
    assert cfg['robot']['backend'] == 'factory_deploy'
    assert parser().parse_args(['doctor']).config == ROOT / 'configs/server.dual.shadow.json'
    Contract(cfg).check_metadata(metadata())

@pytest.mark.parametrize(('section', 'key', 'value', 'message'), [
    ('contract', 'state_path', ['wrong'], 'state_key'),
    ('contract', 'action_mode', 'delta', 'absolute'),
    ('contract', 'action_dim', 7, 'action_dim'),
    ('control', 'fps', 30, 'training fps')])
def test_declared_contract_mismatches_rejected(cfg, section, key, value, message):
    cfg[section][key] = value
    with pytest.raises(ValueError, match=message):
        Contract(cfg).check_metadata(metadata(), execute=True)

def test_wrong_image_size_rejected(cfg):
    cfg['cameras'][0]['resize'] = [224, 224]
    with pytest.raises(ValueError, match='480x640'):
        Contract(cfg).check_metadata(metadata())

def test_cartesian_action_backend_rejected_for_count_policy():
    cfg = load_config(ROOT / 'configs/mock.json')
    cfg['contract']['state_path'] = ['observation.state']
    cfg['cameras'][0].update(observation_path=['observation.images.front'], width=640, height=480, resize=None)
    with pytest.raises(ValueError, match='Cartesian'):
        Contract(cfg).check_metadata(metadata())

def test_paired_source_execution_rejected_before_io(cfg, tmp_path):
    cfg['robot']['backend'] = 'factory_remote'
    with pytest.raises(ValueError, match='observation-only'):
        require_execution(cfg)
    with pytest.raises(ValueError, match='observation-only'):
        run(cfg, 'test', 1, tmp_path / 'never-opened.jsonl', execute=True)
    assert not (tmp_path / 'never-opened.jsonl').exists()

def test_paired_backend_returns_same_packet_counts_and_image(cfg, monkeypatch):
    cfg['robot']['backend'] = 'factory_remote'
    act_modules(cfg)
    from nexarm_act import remote_factory
    class FakeObserver:
        simulation_only = False
        def __init__(self, config):
            self.config = config
        def connect(self):
            return self
        def read_sample(self, config):
            import time
            return SimpleNamespace(state=np.array([2019, 3140, 1052, 2085, 2097, 1254], dtype=np.float32),
                image=np.zeros((480, 640, 3), dtype=np.uint8),
                timing={'server_request_monotonic_s': time.monotonic(), 'camera_frame_number': 123})
        def close(self):
            pass
    monkeypatch.setattr(remote_factory, 'RemoteFactoryObserver', FakeObserver)
    arm, cameras = build_io(cfg)
    assert arm is cameras
    try:
        arm.connect()
        obs = observe(cfg, arm, cameras)
        assert obs.frames['front'].frame_number == 123
        assert obs.frames['front'].image.shape == (480, 640, 3)
        assert list(obs.raw_servo_counts) == obs.state.tolist()
        assert not hasattr(arm, 'move')
        assert not hasattr(arm, 'take_control')
    finally:
        arm.close()

def test_paired_camera_requires_matching_backend(cfg):
    cfg['robot'] = {'backend': 'mock', 'initial_state': [2048] * 6}
    with pytest.raises(ValueError, match='paired_remote requires'):
        validate(cfg)
