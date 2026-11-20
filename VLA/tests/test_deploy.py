from pathlib import Path
import time
import numpy as np
import pytest

from nexarm_pi05.config import load_config, require_execution
from nexarm_pi05.deploy import run
from nexarm_pi05.hardware import act_modules, build_io, observe

ROOT = Path(__file__).resolve().parents[1]


def config():
    return load_config(ROOT / 'configs/server.shadow.json')


def health():
    return {'ok': True, 'local_motion_enabled': True, 'leader_off_declared': True,
            'calibration_id': 'test-fixture-only', 'armed': False, 'safety': {
                'validated_on_hardware': True, 'lower': [0]*6, 'upper': [4096]*6,
                'max_step': [12]*6, 'max_tracking_error': [40]*6,
                'max_observation_age_s': .15, 'max_cycle_s': .05,
                'lease_s': .3, 'max_pair_skew_s': .03}}


class Client:
    def __init__(self, timer):
        self.timer, self.calls = timer, []
        self.status = health()
    def connect(self):
        self.calls.append('connect')
        return self.status
    def observe(self):
        self.calls.append('observe')
        self.timer[0] += .003
        return np.zeros((480,640,3), dtype=np.uint8), np.array([2048]*6), {
            'camera_frame_number': len(self.calls), 'camera_receive_monotonic_s': 999,
            'state_request_monotonic_s': 999, 'state_receive_monotonic_s': 999.002}, .003
    def arm(self):
        self.calls.append('arm')
    def send(self, action, meta):
        self.calls.append('send')
        return {'wire_written': True}
    def disarm(self):
        self.calls.append('disarm')
        return {'armed': False}
    def close(self):
        self.calls.append('close')


class Policy:
    def __init__(self, timer, delay=.01, target=2049):
        self.timer, self.delay, self.target = timer, delay, target
        self.calls = []
        self.metadata = {'action_dim': 6, 'state_shape': [6], 'fps': 5}
    def connect(self):
        self.calls.append('connect')
    def infer(self, payload):
        self.calls.append('infer')
        assert payload['observation.images.front'].shape == (480,640,3)
        assert payload['observation.state'].tolist() == [2048]*6
        self.timer[0] += self.delay
        return {'actions': np.full((10,6), self.target, dtype=np.float32)}
    def close(self):
        self.calls.append('close')


@pytest.mark.parametrize('key', ['local_motion_enabled', 'leader_off_declared', 'calibration_id', 'validated_on_hardware'])
def test_device_gate_rejects_before_arm_or_inference(tmp_path, key):
    timer=[0.]
    client, policy = Client(timer), Policy(timer)
    if key == 'validated_on_hardware':
        client.status['safety'][key] = False
    else:
        client.status[key] = False
    with pytest.raises(RuntimeError, match='device execution unavailable'):
        run(config(), 'test', 1, tmp_path/'result.jsonl', client=client, policy=policy, clock=lambda: timer[0])
    assert client.calls == ['connect', 'close']
    assert policy.calls == ['close']


def test_slow_realistic_inference_never_arms(tmp_path):
    timer=[0.]
    client, policy = Client(timer), Policy(timer, delay=.55)
    with pytest.raises(RuntimeError, match='observation-age budget'):
        run(config(), 'test', 1, tmp_path/'result.jsonl', client=client, policy=policy, clock=lambda: timer[0])
    assert 'infer' in policy.calls
    assert 'arm' not in client.calls and 'send' not in client.calls


def test_large_proposal_never_arms(tmp_path):
    timer=[0.]
    client, policy = Client(timer), Policy(timer, target=2500)
    with pytest.raises(RuntimeError, match='max_step'):
        run(config(), 'test', 1, tmp_path/'result.jsonl', client=client, policy=policy, clock=lambda: timer[0])
    assert 'arm' not in client.calls and 'send' not in client.calls


def test_fast_compatible_proposal_uses_fresh_packet_after_arm_and_disarms(tmp_path):
    timer=[0.]
    client, policy = Client(timer), Policy(timer)
    def sleep(seconds):
        timer[0] += seconds
    result = run(config(), 'test', 1, tmp_path/'result.jsonl', client=client,
                 policy=policy, clock=lambda: timer[0], sleep=sleep)
    assert result['motion_commands_sent'] == 1
    assert client.calls == ['connect', 'observe', 'arm', 'observe', 'send', 'disarm', 'close']


def test_uncertain_send_is_never_retried_and_attempt_is_logged(tmp_path):
    timer=[0.]
    client, policy = Client(timer), Policy(timer)
    def send(*args):
        client.calls.append('send')
        raise TimeoutError('ambiguous write')
    client.send = send
    logfile = tmp_path/'result.jsonl'
    with pytest.raises(TimeoutError):
        run(config(), 'test', 1, logfile, client=client, policy=policy, clock=lambda: timer[0])
    assert client.calls.count('send') == 1 and 'disarm' in client.calls
    import json
    error = next(json.loads(line) for line in logfile.read_text().splitlines() if json.loads(line)['event'] == 'error')
    assert error['unconfirmed_send'] is True and error['send_attempts'] == 1


def test_deployment_reader_uses_same_packet_and_never_arms(monkeypatch):
    cfg = config()
    act_modules(cfg)
    from nexarm_act import run_factory_act
    made=[]
    class ReaderClient:
        def __init__(self, cfg):
            self.calls=[]
            made.append(self)
            assert cfg['base_url'] == 'http://127.0.0.1:18768'
        def connect(self):
            return {'ok': True}
        def observe(self):
            return np.zeros((480,640,3),dtype=np.uint8), np.array([2000]*6), {
                'camera_receive_monotonic_s':999,'state_request_monotonic_s':999.001,
                'state_receive_monotonic_s':999.002,'camera_frame_number':21}, .003
        def close(self):
            self.calls.append('close')
    monkeypatch.setattr(run_factory_act,'DeployClient',ReaderClient)
    arm, cameras = build_io(cfg)
    try:
        arm.connect()
        cameras.start()
        sample = observe(cfg, arm, cameras)
        assert arm is cameras
        assert sample.state.tolist() == list(sample.raw_servo_counts) == [2000]*6
        assert sample.frames['front'].frame_number == 21
        assert sample.frames['front'].capture_monotonic_s < time.monotonic()
        assert not hasattr(arm, 'move')
    finally:
        arm.close()
    assert made[0].calls == ['close']


def test_device_backend_requires_explicit_contract():
    cfg = config()
    require_execution(cfg)
    cfg['model']['contract_confirmed'] = False
    with pytest.raises(ValueError, match='checkpoint contract'):
        require_execution(cfg)
