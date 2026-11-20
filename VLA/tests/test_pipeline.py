import copy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from nexarm_pi05.config import load_config, validate, require_execution
from nexarm_pi05.contract import Contract, resize_with_pad
from nexarm_pi05.hardware import CameraRig, build_arm
from nexarm_pi05.pipeline import run
from nexarm_pi05.policy import MockPolicy

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture
def cfg():
    return load_config(ROOT / 'configs' / 'mock.json')

def test_mock_execute_and_log(cfg, tmp_path):
    arm = build_arm(cfg)
    result = run(cfg, '抓起鞋子', 3, tmp_path / 'run.jsonl', execute=True, arm=arm, sleep=lambda _: None)
    assert result['motion_commands_sent'] == 3
    assert result['inferences'] == 3
    assert len(arm.commands) == 3
    assert not arm.connected
    events = [json.loads(line) for line in (tmp_path / 'run.jsonl').read_text().splitlines()]
    assert len([e for e in events if e['event'] == 'send_attempt']) == 3
    assert events[-1]['event'] == 'completed'

def test_shadow_never_sends_or_runs_ik(cfg, tmp_path):
    arm = build_arm(cfg)
    result = run(cfg, 'observe', 2, tmp_path / 'shadow.jsonl', arm=arm, sleep=lambda _: None)
    assert result['motion_commands_sent'] == 0
    assert arm.commands == [] and arm.ik_checks == []

def test_no_overwrite(cfg, tmp_path):
    path = tmp_path / 'existing.jsonl'
    path.write_text('keep')
    with pytest.raises(FileExistsError):
        run(cfg, 'task', 1, path)
    assert path.read_text() == 'keep'

@pytest.mark.parametrize('bad', [np.zeros(6), np.zeros((1, 7)), np.full((2, 6), np.nan), [['x'] * 6], np.zeros((1, 1, 6))])
def test_reject_invalid_actions(cfg, bad):
    with pytest.raises(ValueError):
        Contract(cfg).actions({'actions': bad}, cfg['robot']['initial_state'])

def test_mapping_units_order_and_deltas(cfg):
    cfg['contract'].update(action_dim=8, action_indices=[5, 4, 3, 2, 1, 0], action_scale=[2] * 6,
                           action_offset=[1] * 6, action_mode='delta', delta_reference='previous_target')
    contract = Contract(validate(cfg))
    raw = np.tile(np.arange(8), (2, 1))
    actions = contract.actions({'actions': raw}, np.zeros(6))
    np.testing.assert_equal(actions[0], [11, 9, 7, 5, 3, 1])
    np.testing.assert_equal(actions[1], [22, 18, 14, 10, 6, 2])
    cfg['contract']['delta_reference'] = 'observation'
    actions = Contract(cfg).actions({'actions': raw}, np.ones(6))
    np.testing.assert_equal(actions[0], actions[1])

def test_images_paths_prompt_and_state(cfg):
    cfg['contract'].update(state_path=['state'], state_indices=[5, 4, 3, 2, 1, 0], state_scale=[2] * 6)
    cfg['cameras'][0].update(layout='CHW', observation_path=['images', 'front'])
    cfg['cameras'].append(dict(cfg['cameras'][0], name='wrist', observation_path=['images', 'wrist']))
    contract = Contract(validate(cfg))
    image = np.full((20, 40, 3), [255, 0, 0], dtype=np.uint8)
    frames = {name: SimpleNamespace(image=image) for name in ('front', 'wrist')}
    payload = contract.observation(np.arange(6), frames, '抓起鞋子')
    assert payload['prompt'] == '抓起鞋子'
    np.testing.assert_equal(payload['state'], [10, 8, 6, 4, 2, 0])
    assert payload['images']['front'].shape == (3, 224, 224)
    assert payload['images']['front'].dtype == np.uint8
    assert payload['images']['front'][0, 112, 112] == 255
    assert payload['images']['front'][2, 112, 112] == 0
    assert payload['images']['front'][0, 0, 0] == 0

def test_explicit_real_execution_requirements(cfg):
    cfg['robot'] = {'backend': 'serial', 'port': '/dev/unused', 'timeout_s': .5}
    with pytest.raises(ValueError, match='remote policy'):
        require_execution(validate(cfg))
    cfg['model']['backend'] = 'websocket'
    cfg['cameras'][0].update(backend='realsense', serial='unopened')
    with pytest.raises(ValueError, match='confirm'):
        require_execution(validate(cfg))

def test_reject_mixed_control_contract(cfg):
    cfg['robot'] = {'backend': 'serial', 'port': '/dev/unused'}
    cfg['control_mode'] = 'servo_counts'
    with pytest.raises(ValueError, match='Cartesian'):
        validate(cfg)

def test_reject_overlapping_paths(cfg):
    cfg['cameras'][0]['observation_path'] = ['observation/state']
    with pytest.raises(ValueError, match='overlap'):
        validate(cfg)

class BadPolicy(MockPolicy):
    def infer(self, obs):
        return {'actions': np.full((4, 6), np.nan)}

class MovingPolicy(MockPolicy):
    def infer(self, obs):
        result = super().infer(obs)
        result['actions'][0, 0] += 50
        return result

@pytest.mark.parametrize('policy_cls', [BadPolicy, MovingPolicy])
def test_bad_policy_stops_before_motion(cfg, tmp_path, policy_cls):
    arm = build_arm(cfg)
    with pytest.raises(Exception):
        run(cfg, 'task', 3, tmp_path / 'bad.jsonl', execute=True, arm=arm, policy=policy_cls(cfg), sleep=lambda _: None)
    assert arm.commands == [] and not arm.connected
    assert json.loads((tmp_path / 'bad.jsonl').read_text().splitlines()[-1])['event'] == 'error'

def test_inference_timeout_never_moves(cfg, tmp_path):
    class SlowPolicy(MockPolicy):
        def infer(self, obs):
            import time
            time.sleep(.02)
            return super().infer(obs)
    cfg['control']['max_inference_s'] = .001
    arm = build_arm(cfg)
    with pytest.raises(RuntimeError, match='max_inference_s'):
        run(cfg, 'task', 1, tmp_path / 'slow.jsonl', execute=True, arm=arm, policy=SlowPolicy(cfg))
    assert arm.commands == []

def test_expired_chunk_stops(cfg, tmp_path, monkeypatch):
    cfg['control'].update(execute_horizon=3, max_observation_age_s=.2)
    arm = build_arm(cfg)
    import time
    # Disk fsync latency must not decide whether the simulated first command
    # fits in 200ms. Advance the mock acquisition/execution clock explicitly.
    timer=[1.]
    monkeypatch.setattr(time,'monotonic',lambda:timer[0])
    def delayed_sleep(_):timer[0]+=.3
    with pytest.raises(RuntimeError, match='expired'):
        run(cfg, 'task', 3, tmp_path / 'stale.jsonl', execute=True, arm=arm,
            clock=time.monotonic,sleep=delayed_sleep)
    assert len(arm.commands) == 1

def test_chunk_horizon_reobserves(cfg, tmp_path):
    cfg['control']['execute_horizon'] = 2
    arm = build_arm(cfg)
    result = run(cfg, 'task', 5, tmp_path / 'chunk.jsonl', execute=True, arm=arm, sleep=lambda _: None)
    assert result['inferences'] == 3 and len(arm.commands) == 5

def test_server_contract_mismatch(cfg):
    with pytest.raises(ValueError, match='server nexarm_contract'):
        Contract(cfg).check_metadata({'nexarm_contract': {'control_mode': 'servo_counts'}})

def test_null_limits_shadow(cfg, tmp_path):
    cfg['safety'].update(lower=None, upper=None, max_step=None, max_tracking_error=None)
    result = run(cfg, 'task', 1, tmp_path / 'nolimits.jsonl', sleep=lambda _: None)
    assert result['motion_commands_sent'] == 0
    with pytest.raises(ValueError, match='calibrated'):
        run(cfg, 'task', 1, tmp_path / 'reject.jsonl', execute=True)

def test_raw_count_mock_execution(cfg, tmp_path):
    cfg['control_mode'] = 'servo_counts'
    cfg['robot']['initial_state'] = [2048] * 6
    cfg['safety'].update(lower=[1000] * 6, upper=[3000] * 6, max_step=[20] * 6)
    result = run(cfg, 'task', 2, tmp_path / 'counts.jsonl', execute=True, sleep=lambda _: None)
    assert result['motion_commands_sent'] == 2
