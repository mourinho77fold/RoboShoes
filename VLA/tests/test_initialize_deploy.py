from pathlib import Path

from nexarm_pi05.hardware import act_modules
from nexarm_pi05.initialize import main

ROOT = Path(__file__).resolve().parents[1]


def test_initialization_prefers_existing_device_reset_worker(monkeypatch, tmp_path):
    act_modules({})
    from nexarm_act import remote_wire, run_factory_act
    from nexarm_act.factory_reset import load_initial_pose
    pose, digest = load_initial_pose(ROOT.parent / 'local_control/configs/initial_pose.episode0.json')
    calls=[]
    health = {'ok': True, 'hardware_connected': True, 'simulation_only': False,
        'local_motion_enabled': True, 'leader_off_declared': True, 'calibration_id': 'test-fixture-only',
        'safety': {'validated_on_hardware': True, 'lower': [0]*6, 'upper': [4096]*6},
        'initial_pose': {'target_counts': pose['target_counts']},
        'camera': {'serial': 'test', 'mount': 'eye_in_hand'}, 'fps': 30}
    monkeypatch.setattr(remote_wire, 'token_file', lambda _: 'test-token')
    def request(url, token, path, **kwargs):
        assert path == '/v1/deploy/health'
        return health
    monkeypatch.setattr(remote_wire, 'request', request)
    class Client:
        last_reset_result = {'status': 'succeeded', 'pose_reached': True}
        def __init__(self, config):
            calls.append('client')
        def connect(self):
            calls.append('connect')
        def close(self):
            calls.append('close')
    monkeypatch.setattr(run_factory_act, 'DeployClient', Client)
    def reset(client, given_pose, given_digest, keys, log):
        calls.append('reset')
        assert given_digest == digest
        assert given_pose['target_counts'] == [2013,2345,1862,3075,1995,1194]
        assert keys.poll() == []
        return True
    monkeypatch.setattr(run_factory_act, 'return_to_initial_pose', reset)
    monkeypatch.chdir(tmp_path)
    assert main(['--target', str(ROOT/'configs/initial_pose.episode0.json'), '--execute']) == 0
    assert calls == ['client', 'connect', 'reset', 'close']
    assert len(list((tmp_path/'runs').glob('initialize-*.jsonl'))) == 1
