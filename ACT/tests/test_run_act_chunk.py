"""ACT prefix execution: real count semantics and uncertain-send cleanup."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from nexarm_act import run_act_chunk as runner
from nexarm_act.hardware import SafetyError

ROOT = Path(__file__).resolve().parents[2]/"local_control/tests/fixtures"


def health():
    config = json.loads((ROOT/'configs/deploy.factory.local.json').read_text())
    return {'service_epoch':'test-epoch', 'safety':config['safety'],
            'action_chunk':dict(config['pi_control'], enabled=True),
            'local_motion_enabled':True, 'leader_off_declared':True,
            'commissioning_skipped':True, 'armed':False, 'reset_status':{'status':'idle'},
            'action_chunk_status':{'status':'idle'}}


STATE = np.array([2013,2345,1862,3075,1995,1194], dtype=float)


def actions():
    return np.tile(STATE, (30,1))-np.arange(30)[:,None]


def test_prefix_preserves_axis_order_and_absolute_counts():
    chunk = actions()
    original = chunk.copy()
    selected = runner.select_targets(chunk, STATE, health())
    np.testing.assert_array_equal(selected, chunk[:10])
    np.testing.assert_array_equal(chunk, original)
    assert selected.shape == (10,6) and selected.dtype.kind == 'i'


@pytest.mark.parametrize('failure', ['shape','nan','bounds','step','fps'])
def test_invalid_chunks_are_rejected(failure):
    chunk = actions(); h = health()
    if failure == 'shape': chunk = chunk[:10]
    if failure == 'nan': chunk[0,0] = float('nan')
    if failure == 'bounds': chunk[5,3] = h['safety']['upper'][3]+1
    if failure == 'step': chunk[0,0] += 700
    if failure == 'fps': h['action_chunk']['fps'] = 5
    with pytest.raises((SafetyError,ValueError)):
        runner.select_targets(chunk, STATE, h)


class Policy:
    def __init__(self): self.calls = 0
    def reset(self): pass
    def propose(self, obs):
        self.calls += 1
        return actions()


def test_initial_pose_mismatch_reports_axis_and_measured_step():
    state = STATE.copy(); state[1] = 3260
    with pytest.raises(SafetyError,match=r'axis 2: target 2345, measured 3260, step 915 exceeds 512.*--execute --reset'):
        runner.select_targets(actions(), state, health())


def test_consecutive_step_failure_is_distinct_from_initial_pose():
    chunk = actions(); chunk[3, 0] += 700
    with pytest.raises(SafetyError,match=r'frame 4, axis 1: consecutive step 699 exceeds 512'):
        runner.select_targets(chunk, STATE, health())


class Client:
    url = 'http://127.0.0.1:18767'
    token = 'test-only'
    def __init__(self): self.health = health(); self.closed = False; self.reads = 0
    def connect(self): return self.health
    def close(self): self.closed = True
    def observe(self, **kwargs):
        self.reads += 1
        return np.zeros((480,640,3),dtype=np.uint8),STATE.copy(),{'observation_token':str(self.reads)},.01


@pytest.mark.parametrize('failed', [False, True])
def test_execution_video_finishes_on_success_and_partial_action_failure(tmp_path, monkeypatch, failed):
    from types import SimpleNamespace
    from nexarm_act import execution_video
    calls = []
    class Video:
        def __init__(self, config, health, directory, **kwargs):
            self.writer = SimpleNamespace(directory=Path(directory))
            assert kwargs['execution_log'] == (tmp_path / 'run.jsonl').resolve()
        def start(self, url, token):
            calls.append('video_start')
        def close(self, *, status):
            calls.append('video_close_' + status)
            return {'status': status, 'frames_per_view': 3}
    monkeypatch.setattr(execution_video, 'ExecutionVideo', Video)
    def fake_request(url, token, path, **kwargs):
        calls.append(path)
        if path.endswith('/start'):
            return {'service_epoch': 'test-epoch', 'operation_id': kwargs['body']['request_id'],
                    'status': 'failed' if failed else 'succeeded',
                    'actions_sent': 2 if failed else 10, 'motion_batches_sent': 2 if failed else 10}
        if path.endswith('/cancel'):
            return {'status': 'cancelled'}
        if path.endswith('/disarm'):
            return {'armed': False}
        raise AssertionError(path)
    monkeypatch.setattr(runner, 'request', fake_request)
    (tmp_path / 'policy.pt').write_bytes(b'fake')
    config = {'checkpoint': str(tmp_path), 'record_video': True}
    if failed:
        with pytest.raises(RuntimeError, match='did not finish'):
            runner.run(config, tmp_path / 'run.jsonl', execute=True, client=Client(), policy=Policy())
        assert calls[-2:] == ['/v1/deploy/disarm', 'video_close_failed']
    else:
        result = runner.run(config, tmp_path / 'run.jsonl', execute=True, client=Client(), policy=Policy())
        assert result['video']['status'] == 'completed'
        assert calls[-1] == 'video_close_completed'
    assert calls[0] == 'video_start'
    assert len([c for c in calls if c.startswith('video_close_')]) == 1
    rows = [json.loads(line) for line in (tmp_path / 'run.jsonl').read_text().splitlines()]
    assert any(r['event'] == 'video_saved' for r in rows)


@pytest.mark.parametrize('outcome', ['success','lost_start','partial','unconfirmed_gripper','settled','settled_outside_band'])
@pytest.mark.parametrize('paced',[False,True])
def test_run_submits_once_and_revokes_uncertain_or_failed_operation(tmp_path,monkeypatch,outcome,paced):
    checkpoint = tmp_path/'checkpoint'; checkpoint.mkdir(); (checkpoint/'policy.pt').write_bytes(b'test')
    client = Client(); calls = []
    client.health['action_chunk']['act_gripper_pacing']={'supported':True,'max_chunk_duration_s':15,'settled_tolerance_counts':26}
    def request(url, token, path, **kwargs):
        calls.append((path,deepcopy(kwargs['body'])))
        body = kwargs['body']
        if path.endswith('/start'):
            if outcome == 'lost_start': raise OSError('lost response after possible write')
            state=STATE.astype(int).copy()
            if outcome.startswith('settled'):
                state=np.rint(actions()[9]).astype(int);state[5]-=21 if outcome=='settled' else 27
            return {'service_epoch':'test-epoch','operation_id':body['request_id'],
                    'status':'succeeded','actions_sent':3 if outcome=='partial' else 10,
                    'motion_batches_sent':3 if outcome=='partial' else 10,
                    'gripper_reached':outcome not in ('unconfirmed_gripper','settled','settled_outside_band'),
                    'gripper_settled':outcome.startswith('settled'),
                    'gripper_completion':'near_target_settled' if outcome.startswith('settled') else None,
                    'state_counts':state.tolist()}
        if path.endswith('/cancel'): return {'ok':True,'status':'cancelled'}
        if path.endswith('/disarm'): return {'ok':True,'armed':False}
        raise AssertionError(path)
    monkeypatch.setattr(runner,'request',request)
    cfg = {'checkpoint':str(checkpoint),'gripper_mode':'feedback' if paced else 'fixed'}
    if outcome in ('success','settled') or (outcome in ('unconfirmed_gripper','settled_outside_band') and not paced):
        result = runner.run(cfg,tmp_path/'log.jsonl',execute=True,client=client,policy=Policy())
        assert result['confirmed_wire_batches']==10 and result['completed_chunks']==1
    else:
        with pytest.raises((OSError,RuntimeError)):
            runner.run(cfg,tmp_path/'log.jsonl',execute=True,client=client,policy=Policy())
        assert [p for p,_ in calls][-2:]==['/v1/deploy/action-chunk/cancel','/v1/deploy/disarm']
    assert sum(p.endswith('/start') for p,_ in calls)==1
    start_body=next(body for path,body in calls if path.endswith('/start'))
    assert start_body.get('gripper_feedback_pacing',False) is paced
    assert client.closed


def test_active_operation_prevents_submission(tmp_path,monkeypatch):
    client = Client(); client.health['action_chunk_status']['status']='running'
    def forbidden(*args,**kwargs): raise AssertionError('motion request was made')
    monkeypatch.setattr(runner,'request',forbidden)
    with pytest.raises(SafetyError,match='active'):
        runner.run({'checkpoint':str(tmp_path)},tmp_path/'log.jsonl',execute=True,client=client,policy=Policy())
    assert client.closed and client.reads==0


def test_cli_reports_failure_without_traceback(monkeypatch, capsys):
    def failure(argv):
        raise RuntimeError('serial connection unavailable')
    monkeypatch.setattr(runner,'_main',failure)
    assert runner.main([])==1
    output=capsys.readouterr()
    assert 'serial connection unavailable' in output.err
    assert 'Traceback' not in output.err


def test_feedback_mode_requires_device_capability_before_any_operation(tmp_path,monkeypatch):
    client=Client()
    def forbidden(*args,**kwargs):raise AssertionError('motion request was made')
    monkeypatch.setattr(runner,'request',forbidden)
    with pytest.raises(SafetyError,match='feedback pacing support'):
        runner.run({'checkpoint':str(tmp_path),'gripper_mode':'feedback'},tmp_path/'log.jsonl',
                   execute=True,client=client,policy=Policy())
    assert client.closed and client.reads==0


def test_required_arm_feedback_capability_rejected_before_reset_or_motion(tmp_path,monkeypatch):
    client=Client()
    def forbidden(*args,**kwargs):raise AssertionError('motion request was made')
    monkeypatch.setattr(runner,'request',forbidden)
    with pytest.raises(SafetyError,match='v20'):
        runner.run({'checkpoint':str(tmp_path),'require_arm_feedback_pacing':True},
                   tmp_path/'log.jsonl',execute=True,client=client,policy=Policy())
    assert client.closed and client.reads==0


@pytest.mark.parametrize('capability',[True,False])
def test_binary_runner_sends_labels_with_explicit_protocol_and_rejects_legacy_executor(tmp_path,monkeypatch,capability):
    class BinaryPolicy(Policy):
        metadata={'control_mode':'servo_counts_binary_gripper'}
        def propose(self,obs):
            chunk=actions();chunk[:,5]=np.arange(30)>=4
            return chunk
    checkpoint=tmp_path/'checkpoint';checkpoint.mkdir();(checkpoint/'policy.pt').write_bytes(b'test')
    client=Client();client.health['action_chunk']['binary_gripper_supported']=capability
    calls=[]
    def request(url,token,path,**kwargs):
        calls.append((path,kwargs['body']))
        assert path.endswith('/start')
        b=kwargs['body'];assert b['binary_gripper'] is True and 'gripper_feedback_pacing' not in b
        assert set(np.asarray(b['actions'])[:,5])=={0,1}
        return {'service_epoch':'test-epoch','operation_id':b['request_id'],
                'status':'succeeded','actions_sent':10,'motion_batches_sent':10,
                'state_counts':STATE.astype(int).tolist(),'gripper_reached':None}
    monkeypatch.setattr(runner,'request',request)
    cfg={'checkpoint':str(checkpoint),'gripper_mode':'fixed'}
    if capability:
        result=runner.run(cfg,tmp_path/'log.jsonl',execute=True,client=client,policy=BinaryPolicy())
        assert result['completed_chunks']==1 and len(calls)==1
    else:
        with pytest.raises(SafetyError,match='lacks binary gripper mapping'):
            runner.run(cfg,tmp_path/'log.jsonl',execute=True,client=client,policy=BinaryPolicy())
        assert not calls and client.reads==0
    assert client.closed


def test_cancel_and_disarm_failures_do_not_replace_original_execution_error(tmp_path,monkeypatch):
    client=Client();paths=[]
    (tmp_path/'policy.pt').write_bytes(b'test')
    def endpoint(url,token,path,**kwargs):
        paths.append(path)
        if path.endswith('/start'):raise RuntimeError('original camera failure')
        if path.endswith('/cancel'):raise RuntimeError('secondary cancel failure')
        if path.endswith('/disarm'):raise RuntimeError('secondary disarm failure')
        raise AssertionError(path)
    monkeypatch.setattr(runner,'request',endpoint)
    with pytest.raises(RuntimeError,match='^original camera failure$'):
        runner.run({'checkpoint':str(tmp_path)},tmp_path/'log.jsonl',execute=True,client=client,policy=Policy())
    rows=[json.loads(s) for s in (tmp_path/'log.jsonl').read_text().splitlines()]
    assert any(r['event']=='cancel_error' for r in rows)
    assert any(r['event']=='disarm_error' for r in rows)
    assert client.closed
    assert paths[-2:]==['/v1/deploy/action-chunk/cancel','/v1/deploy/disarm']
