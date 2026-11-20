from pathlib import Path
import json


def test_cli_fault_is_reported_before_initialization_without_traceback(monkeypatch,capsys):
    from nexarm_pi05 import chunk_control, initialize
    act_modules({})
    from nexarm_act import remote_wire
    calls = []
    def health_request(url,token,path,**kwargs):
        calls.append(path)
        return {'ok':True,'hardware_connected':True,'simulation_only':False,
                'fault':'SafetyError: pi chunk target too far from measured feedback',
                'pi_chunk':{'enabled':True},
                'pi_chunk_status':{'status':'failed','actions_sent':9,'actions_total':10}}
    def forbidden(*args,**kwargs):
        raise AssertionError('faulted device must not receive initialization')
    monkeypatch.setattr(remote_wire,'request',health_request)
    monkeypatch.setattr(remote_wire,'token_file',lambda _: 'test-token')
    monkeypatch.setattr(initialize,'main',forbidden)
    assert chunk_control.main(['--config',str(Path(__file__).resolve().parents[1]/'configs/server.execute.json'),'--execute','--steps','1']) == 1
    output=capsys.readouterr().out
    assert 'target too far' in output and 'written=9/10' in output
    assert 'Traceback' not in output
    assert calls == ['/v1/deploy/health']


def test_cli_initialization_error_returns_one_instead_of_traceback(monkeypatch,capsys):
    from nexarm_pi05 import chunk_control, initialize
    act_modules({})
    from nexarm_act import remote_wire
    monkeypatch.setattr(remote_wire,'token_file',lambda _: 'test-token')
    monkeypatch.setattr(remote_wire,'request',lambda *a,**k: {
        'ok':True,'hardware_connected':True,'simulation_only':False,'fault':None,
        'safety':{'lower':[0]*6,'upper':[4096]*6},
        'pi_chunk':{'enabled':True,'fps':5,'chunk_size':10,'binary_gripper_supported':True,
                    'binary_gripper':{'open_count':1197,'closed_count':2717},
                        'binary_gripper_close_wait':{'supported':True,'max_total_wait_s':24.}}})
    class MetadataPolicy:
        metadata={'fps':5,'action_dim':6}
        def __init__(self,config):pass
        def connect(self):pass
        def close(self):pass
    monkeypatch.setattr(chunk_control,'WebsocketPolicy',MetadataPolicy)
    def reject(*args,**kwargs):
        raise RuntimeError('initialization rejected with concrete device reason')
    monkeypatch.setattr(initialize,'main',reject)
    assert chunk_control.main(['--config',str(Path(__file__).resolve().parents[1]/'configs/server.execute.json'),'--execute','--steps','1']) == 1
    output=capsys.readouterr().out
    assert 'concrete device reason' in output and 'Traceback' not in output
from pathlib import Path
import numpy as np
import pytest

from nexarm_pi05.config import load_config
from nexarm_pi05.hardware import act_modules
from nexarm_pi05.chunk_control import run

ROOT=Path(__file__).resolve().parents[1]

def raw_config():
    config=load_config(ROOT/'configs/server.execute.json')
    config['control'].pop('binary_gripper',None)
    return config

class Client:
    token='test'
    def __init__(self):self.calls=[]
    def connect(self):
        return {'service_epoch':'test-epoch','local_motion_enabled':True,'leader_off_declared':True,
            'commissioning_skipped':True,'safety':{'lower':[0]*6,'upper':[4096]*6},
            'pi_chunk':{'enabled':True,'max_step_counts':[512]*6,'max_observation_age_s':2.,'fps':5,'chunk_size':10}}
    def observe(self):
        return np.zeros((480,640,3),dtype=np.uint8),np.full(6,2048),{'observation_token':'snapshot'},.01
    def close(self):self.calls.append('close')

class Policy:
    metadata={'action_dim':6,'fps':5}
    def connect(self):pass
    def infer(self,payload):return {'actions':np.array([[2050+i]*6 for i in range(10)],dtype=float)}
    def close(self):pass

def test_execute_submits_full_chunk_without_individual_settle_wait(tmp_path,monkeypatch):
    cfg=raw_config();act_modules(cfg)
    from nexarm_act import remote_wire
    calls=[];operation=[None]
    def request(url,token,path,**kwargs):
        calls.append((path,kwargs['body']))
        if path.endswith('/start'):
            operation[0]=kwargs['body']['request_id']
            assert kwargs['body']['actions']==[[2050.+i]*6 for i in range(10)]
            return {'service_epoch':'test-epoch','operation_id':operation[0],'status':'running'}
        assert path.endswith('/heartbeat')
        return {'service_epoch':'test-epoch','operation_id':operation[0],'status':'succeeded',
            'motion_batches_sent':10,'state_counts':[2050]*6,'error_counts':[0]*6}
    monkeypatch.setattr(remote_wire,'request',request)
    r=run(cfg,'test',2,tmp_path/'test.jsonl',execute=True,client=Client(),policy=Policy(),sleep=lambda _:None)
    assert r['completed_steps']==2 and r['confirmed_wire_batches']==20
    assert len(calls)==4 and all(not p.endswith('/command') for p,_ in calls)

def test_shadow_sends_no_control_requests(tmp_path,monkeypatch):
    cfg=raw_config();act_modules(cfg)
    from nexarm_act import remote_wire
    def request(*args,**kwargs):raise AssertionError('shadow sent motion request')
    monkeypatch.setattr(remote_wire,'request',request)
    r=run(cfg,'test',1,tmp_path/'test.jsonl',client=Client(),policy=Policy())
    assert r['completed_steps']==1 and r['submitted_operations']==0

def test_uncertain_start_never_retried_and_revokes_control(tmp_path,monkeypatch):
    cfg=raw_config();act_modules(cfg)
    from nexarm_act import remote_wire
    calls=[]
    def request(url,token,path,**kwargs):
        calls.append(path)
        if path.endswith('/start'):raise TimeoutError('lost response')
        if path.endswith('/cancel'):raise RuntimeError('unknown operation')
        return {'armed':False}
    monkeypatch.setattr(remote_wire,'request',request)
    with pytest.raises(TimeoutError,match='lost response'):
        run(cfg,'test',1,tmp_path/'test.jsonl',execute=True,client=Client(),policy=Policy())
    assert sum(p.endswith('/start') for p in calls)==1
    assert calls[-1]=='/v1/deploy/disarm'

def test_larger_than_allowed_model_action_is_not_scaled_or_sent(tmp_path,monkeypatch):
    cfg=raw_config();act_modules(cfg)
    p=Policy();p.infer=lambda payload:{'actions':np.full((10,6),2800.)}
    from nexarm_act import remote_wire
    def request(*args,**kwargs):raise AssertionError('out-of-step target sent')
    monkeypatch.setattr(remote_wire,'request',request)
    with pytest.raises(RuntimeError,match='配置步长'):
        run(cfg,'test',1,tmp_path/'test.jsonl',execute=True,client=Client(),policy=p)


@pytest.mark.parametrize('goal,upper,rounded',[(3180.59,3148,3181),(3148.6,3148,3149),(3147.6,3147.8,3148)])
def test_joint_bounds_rejection_reports_raw_and_rounded_goal_without_sending(
        tmp_path,monkeypatch,goal,upper,rounded):
    cfg=raw_config();act_modules(cfg)
    class BoundedClient(Client):
        def connect(self):
            health=super().connect();health['safety']['upper'][3]=upper
            return health
    p=Policy()
    actions=np.full((10,6),2050.)
    actions[6,3]=goal
    p.infer=lambda payload:{'actions':actions}
    from nexarm_act import remote_wire
    def request(*args,**kwargs):raise AssertionError('rejected chunk sent a control request')
    monkeypatch.setattr(remote_wire,'request',request)
    log=tmp_path/'bounds.jsonl'
    with pytest.raises(RuntimeError,match='帧 7，关节 4'):
        run(cfg,'test',1,log,execute=True,client=BoundedClient(),policy=p)
    events=[json.loads(line) for line in log.read_text().splitlines()]
    rejection=next(e for e in events if e['event']=='guard_rejection')
    assert rejection['chunk_submitted'] is False
    assert rejection['violations']==[{'frame_index':6,'joint_number':4,
        'raw_target':goal,'rounded_target':rounded,'lower':0.,'upper':upper}]
    assert events[-1]['submitted_operations']==0


@pytest.mark.parametrize('boundary,goal',[(2048,2048.36328125),(2048,2048.5),(2049,2048.6),(2048,2047.7)])
def test_subcount_prediction_quantizes_to_legal_wire_target(tmp_path,monkeypatch,boundary,goal):
    cfg=raw_config();act_modules(cfg)
    class BoundedClient(Client):
        def connect(self):
            health=super().connect()
            if goal<boundary:health['safety']['lower'][3]=boundary
            else:health['safety']['upper'][3]=boundary
            return health
    p=Policy();actions=np.full((10,6),2048.);actions[:,3]=goal
    p.infer=lambda payload:{'actions':actions}
    from nexarm_act import remote_wire
    submitted=[]
    def request(url,token,path,**kwargs):
        assert path.endswith('/start')
        body=kwargs['body'];submitted.append(body)
        # Mirrors the old device's raw + rounded bounds checks: the new
        # client must submit integer wire counts that pass both checks.
        assert all(type(value) is int for row in body['actions'] for value in row)
        assert all(row[3]==boundary for row in body['actions'])
        return {'service_epoch':'test-epoch','operation_id':body['request_id'],
            'status':'succeeded','motion_batches_sent':10,'state_counts':[2048]*6,'error_counts':[0]*6}
    monkeypatch.setattr(remote_wire,'request',request)
    log=tmp_path/'legal.jsonl'
    result=run(cfg,'test',1,log,execute=True,client=BoundedClient(),policy=p)
    assert result['completed_steps']==1 and len(submitted)==1
    logged=[json.loads(line) for line in log.read_text().splitlines()]
    inference=next(e for e in logged if e['event']=='inference')
    assert inference['action_chunk'][0][3]==goal
    assert not any(e['event']=='guard_rejection' for e in logged)


def test_chunk_pause_happens_after_completion_before_next_fresh_observation(tmp_path,monkeypatch):
    cfg=raw_config();act_modules(cfg)
    timeline=[];timer=[0.];observed=[]
    class TimedClient(Client):
        def observe(self):
            observed.append(timer[0]);timeline.append('observe')
            return super().observe()
    from nexarm_act import remote_wire
    def request(url,token,path,**kwargs):
        assert path.endswith('/start');timeline.append('chunk_complete')
        return {'service_epoch':'test-epoch','operation_id':kwargs['body']['request_id'],
            'status':'succeeded','motion_batches_sent':10,'state_counts':[2050]*6,'error_counts':[0]*6}
    def sleep(duration):
        assert timeline[-1] in ('chunk_complete','pause');timeline.append('pause');timer[0]+=duration
    monkeypatch.setattr(remote_wire,'request',request)
    log=tmp_path/'pause.jsonl'
    r=run(cfg,'test',2,log,execute=True,client=TimedClient(),policy=Policy(),
        clock=lambda:timer[0],sleep=sleep,chunk_pause_s=.5)
    assert r['completed_steps']==2 and r['confirmed_wire_batches']==20
    assert observed==pytest.approx([0.,.5])
    events=[json.loads(line) for line in log.read_text().splitlines()]
    assert sum(e['event']=='chunk_pause' for e in events)==1
    assert events[0]['requested_steps']==2


def test_stop_during_chunk_pause_does_not_observe_or_submit_again(tmp_path,monkeypatch):
    cfg=raw_config();act_modules(cfg)
    stopped=[False];starts=[]
    from nexarm_act import remote_wire
    def request(url,token,path,**kwargs):
        assert path.endswith('/start');starts.append(path)
        return {'service_epoch':'test-epoch','operation_id':kwargs['body']['request_id'],
            'status':'succeeded','motion_batches_sent':10,'state_counts':[2050]*6,'error_counts':[0]*6}
    monkeypatch.setattr(remote_wire,'request',request)
    r=run(cfg,'test',2,tmp_path/'stopped.jsonl',execute=True,client=Client(),policy=Policy(),
        stop_requested=lambda:stopped[0],sleep=lambda _:stopped.__setitem__(0,True),chunk_pause_s=.5)
    assert r['completed_steps']==1 and r['interrupted'] and len(starts)==1


@pytest.mark.parametrize('pause',[float('nan'),float('inf'),-.1,5.1,True])
def test_invalid_chunk_pause_rejected_before_connecting(tmp_path,pause):
    with pytest.raises(ValueError,match='chunk_pause_s'):
        run({},'test',1,tmp_path/'invalid.jsonl',chunk_pause_s=pause)


def test_100_steps_do_not_stop_at_10_on_real_log_subcount_boundary(tmp_path,monkeypatch):
    cfg=raw_config();act_modules(cfg)
    class BoundaryClient(Client):
        def connect(self):
            health=super().connect();health['safety']['upper'][3]=3148
            return health
        def observe(self):
            image,state,meta,elapsed=super().observe();state[3]=3076
            return image,state,meta,elapsed
    class BoundaryPolicy(Policy):
        def __init__(self):self.count=0
        def infer(self,payload):
            self.count+=1;actions=np.full((10,6),2050.)
            actions[:,3]=3143.98
            if self.count==10:actions[6,3]=3148.36328125
            return {'actions':actions}
    from nexarm_act import remote_wire
    submissions=[]
    def request(url,token,path,**kwargs):
        assert path.endswith('/start');body=kwargs['body'];submissions.append(body)
        assert max(row[3] for row in body['actions'])<=3148
        return {'service_epoch':'test-epoch','operation_id':body['request_id'],
            'status':'succeeded','actions_sent':10,'motion_batches_sent':10,
            'state_counts':[2050,2050,2050,3076,2050,2050],'error_counts':[0]*6}
    monkeypatch.setattr(remote_wire,'request',request)
    r=run(cfg,'test',100,tmp_path/'100.jsonl',execute=True,client=BoundaryClient(),policy=BoundaryPolicy())
    assert len(submissions)==r['completed_steps']==100
    assert r['confirmed_wire_batches']==1000
    assert submissions[9]['actions'][6][3]==3148


def test_incomplete_chunk_does_not_start_next_inference(tmp_path,monkeypatch):
    cfg=raw_config();act_modules(cfg)
    from nexarm_act import remote_wire
    calls=[]
    def request(url,token,path,**kwargs):
        calls.append(path)
        if path.endswith('/start'):
            return {'service_epoch':'test-epoch','operation_id':kwargs['body']['request_id'],
                'status':'succeeded','motion_batches_sent':9,'actions_sent':9}
        return {'armed':False}
    monkeypatch.setattr(remote_wire,'request',request)
    with pytest.raises(RuntimeError,match='without all frames written'):
        run(cfg,'test',100,tmp_path/'incomplete.jsonl',execute=True,client=Client(),policy=Policy())
    assert sum(p.endswith('/start') for p in calls)==1
    assert calls[-1]=='/v1/deploy/disarm'


@pytest.mark.parametrize('goal,expected',[(3180.59,3148),(3153.43,3148),(1990.,2000)])
def test_clamp_preserves_physical_bounds_and_logs_actual_submitted_targets(
        tmp_path,monkeypatch,goal,expected):
    cfg=raw_config();act_modules(cfg)
    class BoundedClient(Client):
        def connect(self):
            health=super().connect()
            health['safety']['lower'][3]=2000;health['safety']['upper'][3]=3148
            return health
        def observe(self):
            image,state,meta,elapsed=super().observe()
            state[3]=3076 if goal>3148 else 2048
            return image,state,meta,elapsed
    actions=np.full((10,6),2050.);actions[:,3]=goal
    policy=Policy();policy.infer=lambda payload:{'actions':actions}
    from nexarm_act import remote_wire
    submitted=[]
    def request(url,token,path,**kwargs):
        assert path.endswith('/start');body=kwargs['body'];submitted.append(body)
        assert all(row[3]==expected for row in body['actions'])
        assert all(row[:3]==[2050]*3 and row[4:]==[2050]*2 for row in body['actions'])
        return {'service_epoch':'test-epoch','operation_id':body['request_id'],
            'status':'succeeded','actions_sent':10,'motion_batches_sent':10,
            'state_counts':[2050]*6,'error_counts':[0]*6}
    monkeypatch.setattr(remote_wire,'request',request)
    log=tmp_path/'clamp.jsonl'
    r=run(cfg,'test',1,log,execute=True,client=BoundedClient(),policy=policy,bounds_mode='clamp')
    assert r['completed_steps']==1 and len(submitted)==1
    events=[json.loads(line) for line in log.read_text().splitlines()]
    assert next(e for e in events if e['event']=='inference')['action_chunk'][0][3]==goal
    adjusted=next(e for e in events if e['event']=='bound_adjustment')
    assert len(adjusted['adjustments'])==10
    assert adjusted['adjustments'][0]['submitted_target']==expected
    sent=next(e for e in events if e['event']=='send_attempt')
    assert sent['target'][3]==expected
    assert sent['submitted_action_chunk']==submitted[0]['actions']


def test_clamp_rejects_large_extrapolation_without_sending(tmp_path,monkeypatch):
    cfg=raw_config();act_modules(cfg)
    class BoundedClient(Client):
        def connect(self):
            health=super().connect();health['safety']['upper'][3]=2100
            return health
    actions=np.full((10,6),2050.);actions[0,3]=2165.
    policy=Policy();policy.infer=lambda payload:{'actions':actions}
    from nexarm_act import remote_wire
    def request(*args,**kwargs):raise AssertionError('large extrapolation sent')
    monkeypatch.setattr(remote_wire,'request',request)
    with pytest.raises(RuntimeError,match='超过 64 count'):
        run(cfg,'test',1,tmp_path/'large.jsonl',execute=True,client=BoundedClient(),
            policy=policy,bounds_mode='clamp')


def test_clamp_keeps_step_limit(tmp_path,monkeypatch):
    cfg=raw_config();act_modules(cfg)
    policy=Policy();policy.infer=lambda payload:{'actions':np.full((10,6),2800.)}
    from nexarm_act import remote_wire
    def request(*args,**kwargs):raise AssertionError('step guard bypassed')
    monkeypatch.setattr(remote_wire,'request',request)
    with pytest.raises(RuntimeError,match='配置步长'):
        run(cfg,'test',1,tmp_path/'step.jsonl',execute=True,client=Client(),
            policy=policy,bounds_mode='clamp')


def test_unknown_bounds_mode_rejected_before_connecting(tmp_path):
    with pytest.raises(ValueError,match='bounds_mode'):
        run({},'test',1,tmp_path/'invalid.jsonl',bounds_mode='disabled')


@pytest.mark.parametrize('failure',['device_rate','model_rate','model_offline'])
def test_live_contract_failure_prevents_reset_and_control(monkeypatch,capsys,failure):
    from nexarm_pi05 import chunk_control,initialize
    act_modules({})
    from nexarm_act import remote_wire
    calls=[]
    health={'ok':True,'hardware_connected':True,'simulation_only':False,'fault':None,
            'safety':{'lower':[0]*6,'upper':[4096]*6},
            'pi_chunk':{'enabled':True,'fps':30 if failure=='device_rate' else 5,'chunk_size':10,
                        'binary_gripper_supported':True,'binary_gripper':{'open_count':1197,'closed_count':2717},
                        'binary_gripper_close_wait':{'supported':True,'max_total_wait_s':24.}}}
    monkeypatch.setattr(remote_wire,'token_file',lambda _: 'test-token')
    def request(url,token,path,**kwargs):
        calls.append(path)
        assert path=='/v1/deploy/health'
        return health
    monkeypatch.setattr(remote_wire,'request',request)
    def forbidden(*a,**k):raise AssertionError('reset/control before live contract validation')
    monkeypatch.setattr(initialize,'main',forbidden)
    monkeypatch.setattr(chunk_control,'run',forbidden)
    class MetadataPolicy:
        metadata={'fps':30 if failure=='model_rate' else 5,'action_dim':6}
        def __init__(self,config):pass
        def connect(self):
            calls.append('policy_connect')
            if failure=='model_offline':raise ConnectionError('model offline')
        def close(self):calls.append('policy_close')
    monkeypatch.setattr(chunk_control,'WebsocketPolicy',MetadataPolicy)
    assert chunk_control.main(['--config',str(Path(__file__).resolve().parents[1]/'configs/server.execute.json'),'--execute','--steps','1'])==1
    output=capsys.readouterr().out
    if failure=='device_rate':
        assert 'rate or chunk size mismatch' in output
        assert calls==['/v1/deploy/health']
    else:
        assert ('training fps' if failure=='model_rate' else 'model offline') in output
        assert calls==['/v1/deploy/health','policy_connect','policy_close']


def test_configured_chunk_rate_must_match_device_before_submitting(tmp_path):
    class WrongRateClient(Client):
        def connect(self):
            health=super().connect();health['pi_chunk']['fps']=30
            return health
    cfg=raw_config()
    with pytest.raises(ValueError,match='rate or chunk size mismatch'):
        run(cfg,'test',1,tmp_path/'rate.jsonl',execute=True,client=WrongRateClient(),policy=Policy())


class BinaryClient(Client):
    def connect(self):
        health=super().connect()
        health['safety'].update(lower=[254,822,989,734,177,1033],
                                upper=[3859,3260,4062,3148,3965,2805])
        health['pi_chunk'].update(binary_gripper_supported=True,
            binary_gripper={'open_count':1197,'closed_count':2717},
            binary_gripper_close_wait={'supported':True,'max_total_wait_s':24.})
        return health


def test_actual_failed_chunk_maps_to_open_close_without_changing_arm(tmp_path,monkeypatch):
    cfg=load_config(ROOT/'configs/server.execute.json');act_modules(cfg)
    from nexarm_act import remote_wire
    state=np.array([1973,1892,1502,2526,1824,1263])
    # Last two gripper outputs from the user's rejected third block.
    raw=np.tile(state,(10,1)).astype(float)
    raw[:,5]=[1281.677,1272.474,1271.877,1292.365,1307.057,
              1270.436,1245.053,1426.859,2626.449,2822.123291015625]
    class C(BinaryClient):
        def observe(self):
            image,_,meta,elapsed=super().observe()
            return image,state,meta,elapsed
    p=Policy();p.infer=lambda _: {'actions':raw.copy()}
    submissions=[]
    def request(url,token,path,**kwargs):
        assert path.endswith('/start');body=kwargs['body'];submissions.append(body)
        assert body['binary_gripper'] is True
        assert body['binary_gripper_close_wait'] is True
        sent=np.array(body['actions'])
        np.testing.assert_array_equal(sent[:,:5],raw[:,:5])
        assert sent[:,5].tolist()==[0]*8+[1]*2
        return {'service_epoch':'test-epoch','operation_id':body['request_id'],
            'status':'succeeded','motion_batches_sent':12,'actions_sent':10,
            'gripper_close_motion_batches_sent':2,'binary_gripper_close_wait':True,
            'gripper_close_confirmations':1,'gripper_completion':'closed_feedback_stable',
            'state_counts':state.tolist(),'error_counts':[0]*6}
    monkeypatch.setattr(remote_wire,'request',request)
    log=tmp_path/'binary.jsonl'
    result=run(cfg,'test',1,log,execute=True,client=C(),policy=p)
    assert result['completed_steps']==1 and len(submissions)==1
    events=[json.loads(line) for line in log.read_text().splitlines()]
    mapping=next(e for e in events if e['event']=='gripper_binary_mapping')
    assert mapping['raw_gripper_counts'][-1]==2822.123291015625
    assert mapping['mapped_endpoint_counts']==[1197]*8+[2717]*2
    assert next(e for e in events if e['event']=='send_attempt')['gripper_encoding']=='binary_labels'


def test_binary_threshold_uses_raw_counts_and_equal_threshold_closes():
    from nexarm_pi05.chunk_control import binary_gripper_targets
    cfg=load_config(ROOT/'configs/server.execute.json')
    raw=np.full((6,6),2000.)
    raw[:,5]=[-100.,1956.9,1957.,1957.1,2822.123,5000.]
    targets,wire=binary_gripper_targets(raw,cfg['control']['binary_gripper'])
    assert wire[:,5].tolist()==[0,0,1,1,1,1]
    assert targets[:,5].tolist()==[1197,1197,2717,2717,2717,2717]
    np.testing.assert_array_equal(targets[:,:5],raw[:,:5])
    assert raw[-1,5]==5000.


@pytest.mark.parametrize('failure',['unsupported','endpoint_mismatch','endpoint_bounds'])
def test_binary_device_contract_is_checked_before_reset(monkeypatch,capsys,failure):
    from nexarm_pi05 import chunk_control,initialize
    act_modules({})
    from nexarm_act import remote_wire
    health=BinaryClient().connect()
    health.update(ok=True,hardware_connected=True,simulation_only=False,fault=None)
    if failure=='unsupported':health['pi_chunk']['binary_gripper_supported']=False
    if failure=='endpoint_mismatch':health['pi_chunk']['binary_gripper']['closed_count']=2805
    if failure=='endpoint_bounds':health['safety']['upper'][5]=2600
    monkeypatch.setattr(remote_wire,'token_file',lambda _: 'test-token')
    monkeypatch.setattr(remote_wire,'request',lambda *a,**k:health)
    def forbidden(*a,**k):raise AssertionError('reset/model/control before endpoint verification')
    monkeypatch.setattr(initialize,'main',forbidden)
    monkeypatch.setattr(chunk_control,'WebsocketPolicy',forbidden)
    assert chunk_control.main(['--config',str(Path(__file__).resolve().parents[1]/'configs/server.execute.json'),'--execute','--steps','1'])==1
    assert 'binary gripper endpoints' in capsys.readouterr().out


@pytest.mark.parametrize('axis,goal,message',[(3,3200.,'outside joint bounds'),(0,2800.,'配置步长')])
def test_binary_gripper_keeps_arm_bounds_and_step_checks(tmp_path,monkeypatch,axis,goal,message):
    cfg=load_config(ROOT/'configs/server.execute.json');act_modules(cfg)
    from nexarm_act import remote_wire
    raw=np.full((10,6),2050.);raw[:,5]=2822.;raw[0,axis]=goal
    p=Policy();p.infer=lambda _: {'actions':raw}
    def forbidden(*a,**k):raise AssertionError('invalid arm target submitted')
    monkeypatch.setattr(remote_wire,'request',forbidden)
    with pytest.raises(RuntimeError,match=message):
        run(cfg,'test',1,tmp_path/'invalid-arm.jsonl',execute=True,client=BinaryClient(),policy=p)


@pytest.mark.parametrize('change',[{'threshold_counts':float('nan')},{'threshold_counts':1197},
    {'threshold_counts':2717},{'open_count':3000},{'closed_count':5000}])
def test_invalid_binary_gripper_configuration_is_rejected(change):
    from nexarm_pi05.config import validate
    cfg=load_config(ROOT/'configs/server.execute.json')
    cfg['control']['binary_gripper'].update(change)
    with pytest.raises(ValueError,match='binary_gripper'):
        validate(cfg)


def test_binary_shadow_logs_mapping_and_never_submits(tmp_path,monkeypatch):
    cfg=load_config(ROOT/'configs/server.execute.json');act_modules(cfg)
    from nexarm_act import remote_wire
    def forbidden(*a,**k):raise AssertionError('shadow submitted control')
    monkeypatch.setattr(remote_wire,'request',forbidden)
    result=run(cfg,'test',1,tmp_path/'shadow.jsonl',client=BinaryClient(),policy=Policy())
    assert result['submitted_operations']==result['confirmed_wire_batches']==0
    assert 'gripper_binary_mapping' in (tmp_path/'shadow.jsonl').read_text()


def test_old_device_without_close_wait_is_rejected_before_reset(monkeypatch,capsys):
    from nexarm_pi05 import chunk_control,initialize
    act_modules({})
    from nexarm_act import remote_wire
    health=BinaryClient().connect()
    health.update(ok=True,hardware_connected=True,simulation_only=False,fault=None)
    health['pi_chunk'].pop('binary_gripper_close_wait')
    monkeypatch.setattr(remote_wire,'token_file',lambda _: 'test-token')
    monkeypatch.setattr(remote_wire,'request',lambda *a,**k:health)
    def forbidden(*a,**k):raise AssertionError('old device must not reset or run')
    monkeypatch.setattr(initialize,'main',forbidden)
    monkeypatch.setattr(chunk_control,'run',forbidden)
    assert chunk_control.main(['--config',str(Path(__file__).resolve().parents[1]/'configs/server.execute.json'),'--execute','--steps','1'])==1
    assert 'v21' in capsys.readouterr().out


def test_success_without_required_closure_confirmation_never_starts_next_chunk(tmp_path,monkeypatch):
    cfg=load_config(ROOT/'configs/server.execute.json');act_modules(cfg)
    from nexarm_act import remote_wire
    raw=np.full((10,6),2050.);raw[:,5]=2822.
    p=Policy();p.infer=lambda _: {'actions':raw}
    paths=[]
    def request(url,token,path,**kwargs):
        paths.append(path)
        if path.endswith('/start'):
            return {'service_epoch':'test-epoch','operation_id':kwargs['body']['request_id'],
                'status':'succeeded','actions_sent':10,'motion_batches_sent':10,
                'binary_gripper_close_wait':True,'gripper_close_confirmations':0}
        return {'armed':False}
    monkeypatch.setattr(remote_wire,'request',request)
    with pytest.raises(RuntimeError,match='未确认夹爪闭合读数稳定'):
        run(cfg,'test',3,tmp_path/'missing-confirmation.jsonl',execute=True,client=BinaryClient(),policy=p)
    assert sum(path.endswith('/start') for path in paths)==1
    assert paths[-1]=='/v1/deploy/disarm'


class RefreshingClient(Client):
    def __init__(self):
        super().__init__();self.observations=0
    def observe(self):
        self.observations+=1
        image,state,meta,elapsed=super().observe()
        meta['observation_token']=f'snapshot-{self.observations}'
        return image,state,meta,elapsed


class RefreshingPolicy(Policy):
    def __init__(self):self.inferences=0
    def infer(self,payload):
        self.inferences+=1
        return {'actions':np.full((10,6),2048+self.inferences,dtype=float)}


def successful_chunk(body):
    return {'service_epoch':'test-epoch','operation_id':body['request_id'],'status':'succeeded',
        'motion_batches_sent':10,'state_counts':[2050]*6,'error_counts':[0]*6}


@pytest.mark.parametrize('reason',['action chunk inference observation expired',
                                  'action input expired during durable audit'])
def test_explicit_expiry_409_refreshes_images_state_policy_and_operation(tmp_path,monkeypatch,reason):
    cfg=raw_config();hw=act_modules(cfg)
    from nexarm_act import remote_wire
    client=RefreshingClient();policy=RefreshingPolicy();requests=[]
    def request(url,token,path,**kwargs):
        assert path.endswith('/start')  # No cancel/disarm for a rejected start.
        requests.append(kwargs['body'])
        if len(requests)==1:
            raise hw.HardwareError(reason+'：/v1/deploy/pi-chunk/start (HTTP 409)')
        return successful_chunk(kwargs['body'])
    monkeypatch.setattr(remote_wire,'request',request)
    result=run(cfg,'test',1,tmp_path/'refresh.jsonl',execute=True,client=client,policy=policy)
    assert client.observations==policy.inferences==len(requests)==2
    assert requests[0]['observation_token']=='snapshot-1'
    assert requests[1]['observation_token']=='snapshot-2'
    assert requests[0]['actions']!=requests[1]['actions']
    assert requests[0]['request_id']!=requests[1]['request_id']
    assert result['completed_steps']==1 and result['observation_refreshes']==1
    assert result['confirmed_wire_batches']==10


def test_repeated_expiry_stops_after_two_refreshes_without_cancel_or_replaying(tmp_path,monkeypatch):
    cfg=raw_config();hw=act_modules(cfg)
    from nexarm_act import remote_wire
    client=RefreshingClient();policy=RefreshingPolicy();requests=[]
    def request(url,token,path,**kwargs):
        assert path.endswith('/start');requests.append(kwargs['body'])
        raise hw.HardwareError('action chunk inference observation expired：/v1/deploy/pi-chunk/start (HTTP 409)')
    monkeypatch.setattr(remote_wire,'request',request)
    with pytest.raises(RuntimeError,match='观测持续过期'):
        run(cfg,'test',1,tmp_path/'expiry.jsonl',execute=True,client=client,policy=policy)
    assert client.observations==policy.inferences==len(requests)==3
    assert len({r['observation_token'] for r in requests})==3
    events=[json.loads(line) for line in (tmp_path/'expiry.jsonl').read_text().splitlines()]
    assert events[-1]['completed_steps']==events[-1]['confirmed_wire_batches']==0


@pytest.mark.parametrize('message',[
    'action chunk inference observation expired：/v1/deploy/pi-chunk/start (HTTP 500)',
    'action chunk target too far from measured feedback：/v1/deploy/pi-chunk/start (HTTP 409)',
    'action chunk inference observation expired：/v1/deploy/pi-chunk/heartbeat (HTTP 409)',
])
def test_other_http_errors_never_refresh_or_retry_start(tmp_path,monkeypatch,message):
    cfg=raw_config();hw=act_modules(cfg)
    from nexarm_act import remote_wire
    client=RefreshingClient();requests=[]
    def request(url,token,path,**kwargs):
        requests.append(path)
        if path.endswith('/start'):raise hw.HardwareError(message)
        return {'armed':False}
    monkeypatch.setattr(remote_wire,'request',request)
    with pytest.raises(hw.HardwareError,match='action chunk'):
        run(cfg,'test',1,tmp_path/'failure.jsonl',execute=True,client=client,policy=Policy())
    assert client.observations==1
    assert sum(p.endswith('/start') for p in requests)==1
    assert requests[-1]=='/v1/deploy/disarm'


@pytest.mark.parametrize('delayed_event',['inference','send_attempt'])
def test_pre_submit_clock_includes_post_inference_logging(tmp_path,monkeypatch,delayed_event):
    from nexarm_pi05 import chunk_control
    cfg=raw_config();act_modules(cfg)
    from nexarm_act import remote_wire
    now=[0.];delayed=[False];requests=[]
    original=chunk_control.log_event
    def slow_log(handle,event):
        original(handle,event)
        if event['event']==delayed_event and not delayed[0]:
            now[0]+=2.1;delayed[0]=True
    monkeypatch.setattr(chunk_control,'log_event',slow_log)
    def request(url,token,path,**kwargs):
        assert path.endswith('/start');requests.append(kwargs['body'])
        return successful_chunk(kwargs['body'])
    monkeypatch.setattr(remote_wire,'request',request)
    client=RefreshingClient();policy=RefreshingPolicy()
    result=run(cfg,'test',1,tmp_path/'slow-log.jsonl',execute=True,client=client,policy=policy,clock=lambda:now[0])
    assert result['completed_steps']==1 and result['observation_refreshes']==1
    assert client.observations==policy.inferences==2
    assert len(requests)==1 and requests[0]['observation_token']=='snapshot-2'
    assert requests[0]['actions'][0][0]==2050


def test_disk_sync_is_outside_live_observation_and_submit_window(tmp_path,monkeypatch):
    from nexarm_pi05 import chunk_control
    cfg=raw_config();act_modules(cfg)
    from nexarm_act import remote_wire
    fresh=[False];now=[0.];syncs=[]
    class FreshClient(Client):
        def observe(self):
            fresh[0]=True
            return super().observe()
    def fsync(fd):
        assert not fresh[0], 'fsync consumed the live observation deadline'
        now[0]+=5.;syncs.append(fd)
    def request(url,token,path,**kwargs):
        assert path.endswith('/start') and fresh[0]
        fresh[0]=False
        return successful_chunk(kwargs['body'])
    monkeypatch.setattr(chunk_control.os,'fsync',fsync)
    monkeypatch.setattr(remote_wire,'request',request)
    result=run(cfg,'test',2,tmp_path/'sync.jsonl',execute=True,client=FreshClient(),policy=Policy(),clock=lambda:now[0])
    assert result['completed_steps']==2 and result['observation_refreshes']==0
    assert len(syncs)==3  # Before each observation and at exit.
