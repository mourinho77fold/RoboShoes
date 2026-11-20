import json
from pathlib import Path
import struct
from uuid import uuid4
import numpy as np
import pytest

from nexarm_act.factory_control import FactoryController
from nexarm_act.hardware import SafetyError
from nexarm_act.policy_chunk import PolicyChunkExecutor

ROOT=Path(__file__).resolve().parents[2]/"local_control/tests/fixtures"

class Transport:
    def __init__(self,timer,follow=True):
        self.state=[2016,2342,1804,3063,1995,1197];self.writes=[];self.timer=timer;self.follow=follow
    def feedback(self):
        return {'command':11,'servo_units':'raw_counts','servo_positions':self.state.copy(),
            'raw_args_hex':struct.pack('<12h',*([0]*6+self.state)).hex()}
    def write(self,payload,**kwargs):
        target=[struct.unpack('<BBHHH',payload[i*14+5:i*14+13])[2] for i in range(6)]
        self.writes.append((self.timer[0],target))
        if self.follow:self.state=target

def setup():
    cfg=json.loads((ROOT/'configs/deploy.factory.local.json').read_text());timer=[10.]
    t=Transport(timer);c=FactoryController(cfg,t,allow_motion=True,leader_off=True,skip_commissioning=True,clock=lambda:timer[0])
    w=PolicyChunkExecutor(c,cfg['pi_control'],enabled=True)
    token=c.remember(1,timer[0],timer[0],np.array(t.state))
    actions=(np.array(t.state)[None,:]+np.arange(1,11)[:,None]).tolist()
    body={'request_id':uuid4().hex,'service_epoch':c.epoch,'observation_token':token,'actions':actions}
    return c,t,timer,w,body

def test_complete_chunk_sent_in_order_at_30hz_without_settle_waits():
    c,t,timer,w,b=setup();timer[0]+=.6
    w.start(b,launch_worker=False)
    for _ in range(11):
        timer[0]=max(timer[0],w.due)
        result=w.tick()
    assert result['status']=='succeeded' and result['actions_sent']==10 and not result['pose_reached']
    assert [target for _,target in t.writes]==b['actions']
    assert np.allclose(np.diff([stamp for stamp,_ in t.writes]),1/30)
    assert not c.fault and c.lease is None and not c.reset_active
    assert c.config['safety']['validated_on_hardware'] is False and c.config['calibration_id'] is None

@pytest.mark.parametrize('failure',['disabled','shape','nan','bounds','step','epoch','stale','motion','leader'])
def test_invalid_chunk_never_sends(failure):
    c,t,timer,w,b=setup()
    if failure=='disabled':w.enabled=False
    if failure=='shape':b['actions']=b['actions'][:1]
    if failure=='nan':b['actions'][0][0]=float('nan')
    if failure=='bounds':b['actions'][5][0]=4096
    if failure=='step':b['actions'][5][0]+=700
    if failure=='epoch':b['service_epoch']='other'
    if failure=='stale':timer[0]+=2.1
    if failure=='motion':c.allow_motion=False
    if failure=='leader':c.leader_off=False
    with pytest.raises((SafetyError,ValueError)):w.start(b,launch_worker=False)
    assert not t.writes

def test_lost_heartbeat_or_cancel_stops_remaining_frames():
    for cancel in (True,False):
        c,t,timer,w,b=setup();w.start(b,launch_worker=False);w.tick()
        if cancel:w.cancel()
        else:timer[0]+=1.1
        assert w.tick()['status']=='cancelled' and len(t.writes)==1

def test_no_burst_on_stalled_worker():
    c,t,timer,w,b=setup();w.start(b,launch_worker=False);w.tick()
    timer[0]+=.3
    assert w.tick()['status']=='failed' and len(t.writes)==1

def test_feedback_may_lag_and_chunk_success_does_not_claim_pose_reached():
    c,t,timer,w,b=setup();t.follow=False;w.start(b,launch_worker=False)
    for _ in range(11):timer[0]=max(timer[0],w.due);result=w.tick()
    assert result['status']=='succeeded' and not result['pose_reached']
    assert result['error_counts']==[10.]*6

def test_partial_serial_failure_is_not_retried():
    c,t,timer,w,b=setup();w.start(b,launch_worker=False)
    def fail(*args,**kwargs):raise OSError('ambiguous serial write')
    t.write=fail
    assert w.tick()['status']=='failed' and c.fault
    assert w.tick()['actions_sent']==0
    with pytest.raises(SafetyError,match='faulted'):
        c.arm(scope='initial_pose')
    assert not c.reset_required


def tracking_stopped_chunk():
    c,t,timer,w,b=setup();t.follow=False
    for i,action in enumerate(b['actions']):action[5]=t.state[5]+60*i
    w.start(b,launch_worker=False)
    for _ in range(10):
        timer[0]=max(timer[0],w.due);result=w.tick()
    assert result['status']=='failed' and result['actions_sent']==9
    assert 'frame 10/10, axis 6' in result['reason']
    assert c.fault is None and c.reset_required and c.lease is None
    assert c.last_tracking_stop['operation_id']==b['request_id']
    assert w.tick()['actions_sent']==9 and len(t.writes)==9
    return c,t,timer,w


def test_tracking_stop_allows_only_explicit_reset_and_does_not_replay_failed_chunk():
    from nexarm_act.factory_reset import InitialPoseReturn,load_initial_pose
    from nexarm_act.local_deploy import DeploySource
    from types import SimpleNamespace
    c,t,timer,w=tracking_stopped_chunk()
    for scope in ('policy','policy_step','policy_chunk'):
        with pytest.raises(SafetyError,match='reset required'):c.arm(scope=scope)
    health=DeploySource(c,SimpleNamespace(close=lambda:None),policy_chunker=w).health()
    assert health['fault'] is None and health['reset_required']
    assert health['last_tracking_stop']==c.last_tracking_stop
    pose,digest=load_initial_pose(ROOT/'configs/initial_pose.episode0.json')
    r=InitialPoseReturn(c,pose,digest)
    def body():
        return {'request_id':uuid4().hex,'service_epoch':c.epoch,
                'pose_id':pose['pose_id'],'pose_sha256':digest}
    r.start(body(),launch_worker=False)
    assert len(t.writes)==9 and c.reset_required
    r.cancel()
    assert c.reset_required and not c.fault
    t.follow=True;r.start(body(),launch_worker=False)
    for _ in range(200):
        timer[0]+=.1
        r.heartbeat({'service_epoch':c.epoch,'operation_id':r.operation['operation_id']})
        result=r.tick()
        if result['status']!='running':break
    assert result['status']=='succeeded' and result['pose_reached']
    assert not c.fault and not c.reset_required and c.lease is None
    assert w.status()['status']=='failed' and w.status()['actions_sent']==9
    previous=len(t.writes);w.tick();assert len(t.writes)==previous
    c.arm(scope='policy_chunk');c.disarm()


@pytest.mark.parametrize('failure',['bounds','feedback','scheduler'])
def test_other_failures_still_latch_hardware_fault(failure):
    c,t,timer,w,b=setup();w.start(b,launch_worker=False);w.tick()
    timer[0]=w.due
    if failure=='bounds':t.state[0]=4096
    if failure=='feedback':
        def fail():raise OSError('feedback unavailable')
        t.feedback=fail
    if failure=='scheduler':timer[0]+=.3
    assert w.tick()['status']=='failed' and c.fault and not c.reset_required
    assert len(t.writes)==1
    with pytest.raises(SafetyError,match='faulted'):c.arm(scope='initial_pose')

@pytest.mark.parametrize('paced', [False,True])
@pytest.mark.parametrize('route',['action-chunk','pi-chunk'])
def test_http_chunk_full_execution_and_feedback_route(tmp_path,paced,route):
    import threading
    from types import SimpleNamespace
    from nexarm_act.local_deploy import DeploySource,make_server
    from nexarm_act.remote_wire import request
    c,t,timer,w,b=setup()
    if paced:b['gripper_feedback_pacing']=True
    source=DeploySource(c,SimpleNamespace(close=lambda:None),policy_chunker=w)
    server=make_server(source,'test-token',port=0)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    url=f'http://127.0.0.1:{server.server_address[1]}'
    try:
        with pytest.raises(Exception):request(url,'wrong-token',f'/v1/deploy/{route}/start',body=b)
        assert not t.writes
        result=request(url,'test-token',f'/v1/deploy/{route}/start',body=b)
        op=result['operation_id']
        # HTTP owns the worker; let its due timestamp become ready on each tick.
        for _ in range(14):
            timer[0]=max(timer[0],w.due);w.tick()
        result=request(url,'test-token',f'/v1/deploy/{route}/heartbeat',body={
            'request_id':uuid4().hex,'service_epoch':c.epoch,'operation_id':op})
        assert result['status']=='succeeded' and result['actions_sent']==10
        assert len(t.writes)==10
    finally:
        w.close();server.shutdown();server.server_close();thread.join(timeout=2)


def slow_gripper_replay(paced, rate=150):
    c,t,timer,w,b=setup()
    t.follow=False
    t.state=[1813,1688,1706,2404,1858,1494]
    token=c.remember(2,timer[0],timer[0],np.array(t.state))
    b['observation_token']=token
    grips=[1339,1361,1479,1579,1754,1764,1815,1907,2030,2175]
    b['actions']=[[1810,1691,1704,2395,1857,g] for g in grips]
    if paced:b['gripper_feedback_pacing']=True
    w.start(b,launch_worker=False)
    last=timer[0];grip=float(t.state[5]);commanded=t.state.copy()
    def advance():
        nonlocal last,grip,commanded
        timer[0]=max(timer[0],w.due)
        if t.writes:commanded=t.writes[-1][1]
        delta=commanded[5]-grip
        grip+=np.sign(delta)*min(abs(delta),rate*(timer[0]-last))
        last=timer[0]
        t.state=commanded[:5]+[int(round(grip))]
        return w.tick()
    return c,t,timer,w,b,advance


@pytest.mark.parametrize('paced',[False,True])
def test_act_17_targets_with_simulated_slow_gripper_fixed_fails_and_pacing_finishes(paced):
    c,t,timer,w,b,advance=slow_gripper_replay(paced)
    for _ in range(500):
        result=advance()
        if result['status']!='running':break
        w.heartbeat({'service_epoch':c.epoch,'operation_id':result['operation_id']})
    if paced:
        assert result['status']=='succeeded' and result['gripper_reached'] is True
        assert len(t.writes)==10 and [a for _,a in t.writes]==b['actions']
        assert abs(result['error_counts'][5])<=20 and result['gripper_wait_s']>0
        assert not result['pose_reached'] and c.fault is None
        assert all(y[0]-x[0]>=1/30-1e-8 for x,y in zip(t.writes,t.writes[1:]))
    else:
        assert result['status']=='failed' and len(t.writes)==8
        assert 'frame 9/10, axis 6' in result['reason'] and 'limit 512' in result['reason']
    assert c.lease is None and not c.reset_active


def test_paced_gripper_stall_times_out_without_rewrites():
    c,t,timer,w,b,advance=slow_gripper_replay(True,rate=0)
    for _ in range(300):
        result=advance()
        if result['status']!='running':break
        w.heartbeat({'service_epoch':c.epoch,'operation_id':result['operation_id']})
    assert result['status']=='failed' and 'gripper stalled' in result['reason']
    assert len(t.writes)==8 and c.fault and c.lease is None
    assert w.tick()['actions_sent']==8


@pytest.mark.parametrize('paced',[False,True])
def test_exact_recorded_feedback_fails_at_602_counts_or_waits_without_write(paced):
    c,t,timer,w,b,advance=slow_gripper_replay(paced)
    for measured in [1510,1510,1535,1541,1549,1551,1555,1561,1566,1573]:
        timer[0]=max(timer[0],w.due);t.state[5]=measured;result=w.tick()
    assert len(t.writes)==9
    if paced:
        assert result['status']=='running' and result['waiting_for_gripper']
        timer[0]=w.due;t.state[5]=1700;w.tick()
        assert len(t.writes)==10 and t.writes[-1][1][5]==2175
        for _ in range(3):
            timer[0]=w.due;t.state[5]=2175;result=w.tick()
        assert result['status']=='succeeded' and result['gripper_reached']
        assert c.fault is None
    else:
        assert result['status']=='failed' and 'error 602, limit 512' in result['reason']


def test_pacing_final_gripper_wait_keeps_heartbeat_and_cancel_effective():
    for cancel in (True,False):
        c,t,timer,w,b=setup();t.follow=False
        for action in b['actions']:action[5]+=100
        b['gripper_feedback_pacing']=True;w.start(b,launch_worker=False)
        for _ in range(11):
            timer[0]=max(timer[0],w.due);result=w.tick()
        assert result['status']=='running' and result['waiting_for_gripper']
        if cancel:w.cancel()
        else:timer[0]+=1.1
        assert w.tick()['status']=='cancelled' and len(t.writes)==10
        assert c.lease is None and not c.reset_active


def test_gripper_pacing_does_not_excuse_another_axis_tracking_error():
    c,t,timer,w,b=setup();b['gripper_feedback_pacing']=True;t.follow=False
    w.start(b,launch_worker=False);w.tick()
    t.state[1]-=600;timer[0]=w.due
    result=w.tick()
    assert result['status']=='failed' and 'axis 2' in result['reason']
    assert len(t.writes)==1


def test_invalid_pacing_request_does_not_arm_or_send():
    c,t,timer,w,b=setup();b['gripper_feedback_pacing']='yes'
    with pytest.raises(ValueError,match='boolean required'):w.start(b,launch_worker=False)
    assert c.lease is None and not t.writes


def test_pacing_total_wait_is_bounded_even_with_slow_progress():
    c,t,timer,w,b=setup();t.follow=False
    for action in b['actions']:action[5]+=400
    b['gripper_feedback_pacing']=True;w.start(b,launch_worker=False)
    for _ in range(11):
        timer[0]=max(timer[0],w.due);result=w.tick()
    assert result['waiting_for_gripper'] and len(t.writes)==10
    last=timer[0]
    for _ in range(80):
        timer[0]+=.1;t.state[5]+=1
        w.heartbeat({'service_epoch':c.epoch,'operation_id':result['operation_id']})
        result=w.tick()
        if result['status']!='running':break
    assert result['status']=='failed' and 'wait timeout' in result['reason']
    assert len(t.writes)==10 and c.lease is None


@pytest.mark.parametrize('error',[20,21,-21,26,-26,27,100])
def test_final_gripper_plateau_keeps_strict_and_settled_results_distinct(error):
    c,t,timer,w,b=setup();t.follow=False
    t.state[5]=2668
    token=c.remember(2,timer[0],timer[0],np.array(t.state))
    b['observation_token']=token
    for action in b['actions']:action[5]=2668+error
    b['gripper_feedback_pacing']=True;w.start(b,launch_worker=False)
    for _ in range(10):
        timer[0]=max(timer[0],w.due);w.tick()
    final_written=timer[0]
    for _ in range(160):
        timer[0]=max(timer[0],w.due)
        w.heartbeat({'service_epoch':c.epoch,'operation_id':b['request_id']})
        result=w.tick()
        if result['status']!='running':break
    assert len(t.writes)==10 and [a for _,a in t.writes]==b['actions']
    assert c.lease is None and not c.reset_active
    if abs(error)<=20:
        assert result['status']=='succeeded' and result['gripper_reached']
        assert not result['gripper_settled']
    elif abs(error)<=26:
        assert result['status']=='succeeded' and not result['gripper_reached']
        assert result['gripper_settled'] and result['gripper_completion']=='near_target_settled'
        assert result['gripper_error_counts']==error and result['error_counts'][5]==error
        assert timer[0]-final_written>=.5 and c.fault is None
        assert not result['pose_reached']
    else:
        assert result['status']=='failed' and 'gripper stalled' in result['reason']
        assert c.fault and not result['gripper_settled']


def test_near_target_settling_restarts_when_feedback_leaves_band():
    c,t,timer,w,b=setup();b['gripper_feedback_pacing']=True
    w.start(b,launch_worker=False)
    for _ in range(10):timer[0]=max(timer[0],w.due);w.tick()
    target=int(w.targets[-1,5])
    for measured in [target-21]*10+[target-27]+[target-21]*10:
        timer[0]=w.due;t.state[5]=measured
        w.heartbeat({'service_epoch':c.epoch,'operation_id':b['request_id']})
        result=w.tick()
        assert result['status']=='running'
    for _ in range(12):
        timer[0]=w.due
        w.heartbeat({'service_epoch':c.epoch,'operation_id':b['request_id']})
        result=w.tick()
        if result['status']!='running':break
    assert result['status']=='succeeded' and result['gripper_settled']
    assert len(t.writes)==10
