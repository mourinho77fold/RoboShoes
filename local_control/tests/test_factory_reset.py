"""Reset acceptance uses simulated transport only; no real device access."""
import hashlib
import io
import json
from pathlib import Path
import struct
import threading
import time
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

from nexarm_act.factory_control import FactoryController
from nexarm_act.factory_reset import InitialPoseReturn,load_initial_pose
from nexarm_act.hardware import HardwareError,SafetyError
from nexarm_act.local_deploy import DeploySource,make_server
from nexarm_act.run_factory_act import DeployClient,prepare_policy_test,return_to_initial_pose

ROOT=Path(__file__).resolve().parents[2]/"local_control/tests/fixtures"


class SimulatedSerial:
    def __init__(self,state,follow=True,fail=False):
        self.state=[int(v) for v in state];self.writes=[];self.follow=follow;self.fail=fail
    def feedback(self):
        return {'command':11,'servo_units':'raw_counts','servo_positions':self.state.copy(),
                'raw_args_hex':struct.pack('<12h',*([0]*6+self.state)).hex()}
    def write(self,payload,**kwargs):
        self.writes.append(payload)
        if self.fail:raise HardwareError('ambiguous partial write')
        if self.follow:
            self.state=[struct.unpack('<BBHHH',payload[i*14+5:i*14+13])[2] for i in range(6)]
    def close(self):pass


def setup_reset(*,offset=20,follow=True,fail=False,audit_path=None,segmented=False):
    cfg=json.loads((ROOT/'configs/deploy.factory.local.json').read_text())
    cfg['safety']['validated_on_hardware']=True;cfg['calibration_id']='TEST-SIMULATION-ONLY'
    pose,digest=load_initial_pose(ROOT/'configs/initial_pose.episode0.json')
    if not segmented:
        pose['reset'].update(strategy='incremental',control_hz=20,tolerance_counts=[5]*6)
    transport=SimulatedSerial(np.array(pose['target_counts'])+offset,follow=follow,fail=fail)
    timer=[10.]
    controller=FactoryController(cfg,transport,allow_motion=True,leader_off=True,clock=lambda:timer[0],audit_path=audit_path)
    resetter=InitialPoseReturn(controller,pose,digest)
    body={'request_id':uuid4().hex,'service_epoch':controller.epoch,'pose_id':pose['pose_id'],'pose_sha256':digest}
    return controller,transport,timer,resetter,body


def heartbeat_body(c,r):
    return {'request_id':uuid4().hex,'service_epoch':c.epoch,'operation_id':r.operation['operation_id']}


def step(c,timer,r):
    timer[0]+=1/r.settings['control_hz']
    r.heartbeat(heartbeat_body(c,r))
    return r.tick()


def test_segmented_reset_exceeds_small_command_deadband_without_changing_policy_limits():
    c,t,timer,r,body=setup_reset(offset=np.array([300,300,300,-300,300,300]),follow=False,segmented=True)
    original=list(c.config['safety']['max_step'])
    def write(payload,**kwargs):
        target=np.array([struct.unpack('<BBHHH',payload[i*14+5:i*14+13])[2] for i in range(6)])
        delta=target-np.array(t.state)
        assert np.all(np.abs(delta)<=100)
        t.state=(target-np.sign(delta)*np.array([3,15,15,5,5,4])).astype(int).tolist()
        t.writes.append(payload)
    t.write=write;r.start(body,launch_worker=False)
    for _ in range(100):
        result=step(c,timer,r)
        if result['status']!='running':break
    assert result['status']=='succeeded' and result['pose_reached']
    assert np.all(np.abs(np.array(t.state)-r.target)<=r.tolerance)
    assert c.config['safety']['max_step']==original


def test_segmented_reset_holds_each_waypoint_and_reaches_loaded_joint_tolerance():
    c,t,timer,r,body=setup_reset(offset=np.array([300,300,300,-300,300,300]),follow=False,segmented=True)
    pending=[]
    def write(payload,**kwargs):
        target=np.array([struct.unpack('<BBHHH',payload[i*14+5:i*14+13])[2] for i in range(6)])
        assert np.all(np.abs(target-np.array(t.state))<=100)
        pending[:]=[timer[0],target];t.writes.append(payload)
    t.write=write;r.start(body,launch_worker=False)
    for _ in range(150):
        if pending and timer[0]-pending[0]>=1.5:
            t.state=(pending[1]+np.array([0,15,15,5,5,4])).astype(int).tolist();pending.clear()
        previous=len(t.writes);result=step(c,timer,r)
        if pending and timer[0]-pending[0]<1.4:assert len(t.writes)<=previous+1
        if result['status']!='running':break
    assert result['status']=='succeeded' and result['pose_reached']
    assert np.all(np.abs(np.array(t.state)-r.target)<=r.tolerance)
    assert c.config['safety']['max_step']==[12]*6 and not c.fault


def test_segmented_reset_heartbeat_cancel_and_out_of_corridor_stop_new_commands():
    c,t,timer,r,body=setup_reset(offset=np.array([300,300,300,-300,300,300]),follow=False,segmented=True)
    r.start(body,launch_worker=False)
    for _ in range(8):
        step(c,timer,r)
        if t.writes:break
    assert len(t.writes)==1
    t.state[0]+=30
    result=step(c,timer,r)
    assert result['status']=='failed' and 'corridor' in result['reason'] and len(t.writes)==1
    assert c.reset_required and c.fault is None
    with pytest.raises(SafetyError,match='explicit initial-pose reset required'):
        c.arm(scope='policy_chunk')
    c,t,timer,r,body=setup_reset(offset=np.array([300,300,300,-300,300,300]),follow=False,segmented=True)
    r.start(body,launch_worker=False)
    for _ in range(8):
        step(c,timer,r)
        if t.writes:break
    timer[0]+=1.1
    assert r.tick()['status']=='cancelled' and len(t.writes)==1


def test_reset_gripper_transient_holds_existing_target_then_resumes_without_replay():
    initial=np.array([2026,1641,1685,2217,2092,2503])
    pose,_=load_initial_pose(ROOT/'configs/initial_pose.episode0.json')
    c,t,timer,r,body=setup_reset(offset=initial-np.array(pose['target_counts']),
                               follow=False,segmented=True)
    r.start(body,launch_worker=False)
    for _ in range(10):
        result=step(c,timer,r)
        if t.writes:break
    assert len(t.writes)==1
    target=np.array([struct.unpack('<BBHHH',t.writes[0][i*14+5:i*14+13])[2] for i in range(6)])
    assert target[5]==2403
    t.state=target.tolist();t.state[5]=2541
    result=step(c,timer,r)
    assert result['status']=='running' and result['waiting_for_gripper_transient']
    assert result['waiting_for_feedback'] and len(t.writes)==1 and c.fault is None
    # Arrival at the original waypoint resolves the transient; no replay or
    # command advancing from the reverse reading is allowed.
    t.state=target.tolist();t.follow=True
    for _ in range(100):
        result=step(c,timer,r)
        if result['status']!='running':break
    assert result['status']=='succeeded' and not c.reset_required and not c.fault
    assert not result['waiting_for_gripper_transient']
    next_target=np.array([struct.unpack('<BBHHH',t.writes[1][i*14+5:i*14+13])[2] for i in range(6)])
    assert next_target[5]==2303


@pytest.mark.parametrize('failure',['persistent','bounds','serial','heartbeat','cancel'])
def test_reset_gripper_transient_cannot_silence_faults_or_advance_targets(failure):
    c,t,timer,r,b=setup_reset(offset=np.array([0,0,0,0,0,1309]),follow=False,segmented=True)
    r.start(b,launch_worker=False)
    for _ in range(10):
        result=step(c,timer,r)
        if t.writes:break
    assert len(t.writes)==1
    t.state[5]+=38
    result=step(c,timer,r)
    assert result['waiting_for_gripper_transient'] and result['status']=='running'
    if failure=='bounds':
        t.state[5]=2806;result=step(c,timer,r)
    elif failure=='serial':
        def fail():raise HardwareError('injected feedback failure')
        t.feedback=fail;result=step(c,timer,r)
    elif failure=='heartbeat':
        timer[0]+=1.1;result=r.tick()
    elif failure=='cancel':result=r.cancel(heartbeat_body(c,r))
    else:
        for _ in range(60):
            result=step(c,timer,r)
            if result['status']!='running':break
        assert result['status']=='failed' and 'waypoint not reached' in result['reason']
        assert c.reset_required and not c.fault
    assert result['status'] in ('failed','cancelled') and len(t.writes)==1
    if failure in ('bounds','serial'):assert c.fault
    assert c.lease is None
    r.tick();assert len(t.writes)==1
    if failure=='persistent':
        with pytest.raises(SafetyError,match='explicit initial-pose reset required'):
            c.arm(scope='policy_chunk')
        # A fresh explicit reset is allowed without a device-service restart.
        t.follow=True;b=dict(b,request_id=uuid4().hex)
        result=r.start(b,launch_worker=False)
        assert result['status']=='running' and len(t.writes)==1
        for _ in range(200):
            result=step(c,timer,r)
            if result['status']!='running':break
        assert result['status']=='succeeded' and not c.reset_required and not c.fault


def test_segmented_loaded_joint_can_advance_intermediate_but_final_error_is_reported():
    c,t,timer,r,body=setup_reset(offset=np.array([0,300,-300,-300,0,0]),follow=False,segmented=True)
    def write(payload,**kwargs):
        target=np.array([struct.unpack('<BBHHH',payload[i*14+5:i*14+13])[2] for i in range(6)])
        delta=target-np.array(t.state)
        assert np.all(np.abs(delta)<=100)
        t.state=(target-np.sign(delta)*np.array([0,15,70,5,0,0])).astype(int).tolist()
        t.writes.append(payload)
    t.write=write;r.start(body,launch_worker=False)
    for _ in range(500):
        result=step(c,timer,r)
        if result['status']!='running':break
    assert len(t.writes)>2 and result['status']=='failed'
    assert not result['pose_reached'] and abs(result['error_counts'][2])==70
    assert 'waypoint not reached' in result['reason']




def test_segmented_reset_accepts_observed_seven_count_residual_without_new_targets():
    # Replay the operator's 2026-11-05 readings with a stationary arm.
    c,t,timer,r,body=setup_reset(offset=np.array([-7,-3,-11,-7,3,3]),
                               follow=False,segmented=True)
    assert r.tolerance.tolist()==[12,20,60,20,10,8]
    r.start(body,launch_worker=False)
    for _ in range(20):
        result=step(c,timer,r)
        if result['status']!='running':break
    assert result['status']=='succeeded' and result['pose_reached']
    assert result['error_counts']==[7.,3.,11.,7.,-3.,-3.]
    assert not t.writes and c.fault is None


def test_segmented_reset_waits_for_cancelled_closure_then_anchors_first_target_to_feedback():
    # Replay the failure: reset starts at 2410 while the old 2717 goal still moves.
    initial=np.array([2026,1641,1686,2225,2093,2410])
    pose,_=load_initial_pose(ROOT/'configs/initial_pose.episode0.json')
    c,t,timer,r,body=setup_reset(offset=initial-np.array(pose['target_counts']),
                               follow=False,segmented=True)
    r.start(body,launch_worker=False)
    for value in (2446,2482,2518,2554,2590,2626,2662,2698,2701):
        t.state[5]=value
        result=step(c,timer,r)
        assert result['status']=='running' and result['waiting_for_previous_motion']
        assert not t.writes and c.fault is None
    for _ in range(8):
        result=step(c,timer,r)
        if t.writes:break
    assert len(t.writes)==1 and not result['waiting_for_previous_motion']
    target=np.array([struct.unpack('<BBHHH',t.writes[0][i*14+5:i*14+13])[2] for i in range(6)])
    assert target[5]==2601 and r.segment_origin[5]==2701
    assert np.all(np.abs(target-np.array(t.state))<=100)
    t.follow=True
    t.state=target.tolist()
    for _ in range(100):
        result=step(c,timer,r)
        if result['status']!='running':break
    assert result['status']=='succeeded' and not c.fault and not c.reset_required


@pytest.mark.parametrize('failure',['timeout','bounds','cancel','heartbeat','serial'])
def test_reset_startup_settle_never_writes_when_interrupted_or_feedback_invalid(failure):
    c,t,timer,r,body=setup_reset(offset=np.array([300,300,300,-300,300,300]),follow=False,segmented=True)
    r.start(body,launch_worker=False)
    if failure=='timeout':
        for i in range(160):
            t.state[5]=1500+(i%2)*30
            result=step(c,timer,r)
            if result['status']!='running':break
        assert 'previous motion did not settle' in result['reason']
    elif failure=='bounds':
        t.state[0]=4096;result=step(c,timer,r)
    elif failure=='serial':
        def fail():raise HardwareError('injected feedback failure')
        t.feedback=fail;result=step(c,timer,r)
    elif failure=='cancel':
        result=r.cancel(heartbeat_body(c,r))
    else:
        timer[0]+=1.1;result=r.tick()
    assert result['status'] in ('failed','cancelled') and not result['waiting_for_previous_motion']
    assert not t.writes and c.lease is None
    r.tick();assert not t.writes


def test_segmented_reset_still_rejects_first_axis_outside_updated_tolerance():
    c,t,timer,r,body=setup_reset(offset=np.array([-13,0,0,0,0,0]),
                               follow=False,segmented=True)
    r.start(body,launch_worker=False)
    for _ in range(100):
        result=step(c,timer,r)
        if result['status']!='running':break
    assert result['status']=='failed' and not result['pose_reached']
    assert 'waypoint not reached' in result['reason']


def test_reset_start_no_write_then_small_steps_and_feedback_confirmed(tmp_path):
    c,t,timer,r,body=setup_reset(audit_path=tmp_path/'audit.jsonl')
    result=r.start(body,launch_worker=False)
    assert result['status']=='running' and not t.writes
    states=[np.array(t.state)]
    for _ in range(50):
        result=step(c,timer,r);states.append(np.array(t.state))
        if result['status']!='running':break
    assert result['status']=='succeeded' and result['pose_reached']
    assert np.all(np.abs(np.array(t.state)-r.target)<=5)
    assert not c.reset_active and c.lease is None and not c.fault
    assert max(np.max(np.abs(b-a)) for a,b in zip(states,states[1:]))<=2
    for payload in t.writes:
        for i in range(6):
            register,acc,pos,reserved,speed=struct.unpack('<BBHHH',payload[i*14+5:i*14+13])
            assert (register,acc,reserved,speed)==(41,5,0,50)
    events=[json.loads(s)['event'] for s in (tmp_path/'audit.jsonl').read_text().splitlines()]
    assert events.index('initial_pose_send_attempt')<events.index('initial_pose_wire_written')
    c.close()


def test_explicit_trial_can_reset_without_fabricated_validation():
    c,t,timer,r,body=setup_reset()
    c.config['calibration_id']=None;c.config['safety']['validated_on_hardware']=False
    c.skip_commissioning=True
    r.start(body,launch_worker=False)
    assert not t.writes
    for _ in range(40):
        result=step(c,timer,r)
        if result['status']!='running':break
    assert result['status']=='succeeded'
    assert c.config['calibration_id'] is None and not c.config['safety']['validated_on_hardware']
    for payload in t.writes:
        for i in range(6):
            _,acc,_,_,speed=struct.unpack('<BBHHH',payload[i*14+5:i*14+13])
            assert acc==5 and speed==50


def test_reset_refreshes_feedback_after_71ms_audit_without_relaxing_age_limit():
    c,t,timer,r,body=setup_reset()
    events=[];reads=[]
    original_feedback=t.feedback
    def feedback():
        reads.append(timer[0]);return original_feedback()
    t.feedback=feedback
    def log(value,*,durable=False):
        events.append((timer[0],value))
        if value['event']=='initial_pose_send_attempt':timer[0]+=.071
    c.log=log
    r.start(body,launch_worker=False)
    for _ in range(40):
        result=step(c,timer,r)
        if result['status']!='running':break
    assert result['status']=='succeeded' and t.writes and not c.fault
    assert c.config['safety']['max_feedback_s']==.06
    for stamp,event in events:
        if event['event']=='initial_pose_wire_written':
            assert event['audit_ms']==pytest.approx(71)
            assert event['feedback_age_before_write_ms']<=60
            assert any(abs(stamp-read)<1e-8 for read in reads)


@pytest.mark.parametrize('failure',['step','tracking','bounds','slow_feedback','audit_deadline','heartbeat','disarmed'])
def test_reset_post_audit_recheck_rejects_without_write(failure):
    c,t,timer,r,body=setup_reset()
    original_feedback=t.feedback
    def log(value,*,durable=False):
        if value['event']!='initial_pose_send_attempt':return
        timer[0]+=.071
        if failure=='step':t.state[0]+=20
        if failure=='tracking':t.state[0]+=50
        if failure=='bounds':t.state[0]=4096
        if failure=='audit_deadline':timer[0]+=.15
        if failure=='heartbeat':r.heartbeat_deadline=timer[0]-.01
        if failure=='disarmed':c.lease=None
        if failure=='slow_feedback':
            def slow():timer[0]+=.061;return original_feedback()
            t.feedback=slow
    c.log=log;r.start(body,launch_worker=False)
    result=step(c,timer,r)
    assert result['status']=='failed' and c.fault and c.lease is None
    assert not t.writes
    r.tick();assert not t.writes


def test_slow_follower_waits_for_feedback_without_expanding_step_limit():
    c,t,timer,r,body=setup_reset(offset=30,follow=False)
    goal=np.array(t.state);waited=False
    def write(payload,**kwargs):
        nonlocal goal
        target=np.array([struct.unpack('<BBHHH',payload[i*14+5:i*14+13])[2] for i in range(6)])
        assert np.all(np.abs(target-np.array(t.state))<=12)
        goal=target;t.writes.append(payload)
    t.write=write;r.start(body,launch_worker=False)
    for index in range(200):
        if index%4==0:t.state=(np.array(t.state)+np.sign(goal-np.array(t.state))).astype(int).tolist()
        before=len(t.writes);result=step(c,timer,r)
        if result.get('waiting_for_feedback'):
            waited=True;assert len(t.writes)==before
        if result['status']!='running':break
    assert waited and result['status']=='succeeded' and not c.fault
    assert c.config['safety']['max_step']==[12]*6


def test_stationary_follower_waits_then_reports_nonmoving_axes_without_resends():
    c,t,timer,r,body=setup_reset(offset=30,follow=False)
    r.start(body,launch_worker=False);wait_writes=None
    for _ in range(60):
        result=step(c,timer,r)
        if result.get('waiting_for_feedback') and wait_writes is None:wait_writes=len(t.writes)
        if wait_writes is not None:assert len(t.writes)==wait_writes
        if result['status']!='running':break
    assert result['status']=='failed' and 'no measured progress for 2s' in result['reason']
    assert 'axes=[1, 2, 3, 4, 5, 6]' in result['reason'] and wait_writes==6


@pytest.mark.parametrize('gate',['motion','leader','validation','calibration','digest','epoch','replay'])
def test_reset_cannot_bypass_existing_gates(gate):
    c,t,timer,r,body=setup_reset()
    if gate=='motion':c.allow_motion=False
    if gate=='leader':c.leader_off=False
    if gate=='validation':c.config['safety']['validated_on_hardware']=False
    if gate=='calibration':c.config['calibration_id']=None
    if gate=='digest':body['pose_sha256']='wrong'
    if gate=='epoch':body['service_epoch']='wrong'
    if gate=='replay':c.seen.append(body['request_id'])
    with pytest.raises(SafetyError):r.start(body,launch_worker=False)
    assert not t.writes and not c.reset_active


def test_reset_heartbeat_loss_locally_stops_and_cannot_resurrect():
    c,t,timer,r,body=setup_reset()
    r.start(body,launch_worker=False);step(c,timer,r)
    writes=len(t.writes);timer[0]+=1.1
    assert r.tick()['status']=='cancelled'
    r.heartbeat(heartbeat_body(c,r));r.tick()
    assert len(t.writes)==writes and c.lease is None and not c.reset_active


def test_reset_cancel_stops_new_targets_and_requires_new_request():
    c,t,timer,r,body=setup_reset()
    r.start(body,launch_worker=False);step(c,timer,r)
    writes=len(t.writes);r.cancel(heartbeat_body(c,r));step(c,timer,r)
    assert len(t.writes)==writes and r.operation['status']=='cancelled'
    with pytest.raises(SafetyError):r.start(body,launch_worker=False)


@pytest.mark.parametrize('failure',['tracking','bounds','stall','timeout','partial','no_motion'])
def test_reset_faults_and_never_retries(failure):
    c,t,timer,r,body=setup_reset(fail=failure=='partial',follow=failure!='no_motion')
    r.start(body,launch_worker=False)
    if failure=='tracking':t.state[0]+=50
    if failure=='bounds':t.state[0]=4096
    if failure=='stall':timer[0]+=.2
    if failure=='timeout':r.started=timer[0]-121
    for _ in range(60):
        result=step(c,timer,r)
        if result['status']!='running':break
    assert result['status']=='failed' and c.fault and c.lease is None
    count=len(t.writes);r.tick();assert len(t.writes)==count
    with pytest.raises(SafetyError):c.arm()


def test_policy_commands_rejected_during_reset():
    c,t,timer,r,body=setup_reset();r.start(body,launch_worker=False)
    with pytest.raises(SafetyError):c.command({})
    assert not t.writes
    timer[0]+=.05
    assert r.tick()['status']=='cancelled'


def test_already_at_initial_pose_requires_stable_feedback_but_no_writes():
    c,t,timer,r,body=setup_reset(offset=0);r.start(body,launch_worker=False)
    for _ in range(4):assert step(c,timer,r)['status']=='running'
    assert step(c,timer,r)['status']=='succeeded' and not t.writes


def test_reset_http_roundtrip_with_no_motion_when_already_home(tmp_path):
    c,t,timer,r,body=setup_reset(offset=0)
    c.clock=time.monotonic
    source=DeploySource(c,SimpleNamespace(close=lambda:None),r)
    server=make_server(source,'test-token',port=0)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    url=f'http://127.0.0.1:{server.server_port}'
    path=tmp_path/'token';path.write_text('test-token');path.chmod(0o600)
    client=DeployClient({'base_url':url,'token_file':str(path),'timeout_s':1})
    client.health=source.health()
    try:
        status=client.reset_start(r.pose,r.digest,body['request_id'])
        end=time.monotonic()+2
        while status['status']=='running' and time.monotonic()<end:
            time.sleep(.06);status=client.reset_poll(body['request_id'])
        assert status['status']=='succeeded' and status['pose_reached'] and not t.writes
        assert client.last_reset_result['status']=='succeeded'
        client.reset_cancel(body['request_id'])
        assert not client.reset_pending and c.lease is None
    finally:
        client.close();server.shutdown();server.server_close();thread.join();source.close()


def test_server_pause_during_reset_requests_cancel_and_no_policy(monkeypatch):
    from nexarm_act import run_factory_act
    monkeypatch.setattr(run_factory_act.time,'sleep',lambda _:None)
    calls=[]
    client=SimpleNamespace(reset_pending=True,
        reset_start=lambda *args:(calls.append('start') or {'status':'running'}),
        reset_cancel=lambda *args:calls.append('cancel'))
    keys=iter([[],[' ']])
    pose,digest=load_initial_pose(ROOT/'configs/initial_pose.episode0.json')
    assert not return_to_initial_pose(client,pose,digest,SimpleNamespace(poll=lambda:next(keys)),io.StringIO())
    assert calls==['start','cancel']


def test_lost_reset_start_response_still_cancels_and_disarms(monkeypatch,tmp_path):
    from nexarm_act import run_factory_act
    pose,digest=load_initial_pose(ROOT/'configs/initial_pose.episode0.json')
    path=tmp_path/'token';path.write_text('test-token');path.chmod(0o600)
    client=DeployClient({'base_url':'http://127.0.0.1:18767','token_file':str(path),'timeout_s':1})
    client.health={'service_epoch':'epoch','local_motion_enabled':True,'leader_off_declared':True,
                   'calibration_id':'TEST-ONLY','safety':{'validated_on_hardware':True},
                   'initial_pose':{'pose_sha256':digest,'pose_id':pose['pose_id'],'target_counts':pose['target_counts']}}
    calls=[]
    def endpoint(url,token,path,**kwargs):
        calls.append(path)
        if path.endswith('/start'):raise HardwareError('response lost')
        return {'ok':True}
    monkeypatch.setattr(run_factory_act,'request',endpoint)
    with pytest.raises(HardwareError):
        return_to_initial_pose(client,pose,digest,SimpleNamespace(poll=lambda:[]),io.StringIO())
    assert calls==['/v1/deploy/reset/start','/v1/deploy/reset/cancel','/v1/deploy/disarm']
    assert not client.reset_pending


def client_for_reset(tmp_path):
    pose,digest=load_initial_pose(ROOT/'configs/initial_pose.episode0.json')
    path=tmp_path/'token';path.write_text('test-token');path.chmod(0o600)
    client=DeployClient({'base_url':'http://127.0.0.1:18767','token_file':str(path),'timeout_s':1})
    client.health={'service_epoch':'epoch','local_motion_enabled':True,'leader_off_declared':True,
                   'calibration_id':'TEST-ONLY','safety':{'validated_on_hardware':True},
                   'initial_pose':{'pose_sha256':digest,'pose_id':pose['pose_id'],'target_counts':pose['target_counts']}}
    return client,pose,digest


def test_unvalidated_reset_reports_real_reason_without_requests(monkeypatch,tmp_path):
    from nexarm_act import run_factory_act
    client,pose,digest=client_for_reset(tmp_path)
    client.health['calibration_id']=None
    client.health['safety']['validated_on_hardware']=False
    calls=[]
    monkeypatch.setattr(run_factory_act,'request',lambda *args,**kwargs:calls.append(args))
    log=io.StringIO()
    with pytest.raises(SafetyError,match='calibration_id.*validated_on_hardware'):
        return_to_initial_pose(client,pose,digest,SimpleNamespace(poll=lambda:[]),log)
    assert not calls and not client.reset_pending
    assert 'initial_pose_error' in log.getvalue()


def test_server_accepts_explicit_local_trial_without_commission_report(monkeypatch,tmp_path):
    from nexarm_act import run_factory_act
    client,pose,digest=client_for_reset(tmp_path)
    client.health.update(calibration_id=None,commissioning_skipped=True)
    client.health['safety']['validated_on_hardware']=False
    operation_id=uuid4().hex;calls=[]
    def endpoint(url,token,path,**kwargs):
        calls.append(path)
        return {'ok':True,'service_epoch':'epoch','operation_id':operation_id,'status':'running'}
    monkeypatch.setattr(run_factory_act,'request',endpoint)
    assert client.reset_start(pose,digest,operation_id)['status']=='running'
    assert calls==['/v1/deploy/reset/start']


@pytest.mark.parametrize('disarm_fails',[False,True])
def test_start_error_never_masked_by_cancel_identity_error(monkeypatch,tmp_path,disarm_fails):
    from nexarm_act import run_factory_act
    client,pose,digest=client_for_reset(tmp_path)
    calls=[]
    def endpoint(url,token,path,**kwargs):
        calls.append(path)
        if path.endswith('/start'):raise HardwareError('local safety limits require hardware validation and calibration_id')
        if path.endswith('/cancel'):raise HardwareError('local initial-pose operation identity mismatch')
        if disarm_fails:raise HardwareError('disarm response lost')
        return {'ok':True}
    monkeypatch.setattr(run_factory_act,'request',endpoint)
    log=io.StringIO()
    with pytest.raises(HardwareError,match='hardware validation and calibration_id'):
        return_to_initial_pose(client,pose,digest,SimpleNamespace(poll=lambda:[]),log)
    assert calls==['/v1/deploy/reset/start','/v1/deploy/reset/cancel','/v1/deploy/disarm']
    assert not client.reset_pending
    assert ('initial_pose_cleanup_error' if disarm_fails else 'initial_pose_cancel_fallback') in log.getvalue()


def test_cleanup_failure_after_success_is_not_reported_as_success(monkeypatch,tmp_path):
    from nexarm_act import run_factory_act
    client,pose,digest=client_for_reset(tmp_path)
    def start(*args):client.reset_pending=True;return {'status':'succeeded','pose_reached':True}
    def cancel(*args):raise HardwareError('disarm response lost')
    monkeypatch.setattr(client,'reset_start',start)
    monkeypatch.setattr(client,'reset_cancel',cancel)
    with pytest.raises(HardwareError,match='清理/撤权未确认'):
        return_to_initial_pose(client,pose,digest,SimpleNamespace(poll=lambda:[]),io.StringIO())


@pytest.mark.parametrize('outcome',['ready','timing_failed','reset_cancelled'])
def test_every_policy_test_requires_return_before_preflight(monkeypatch,outcome):
    from nexarm_act import run_factory_act
    calls=[]
    def reset(*args):calls.append('reset');return outcome!='reset_cancelled'
    def shadow(*args):calls.append('shadow');return {'timing_ready':outcome=='ready'}
    monkeypatch.setattr(run_factory_act,'return_to_initial_pose',reset)
    monkeypatch.setattr(run_factory_act,'shadow_measure',shadow)
    keys=SimpleNamespace(poll=lambda:[])
    if outcome=='timing_failed':
        with pytest.raises(SafetyError,match='30Hz'):
            prepare_policy_test(None,None,{},None,None,keys,io.StringIO())
        assert calls==['reset','shadow']
    elif outcome=='reset_cancelled':
        assert not prepare_policy_test(None,None,{},None,None,keys,io.StringIO())
        assert calls==['reset']
    else:
        for _ in range(2):assert prepare_policy_test(None,None,{},None,None,keys,io.StringIO())
        assert calls==['reset','shadow','reset','shadow']


def test_reset_from_last_observed_pose_to_episode_zero_in_simulation():
    c,t,timer,r,body=setup_reset()
    t.state=[2019,3140,1044,2084,2097,1255]
    initial=np.array(t.state)
    r.start(body,launch_worker=False)
    for _ in range(2400):
        result=step(c,timer,r)
        if result['status']!='running':break
    assert result['status']=='succeeded' and result['pose_reached']
    assert np.all(np.abs(np.array(t.state)-r.target)<=5)
    assert np.max(np.abs(initial-r.target))>900 and len(t.writes)>400
    assert result['elapsed_s']<120 and not c.fault
