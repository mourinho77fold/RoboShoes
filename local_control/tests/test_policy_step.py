import json
from pathlib import Path
import struct
from uuid import uuid4
import numpy as np
import pytest

from nexarm_act.factory_control import FactoryController
from nexarm_act.factory_reset import load_initial_pose
from nexarm_act.hardware import SafetyError
from nexarm_act.policy_step import PolicyStepExecutor

ROOT=Path(__file__).resolve().parents[2]/"local_control/tests/fixtures"

class Transport:
    def __init__(self):self.state=[2016,2342,1804,3063,1996,1197];self.writes=[]
    def feedback(self):
        return {'command':11,'servo_units':'raw_counts','servo_positions':self.state.copy(),
            'raw_args_hex':struct.pack('<12h',*([0]*6+self.state)).hex()}
    def write(self,payload,**kwargs):
        self.writes.append(payload)
        self.state=[struct.unpack('<BBHHH',payload[i*14+5:i*14+13])[2] for i in range(6)]

def setup():
    config=json.loads((ROOT/'configs/deploy.factory.local.json').read_text())
    timer=[10.];t=Transport()
    c=FactoryController(config,t,allow_motion=True,leader_off=True,skip_commissioning=True,clock=lambda:timer[0])
    pose,digest=load_initial_pose(ROOT/'configs/initial_pose.episode0.json')
    worker=PolicyStepExecutor(c,pose,digest,enabled=True)
    state=np.array(t.state);token=c.remember(1,timer[0],timer[0],state)
    body={'request_id':uuid4().hex,'service_epoch':c.epoch,'observation_token':token,'action':(state+np.array([1,-8,20,-9,7,10])).tolist()}
    return c,t,timer,worker,body

def tick(c,timer,worker):
    timer[0]+=.1
    worker.heartbeat({'service_epoch':c.epoch,'operation_id':worker.operation['operation_id']})
    return worker.tick()

def test_slow_step_accepts_realistic_inference_latency_writes_even_within_tolerance():
    c,t,timer,w,b=setup();timer[0]+=.65
    w.start(b,launch_worker=False)
    for _ in range(50):
        result=tick(c,timer,w)
        if result['status']!='running':break
    assert result['status']=='succeeded' and len(t.writes)==1
    assert t.state==b['action'] and c.lease is None
    assert c.config['safety']['max_step']==[12]*6
    assert c.config['safety']['validated_on_hardware'] is False and c.config['calibration_id'] is None

@pytest.mark.parametrize('failure',['disabled','old','moved','bounds','step','identity','motion','leader'])
def test_rejections_send_no_motion(failure):
    c,t,timer,w,b=setup()
    if failure=='disabled':w.enabled=False
    if failure=='old':timer[0]+=2.01
    if failure=='moved':t.state[0]+=20
    if failure=='bounds':b['action'][0]=4096
    if failure=='step':b['action'][0]+=200
    if failure=='identity':b['service_epoch']='wrong'
    if failure=='motion':c.allow_motion=False
    if failure=='leader':c.leader_off=False
    with pytest.raises(SafetyError):w.start(b,launch_worker=False)
    assert not t.writes

def test_expired_inference_after_durable_audit_is_not_written():
    c,t,timer,w,b=setup();timer[0]+=1.7
    w.start(b,launch_worker=False)
    def log(event,**kwargs):
        if event['event']=='initial_pose_send_attempt':timer[0]+=.25
    c.log=log
    result=tick(c,timer,w)
    assert result['status']=='failed' and not t.writes

def test_concurrent_start_cannot_mutate_running_goal_and_policy_lease_is_distinct():
    c,t,timer,w,b=setup();w.start(b,launch_worker=False)
    target=w.target.copy()
    with pytest.raises(SafetyError):w.start({**b,'action':[2048]*6},launch_worker=False)
    assert np.array_equal(w.target,target)
    assert c.lease_scope=='policy_step'
    with pytest.raises(SafetyError):c.command({})
    assert not t.writes

def test_heartbeat_loss_cancels_and_never_resends():
    c,t,timer,w,b=setup();w.start(b,launch_worker=False);tick(c,timer,w)
    assert len(t.writes)==1
    timer[0]+=1.1
    assert w.tick()['status']=='cancelled'
    w.tick();assert len(t.writes)==1 and c.lease is None
