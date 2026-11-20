import json
from pathlib import Path
import numpy as np
import pytest

from nexarm_pi05.config import load_config
from nexarm_pi05.hardware import act_modules
from nexarm_pi05.step_control import run

ROOT=Path(__file__).resolve().parents[1]

class Client:
    token='test'
    def __init__(self):self.calls=[]
    def connect(self):
        return {'service_epoch':'test-epoch','local_motion_enabled':True,'leader_off_declared':True,
            'commissioning_skipped':True,'safety':{'lower':[0]*6,'upper':[4096]*6},
            'pi_step':{'enabled':True,'max_step_counts':[100]*6,'max_observation_age_s':2.,'timeout_s':15}}
    def observe(self):
        return np.zeros((480,640,3),dtype=np.uint8),np.full(6,2048),{'observation_token':'snapshot'},.01
    def close(self):self.calls.append('close')

class Policy:
    metadata={'action_dim':6,'fps':5}
    def connect(self):pass
    def infer(self,payload):return {'actions':np.array([[2050]*6,[2070]*6],dtype=float)}
    def close(self):pass

def test_execute_uses_only_chunk_zero_and_waits_for_real_result(tmp_path,monkeypatch):
    cfg=load_config(ROOT/'configs/server.shadow.json');act_modules(cfg)
    from nexarm_act import remote_wire
    calls=[];operation=[None]
    def request(url,token,path,**kwargs):
        calls.append((path,kwargs['body']))
        if path.endswith('/start'):
            operation[0]=kwargs['body']['request_id']
            assert kwargs['body']['action']==[2050.]*6
            return {'service_epoch':'test-epoch','operation_id':operation[0],'status':'running'}
        assert path.endswith('/heartbeat')
        return {'service_epoch':'test-epoch','operation_id':operation[0],'status':'succeeded',
            'motion_batches_sent':1,'state_counts':[2050]*6,'error_counts':[0]*6}
    monkeypatch.setattr(remote_wire,'request',request)
    r=run(cfg,'test',2,tmp_path/'test.jsonl',execute=True,client=Client(),policy=Policy(),sleep=lambda _:None)
    assert r['completed_steps']==2 and r['confirmed_wire_batches']==2
    assert len(calls)==4 and all(not p.endswith('/command') for p,_ in calls)

def test_shadow_sends_no_control_requests(tmp_path,monkeypatch):
    cfg=load_config(ROOT/'configs/server.shadow.json');act_modules(cfg)
    from nexarm_act import remote_wire
    def request(*args,**kwargs):raise AssertionError('shadow sent motion request')
    monkeypatch.setattr(remote_wire,'request',request)
    r=run(cfg,'test',1,tmp_path/'test.jsonl',client=Client(),policy=Policy())
    assert r['completed_steps']==1 and r['submitted_operations']==0

def test_uncertain_start_never_retried_and_revokes_control(tmp_path,monkeypatch):
    cfg=load_config(ROOT/'configs/server.shadow.json');act_modules(cfg)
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
    cfg=load_config(ROOT/'configs/server.shadow.json');act_modules(cfg)
    p=Policy();p.infer=lambda payload:{'actions':np.full((10,6),2400.)}
    from nexarm_act import remote_wire
    def request(*args,**kwargs):raise AssertionError('out-of-step target sent')
    monkeypatch.setattr(remote_wire,'request',request)
    with pytest.raises(RuntimeError,match='100-count'):
        run(cfg,'test',1,tmp_path/'test.jsonl',execute=True,client=Client(),policy=p)
