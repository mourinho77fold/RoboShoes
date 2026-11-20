"""Small-step acceptance is tested on memory transports, never real motors."""
import io,json,struct
from pathlib import Path
import numpy as np
import pytest
from uuid import uuid4

from nexarm_act.factory_commission import CommissionSession,reset_io_qualified
from nexarm_act.factory_control import FactoryController
from nexarm_act.factory_reset import InitialPoseReturn,load_initial_pose
from nexarm_act.hardware import HardwareError,SafetyError

ROOT=Path(__file__).resolve().parents[2]/"local_control/tests/fixtures"

class Transport:
    def __init__(self):self.state=[2048]*6;self.writes=[];self.follow=True;self.fail=False
    def feedback(self):
        return {'command':11,'servo_units':'raw_counts','servo_positions':self.state.copy(),
                'raw_args_hex':struct.pack('<12h',*([0]*6+self.state)).hex()}
    def write(self,payload,**kwargs):
        self.writes.append(payload)
        if self.fail:raise HardwareError('ambiguous write')
        if self.follow:self.state[payload[2]-1]=struct.unpack('<BBHHH',payload[5:13])[2]
    def close(self):pass

def session():
    cfg=json.loads((ROOT/'configs/deploy.factory.local.json').read_text())
    t=Transport();timer=[10.]
    def sleep(value):timer[0]+=value
    s=CommissionSession(cfg,t,enabled=True,leader_off=True,clock=lambda:timer[0],sleep=sleep)
    return s,t,timer

def test_commission_construction_read_no_motion_and_single_id_write():
    s,t,_=session();s.read();assert not t.writes
    r=s.jog(2,1,io.StringIO())
    assert r['passed'] and len(t.writes)==1 and len(t.writes[0])==14
    assert t.writes[0][2]==2 and t.state==[2048,2056,2048,2048,2048,2048]
    assert not s.config['safety']['validated_on_hardware'] and s.config['calibration_id'] is None

@pytest.mark.parametrize('gate',['motion','leader','bounds','step','excursion','speed'])
def test_commission_rejects_before_write(gate):
    s,t,_=session()
    if gate=='motion':s.enabled=False
    if gate=='leader':s.leader_off=False
    if gate=='bounds':t.state[0]=int(s.limits['upper'][0])
    if gate=='step':s.limits['max_step'][0]=2
    if gate=='excursion':s.baseline=np.array(t.state)-30
    if gate=='speed':s.config['robot']['speed_field']=20
    with pytest.raises(SafetyError):s.jog(1,1,io.StringIO())
    assert not t.writes

@pytest.mark.parametrize('failure',['no_response','partial'])
def test_commission_no_retry_and_fault_latch(failure):
    s,t,_=session()
    if failure=='no_response':t.follow=False
    else:t.fail=True
    with pytest.raises(HardwareError):s.jog(1,1,io.StringIO())
    assert len(t.writes)==1 and s.fault
    with pytest.raises(SafetyError):s.jog(1,1,io.StringIO())
    assert len(t.writes)==1

def test_finish_requires_complete_set_and_preserves_policy_gates(tmp_path):
    s,t,_=session();cfg=tmp_path/'site.json';original=json.dumps(s.config).encode();cfg.write_bytes(original)
    report=tmp_path/'report.json'
    with pytest.raises(SafetyError):s.save(report,cfg,original,'operator')
    assert cfg.read_bytes()==original
    for axis in range(1,7):
        for direction in (1,-1):s.jog(axis,direction,io.StringIO())
    r,backup=s.save(report,cfg,original,'operator')
    updated=json.loads(cfg.read_text())
    assert backup.read_bytes()==original and r['complete']
    assert reset_io_qualified(updated)
    assert updated['calibration_id'] is None and not updated['safety']['validated_on_hardware']
    c=FactoryController(updated,t,allow_motion=True,leader_off=True)
    with pytest.raises(SafetyError):c.arm()
    c.arm(scope='initial_pose')
    with pytest.raises(SafetyError):c.command({})
    updated['safety']['lower'][0]+=1
    assert not reset_io_qualified(updated)

def test_missing_or_modified_report_does_not_qualify(tmp_path):
    s,t,_=session();cfg=tmp_path/'site.json';original=json.dumps(s.config).encode();cfg.write_bytes(original)
    for axis in range(1,7):
        for direction in (1,-1):s.jog(axis,direction,io.StringIO())
    report=tmp_path/'report.json';s.save(report,cfg,original,'operator');updated=json.loads(cfg.read_text())
    report.write_text('{}')
    assert not reset_io_qualified(updated)
    report.unlink()
    assert not reset_io_qualified(updated)

def test_audit_disk_failure_prevents_motion(tmp_path,monkeypatch):
    from nexarm_act import factory_commission
    s,t,_=session()
    def fail(_):raise OSError('audit disk unavailable')
    monkeypatch.setattr(factory_commission.os,'fsync',fail)
    with (tmp_path/'audit.jsonl').open('w') as log:
        with pytest.raises(OSError,match='audit disk unavailable'):s.jog(1,1,log)
    assert not t.writes and s.fault

@pytest.mark.parametrize('fast_setting',[None,'speed_field','acceleration_field','max_velocity_counts_s'])
def test_commission_record_allows_only_slow_reset(tmp_path,fast_setting):
    s,t,timer=session()
    pose,digest=load_initial_pose(ROOT/'configs/initial_pose.episode0.json')
    t.state=[v+20 for v in pose['target_counts']]
    for axis in range(1,7):
        for direction in (1,-1):s.jog(axis,direction,io.StringIO())
    cfg=tmp_path/'site.json';original=json.dumps(s.config).encode();cfg.write_bytes(original)
    s.save(tmp_path/'report.json',cfg,original,'operator');updated=json.loads(cfg.read_text())
    if fast_setting=='max_velocity_counts_s':pose['reset'][fast_setting]=[51]*6
    elif fast_setting:pose['reset'][fast_setting]+=1
    c=FactoryController(updated,t,allow_motion=True,leader_off=True,clock=lambda:timer[0])
    r=InitialPoseReturn(c,pose,digest)
    body={'request_id':uuid4().hex,'service_epoch':c.epoch,'pose_id':pose['pose_id'],'pose_sha256':digest}
    before=len(t.writes)
    if fast_setting:
        with pytest.raises(SafetyError,match='slow initial-pose'):r.start(body,launch_worker=False)
        assert len(t.writes)==before and c.lease is None
        return
    original_write=t.write
    def batch_write(payload,**kwargs):
        if len(payload)==84:
            t.writes.append(payload)
            t.state=[struct.unpack('<BBHHH',payload[i*14+5:i*14+13])[2] for i in range(6)]
        else:original_write(payload,**kwargs)
    t.write=batch_write
    r.start(body,launch_worker=False)
    for _ in range(30):
        timer[0]+=.05
        r.heartbeat({'service_epoch':c.epoch,'operation_id':body['request_id']})
        result=r.tick()
        if result['status']!='running':break
    assert result['status']=='succeeded' and result['pose_reached']
    assert len(t.writes)>before and c.lease is None
    assert updated['calibration_id'] is None and not updated['safety']['validated_on_hardware']
    with pytest.raises(SafetyError):c.arm()
