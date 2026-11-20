import json
from pathlib import Path
import struct

import pytest

from nexarm_act.factory_joint_test import DEFAULT_MAX_EXCURSION, JointTester
from nexarm_act.hardware import SafetyError

ROOT=Path(__file__).resolve().parents[2]/"local_control/tests/fixtures"


class Transport:
    def __init__(self):self.state=[2048]*6;self.writes=[];self.follow=True;self.cross=False
    def feedback(self):
        return {'command':11,'servo_units':'raw_counts','servo_positions':self.state.copy(),
                'raw_args_hex':struct.pack('<12h',*([0]*6+self.state)).hex()}
    def write(self,payload,**kwargs):
        self.writes.append(payload)
        if self.follow:self.state[payload[2]-1]=struct.unpack('<BBHHH',payload[5:13])[2]
        if self.cross:self.state[5]+=10


def setup(tmp_path,**kwargs):
    cfg=json.loads((ROOT/'configs/deploy.factory.local.json').read_text());timer=[10.];t=Transport()
    log=(tmp_path/'test.jsonl').open('w')
    s=JointTester(cfg,t,log,enable_motion=True,leader_off=True,clock=lambda:timer[0],
                  sleep=lambda dt:timer.__setitem__(0,timer[0]+dt),**kwargs)
    return s,t,log


def test_each_axis_one_individual_frame_and_no_configuration_changes(tmp_path):
    s,t,log=setup(tmp_path);original=json.dumps(s.session.config,sort_keys=True)
    try:
        for axis in range(1,7):
            r=s.test(axis);assert r['status']=='reached' and r['delta'][axis-1]==100
        assert [p[2] for p in t.writes]==[1,2,3,4,5,6] and all(len(p)==14 for p in t.writes)
        assert s.wire_written==6 and json.dumps(s.session.config,sort_keys=True)==original
    finally:log.close()


def test_nonresponsive_axis_not_retried_and_next_axis_can_be_selected(tmp_path):
    s,t,log=setup(tmp_path)
    try:
        t.follow=False;r=s.test(2);assert r['status']=='no_response' and len(t.writes)==1
        t.follow=True;r=s.test(3);assert r['status']=='reached' and len(t.writes)==2
        assert not s.fault
    finally:log.close()


def test_cross_axis_movement_aborts_remaining_tests(tmp_path):
    s,t,log=setup(tmp_path)
    try:
        t.cross=True
        with pytest.raises(SafetyError,match='another joint'):s.test(1)
        with pytest.raises(SafetyError,match='fault latched'):s.test(2)
        assert len(t.writes)==1
    finally:log.close()


@pytest.mark.parametrize('guard',['motion','leader','bounds','excursion'])
def test_rejections_send_nothing(tmp_path,guard):
    s,t,log=setup(tmp_path)
    try:
        if guard=='motion':s.session.enabled=False
        if guard=='leader':s.session.leader_off=False
        if guard=='bounds':t.state[0]=int(s.session.limits['upper'][0])
        if guard=='excursion':s.baseline=s.read()-DEFAULT_MAX_EXCURSION
        with pytest.raises(SafetyError):s.test(1)
        assert not t.writes
    finally:log.close()


def test_failed_audit_fsync_prevents_write(tmp_path,monkeypatch):
    from nexarm_act import factory_joint_test
    s,t,log=setup(tmp_path)
    def fail(fd):raise OSError('audit disk failed')
    monkeypatch.setattr(factory_joint_test.os,'fsync',fail)
    try:
        with pytest.raises(OSError):s.test(1)
        assert not t.writes and s.fault
    finally:log.close()


@pytest.mark.parametrize('step',[1,8,12,100,200,512])
def test_configurable_larger_steps_do_not_modify_act_cycle_limits(tmp_path,step):
    s,t,log=setup(tmp_path,step=step)
    try:
        original=json.dumps(s.session.config,sort_keys=True)
        r=s.test(1,-1)
        assert r['status']=='reached' and r['delta'][0]==-step
        assert len(t.writes)==1 and t.writes[0][2]==1
        assert r['feedback_window_s']==max(2.,step/50+2.)
        assert json.dumps(s.session.config,sort_keys=True)==original
    finally:log.close()


def test_runtime_step_change_logs_without_moving_and_rejects_invalid_values(tmp_path):
    s,t,log=setup(tmp_path)
    try:
        s.set_step(200)
        assert s.step==200 and not t.writes
        for invalid in (0,-1,513,1.5,True):
            with pytest.raises(ValueError):s.set_step(invalid)
        assert s.step==200 and not t.writes
        assert s.test(1)['delta'][0]==200
        events=[json.loads(line)['event'] for line in (tmp_path/'test.jsonl').read_text().splitlines()]
        assert 'joint_test_step_changed' in events
    finally:log.close()


def test_large_step_waits_for_slow_servo_and_sends_only_one_frame(tmp_path):
    s,t,log=setup(tmp_path,step=200)
    try:
        t.follow=False;pending=[]
        original_write=t.write
        def write(payload,**kwargs):
            original_write(payload,**kwargs)
            pending.append((s.clock(),struct.unpack('<BBHHH',payload[5:13])[2]))
        def feedback():
            if pending:
                started,target=pending[0]
                t.state[0]=min(target,2048+int((s.clock()-started)*50))
            return Transport.feedback(t)
        t.write=write;t.feedback=feedback
        r=s.test(1)
        assert r['status']=='reached' and s.clock()>13.5
        assert len(t.writes)==1
    finally:log.close()


def test_large_step_respects_real_joint_bounds(tmp_path):
    s,t,log=setup(tmp_path,step=512)
    try:
        t.state[1]=3142
        with pytest.raises(SafetyError,match='outside configured limits'):s.test(2)
        assert not t.writes
        assert s.test(2,-1)['status']=='reached'
    finally:log.close()


@pytest.mark.parametrize('step,excursion',[(0,1024),(513,1024),(True,1024),(100,0),(100,4097)])
def test_invalid_diagnostic_parameters_rejected_before_motion(tmp_path,step,excursion):
    with pytest.raises(ValueError):setup(tmp_path,step=step,max_excursion=excursion)
