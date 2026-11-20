from copy import deepcopy
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pytest
from nexarm_act.espnow import (PROTOCOL, CountsSafeExecutor, EspNowArmAdapter,
                              EspNowLeaderSource, counts6)
from nexarm_act.hardware import (HardwareError, MockArm, MotionDisabledError,
                                 SafetyError, SafetyLimits)


def limits(validated=True):
    return SafetyLimits.from_config(dict(lower=[1000]*6,upper=[3000]*6,max_step=[20]*6,
        max_tracking_error=[30]*6,max_feedback_age_s=.25,validated_on_hardware=validated))


class FakeBridge:
    """Protocol test double, not claimed to emulate physical dynamics."""
    def __init__(self):
        self.requests=[]
        self.mode='observe'
        self.state=[2000]*6
        self.target=[2001]*6
        self.token=0
        self.snapshots={}
        self.failed=False
        self.closed=False
        self.ack_mismatch=False
    def connect(self):
        pass
    def close(self):
        self.closed=True
    def request(self, req):
        self.requests.append(deepcopy(req))
        if self.failed:
            raise HardwareError('injected ambiguous timeout')
        out={'protocol':PROTOCOL,'id':req['id'],'ok':True,'mode':self.mode,'firmware_ms':1000}
        cmd=req['cmd']
        if cmd=='READ':
            self.token+=1
            self.snapshots[self.token]=self.target.copy()
            out.update(state_counts=self.state.copy(),feedback_age_ms=0,feedback_seq=self.token,
                target_counts=self.target.copy(),target_token=self.token,target_seq=self.token,target_age_ms=0)
        elif cmd=='TAKE_CONTROL':
            self.mode=req['mode']
            out.update(mode=self.mode,motion_sent=False)
        elif cmd=='RELEASE':
            self.mode='observe'
            out.update(mode=self.mode,motion_sent=False)
        elif cmd=='COMMAND':
            if self.mode=='gated':
                assert self.snapshots[req['target_token']]==req['action_counts']
            self.state=req['action_counts'].copy()
            sent=self.state.copy()
            if self.ack_mismatch:
                sent[0]+=1
            out.update(sent_counts=sent,motion_sent=True,motion_complete=False)
        return out


def arm(tmp_path, transport=None):
    return EspNowArmAdapter(dict(backend='espnow_serial',port='/dev/nonexistent-test-follower',
        lock_directory=str(tmp_path),leader_mac='02:11:22:33:44:55',channel=2,
        target_max_age_ms=250),transport=transport or FakeBridge())


def test_constructor_no_io_connect_is_readonly(tmp_path):
    bridge=FakeBridge()
    device=arm(tmp_path,bridge)
    assert bridge.requests==[]
    device.connect()
    assert [r['cmd'] for r in bridge.requests]==['READ']
    device.close()
    assert [r['cmd'] for r in bridge.requests]==['READ']


def test_take_control_authorizes_without_motion(tmp_path):
    bridge=FakeBridge()
    device=arm(tmp_path,bridge).connect()
    device.take_control('gated',limits=limits())
    assert [r['cmd'] for r in bridge.requests]==['READ','TAKE_CONTROL']
    assert bridge.requests[-1]['speed_counts_per_s']==100
    assert not device.last_ack['motion_sent']
    device.close()
    assert bridge.requests[-1]['cmd']=='RELEASE'
    assert not any(r['cmd']=='COMMAND' for r in bridge.requests)


def test_target_token_survives_intervening_feedback_read(tmp_path):
    bridge=FakeBridge()
    device=arm(tmp_path,bridge).connect()
    device.take_control('gated',limits=limits())
    source=EspNowLeaderSource(device)
    command=source.read()
    token=device.selected_snapshot['target_token']
    bridge.target=[2002]*6
    device.read_state()  # an unrelated newer target must not replace selection
    executor=CountsSafeExecutor(device,limits(),enable_motion=True)
    sent=executor.execute(command.action)
    np.testing.assert_array_equal(sent,[2001]*6)
    request=[r for r in bridge.requests if r['cmd']=='COMMAND'][-1]
    assert request['target_token']==token
    assert request['action_counts']==[2001]*6
    assert command.source.startswith('espnow')
    assert command.source_monotonic_s>=command.request_monotonic_s
    device.close()


def test_gated_cannot_change_expert_target(tmp_path):
    bridge=FakeBridge()
    device=arm(tmp_path,bridge).connect()
    device.take_control('gated',limits=limits())
    EspNowLeaderSource(device).read()
    with pytest.raises(SafetyError,match='exact target'):
        device.move([2002]*6,200)
    assert not any(r['cmd']=='COMMAND' for r in bridge.requests)
    device.close()


def test_auto_allows_policy_targets_and_ack_is_exact(tmp_path):
    bridge=FakeBridge()
    device=arm(tmp_path,bridge).connect()
    device.take_control('auto',limits=limits())
    executor=CountsSafeExecutor(device,limits(),enable_motion=True)
    sent=executor.execute([2002.2]*6)
    np.testing.assert_array_equal(sent,[2002]*6)
    assert 'target_token' not in bridge.requests[-1]
    bridge.ack_mismatch=True
    with pytest.raises(HardwareError,match='ACK'):
        executor.execute([2003]*6)
    before=len(bridge.requests)
    device.close()
    assert len(bridge.requests)==before  # no release/retry after ambiguous result


def test_no_motion_retries_on_transport_failure(tmp_path):
    bridge=FakeBridge()
    device=arm(tmp_path,bridge).connect()
    device.take_control('auto',limits=limits())
    bridge.failed=True
    with pytest.raises(HardwareError,match='ambiguous'):
        device.move([2001]*6,200)
    count=len(bridge.requests)
    with pytest.raises(HardwareError,match='faulted'):
        device.move([2001]*6,200)
    assert len(bridge.requests)==count
    device.close()
    assert len(bridge.requests)==count


@pytest.mark.parametrize('bad', [[1]*5,[2000.1]*6,[float('nan')]*6,[-1]*6,[4097]*6,[True]*6])
def test_counts_strict_wire_values(bad):
    with pytest.raises(ValueError):
        counts6(bad)


def test_count_executor_mock_no_ik_and_float_quantization():
    mock=MockArm([2000]*6).connect()
    executor=CountsSafeExecutor(mock,limits(False),enable_motion=True)
    np.testing.assert_array_equal(executor.execute([2000.6]*6),[2001]*6)
    assert mock.ik_checks==[]
    with pytest.raises(SafetyError):
        executor.execute([2050]*6)
    assert len(mock.commands)==1
    assert executor.faulted


def test_no_enable_no_move():
    mock=MockArm([2000]*6).connect()
    with pytest.raises(MotionDisabledError):
        CountsSafeExecutor(mock,limits()).execute([2001]*6)
    assert mock.commands==[]


def test_expired_deadline_sends_nothing():
    mock=MockArm([2000]*6).connect()
    executor=CountsSafeExecutor(mock,limits(),enable_motion=True)
    with pytest.raises(SafetyError,match='deadline'):
        executor.execute([2001]*6,deadline_monotonic_s=time.monotonic()-1)
    assert mock.commands==[]


def test_take_requires_calibration_and_mac(tmp_path):
    bridge=FakeBridge()
    device=arm(tmp_path,bridge).connect()
    with pytest.raises(SafetyError,match='validated'):
        device.take_control(limits=limits(False))
    device.config['leader_mac']=None
    with pytest.raises(ValueError,match='MAC'):
        device.take_control(limits=limits())
    assert not any(r['cmd']=='TAKE_CONTROL' for r in bridge.requests)
    device.close()
