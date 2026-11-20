"""Regression replays use a fake clock and serial transport; no robot access."""
from copy import deepcopy
from uuid import uuid4

import numpy as np
import pytest

from nexarm_act.policy_chunk import PolicyChunkExecutor
from chunk_fixture import setup


def replay(*,binary=True):
    cfg,timer,t,c,w=setup()
    t.state=[1097,2116,1870,2589,2078,1733]
    actions=np.array([
        [1212,2230,1908,2654,2084,0],
        [1339,2238,1916,2660,2086,0],
        [1610,2235,1914,2657,2089,0],
        [1788,2242,1910,2640,2089,0],
        [1901,2246,1904,2640,2092,0],
        [1981,2278,1881,2658,2093,0],
        [2004,2344,1860,2719,2083,0],
        [2001,2383,1866,2809,2076,0],
        [2026,2387,1872,2863,2082,0],
        [2039,2386,1878,2886,2086,0]])
    if not binary:actions[:,5]=1733
    token=c.remember(1,timer[0],timer[0],np.array(t.state))
    body={'request_id':uuid4().hex,'service_epoch':c.epoch,
          'observation_token':token,'actions':actions.tolist(),'binary_gripper':binary}
    w.start(body,launch_worker=False)
    for _ in range(3):tick(timer,c,w)
    t.follow=False
    t.state=[1247,2212,1870,2658,2083,1572]
    return cfg,timer,t,c,w,actions


def tick(timer,c,w):
    timer[0]=max(timer[0],w.due)
    w.heartbeat({'service_epoch':c.epoch,'operation_id':w.operation['operation_id']})
    return w.tick()


def test_logged_541_count_pending_target_waits_then_sends_all_targets_once():
    cfg,timer,t,c,w,actions=replay()
    result=tick(timer,c,w)
    assert result['status']=='running' and result['waiting_for_arm']
    assert result['pending_frame']==4 and result['error_counts'][0]==541
    assert len(t.writes)==3 and c.last_action[0]==1610
    # Let the already-written target catch up; do not resend it.
    tick(timer,c,w)
    t.state[0]=1450;t.follow=True
    for _ in range(8):
        result=tick(timer,c,w)
        if result['status']!='running':break
    assert result['status']=='succeeded' and result['actions_sent']==10
    assert result['arm_wait_s']==pytest.approx(.4)
    np.testing.assert_array_equal(np.array([target for _,target in t.writes])[:,:5],actions[:,:5])
    assert np.all(np.diff([stamp for stamp,_ in t.writes])>=.2-1e-8)
    assert not c.fault and not c.reset_required and not result['pose_reached']


def test_permanent_arm_stall_stops_after_bounded_wait_without_more_writes():
    cfg,timer,t,c,w,actions=replay()
    for _ in range(15):
        result=tick(timer,c,w)
        if result['status']!='running':break
    assert result['status']=='failed' and result['actions_sent']==3
    assert 'arm feedback wait timed out' in result['reason']
    assert 'axis 1' in result['reason'] and 'limit 512' in result['reason']
    assert 2<=result['arm_wait_s']<2.21
    assert c.reset_required and c.fault is None and c.lease is None
    tick(timer,c,w)
    assert len(t.writes)==3


@pytest.mark.parametrize('cancel',[True,False])
def test_heartbeat_and_operator_cancel_remain_active_while_arm_waits(cancel):
    cfg,timer,t,c,w,_=replay();tick(timer,c,w)
    if cancel:w.cancel()
    else:timer[0]+=1.01
    result=w.tick()
    assert result['status']=='cancelled' and len(t.writes)==3
    assert not result['waiting_for_arm'] and c.lease is None


def test_already_written_target_exceeding_tracking_limit_still_stops_immediately():
    cfg,timer,t,c,w,_=replay()
    t.state[0]=1097  # Last written target 1610 is already 513 away.
    result=tick(timer,c,w)
    assert result['status']=='failed' and len(t.writes)==3
    assert 'measured tracking error' in result['reason'] and 'error -513' in result['reason']
    assert c.reset_required


def test_continuous_count_clients_keep_previous_immediate_tracking_behavior():
    cfg,timer,t,c,w,_=replay(binary=False)
    result=tick(timer,c,w)
    assert result['status']=='failed' and len(t.writes)==3
    assert 'target too far' in result['reason'] and not result.get('arm_feedback_pacing',False)


@pytest.mark.parametrize('key,value',[('max_wait_s',0),('max_wait_s',2.01),
    ('max_total_wait_s',4.01),('max_total_wait_s',float('nan')),('max_wait_s',True)])
def test_invalid_arm_wait_settings_rejected_without_motion(key,value):
    cfg,timer,t,c,w=setup();settings=deepcopy(cfg['pi_control'])
    settings['arm_feedback_pacing'][key]=value
    with pytest.raises(ValueError,match='invalid arm feedback pacing'):
        PolicyChunkExecutor(c,settings,enabled=True)
    assert not t.writes


def test_total_wait_budget_is_enforced_across_separate_waits():
    cfg,timer,t,c,w,_=replay()
    w.arm_pacing['max_total_wait_s']=.4
    tick(timer,c,w)
    t.state[0]=1450
    tick(timer,c,w)  # Pending frame 4 now fits; prior wait was .2 seconds.
    assert len(t.writes)==4
    t.state[0]=1450  # Frame 6 later needs 531 counts while last target is within 512.
    for _ in range(10):
        result=tick(timer,c,w)
        if result['status']!='running':break
    assert result['status']=='failed' and 'arm feedback wait timed out' in result['reason']
    assert result['arm_wait_s']>=.4 and len(t.writes)==5
