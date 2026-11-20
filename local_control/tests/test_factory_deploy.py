"""Factory deployment contracts; all hardware is simulated, no USB access."""
from copy import deepcopy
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

from nexarm_act.factory_control import FactoryController, FactorySerial, frame, position_frames, decode_observation, encode_observation
from nexarm_act.hardware import CameraFrame, HardwareError, SafetyError
from nexarm_act.local_deploy import DeploySource, make_server
from nexarm_act.remote_wire import decode_packet, request
from nexarm_act.run_factory_act import DeployClient, ObservationConnection, execute_trial, shadow_measure, summarize

ROOT = Path(__file__).resolve().parents[2]/"local_control/tests/fixtures"


def config():
    value = json.loads((ROOT/'configs/deploy.factory.local.json').read_text())
    value['calibration_id'] = 'TEST-ONLY'
    value['safety']['validated_on_hardware'] = True
    return value


class Transport:
    def __init__(self):
        self.state = [2048]*6
        self.writes = []
        self.fail = False
    def feedback(self):
        return {'command':11, 'servo_units':'raw_counts', 'servo_positions':self.state.copy(),
                'raw_args_hex':struct.pack('<12h',*([0]*6+self.state)).hex()}
    def write(self,payload,**kwargs):
        self.writes.append(payload)
        if self.fail:
            raise HardwareError('ambiguous write')
    def close(self): pass


def control(**kwargs):
    timer = [10.]
    transport = Transport()
    controller = FactoryController(config(),transport,allow_motion=True,leader_off=True,clock=lambda:timer[0],**kwargs)
    return controller,transport,timer


def command(controller,timer,sequence=1,action=None):
    stamp=timer[0]
    token=controller.remember(sequence,stamp,stamp,[2048]*6)
    return {'request_id':uuid4().hex,'service_epoch':controller.epoch,'lease':controller.lease,
            'observation_token':token,'action':action or [2050]*6}


def test_factory_documented_wire_examples_and_no_master_remapping():
    assert frame(1,3,bytes([0x29,10])).hex() == 'ffff010403290ac4'
    assert frame(1,3,bytes([0x2a,0,8])).hex() == 'ffff0105032a0008c4'
    payload=position_frames([1500,1600,1700,1800,1900,2000],200,10)
    assert len(payload)==84
    for index in range(6):
        item=payload[index*14:(index+1)*14]
        assert item[:5] == bytes([255,255,index+1,10,3])
        assert sum(item[2:]) & 255 == 255
        assert struct.unpack('<BBHHH',item[5:-1]) == (41,10,1500+index*100,0,200)


def test_no_motion_on_construction_reads_or_authorization(tmp_path):
    c,t,clock=control(audit_path=tmp_path/'audit.jsonl')
    assert not t.writes
    c.read(); c.arm(); c.disarm(); c.close()
    assert not t.writes
    assert [json.loads(line)['event'] for line in (tmp_path/'audit.jsonl').read_text().splitlines()] == ['armed','disarm','disarm']


@pytest.mark.parametrize('detached', [False, True])
def test_health_detects_serial_reenumeration_without_query(monkeypatch, detached):
    import os
    import stat
    transport = FactorySerial({'port':'/dev/serial/by-id/test'})
    transport.arm = SimpleNamespace(_fd=123)
    monkeypatch.setattr(os, 'fstat', lambda fd: SimpleNamespace(st_mode=stat.S_IFCHR, st_nlink=0 if detached else 1, st_rdev=188))
    monkeypatch.setattr(os, 'stat', lambda path: SimpleNamespace(st_rdev=189 if detached else 188))
    c,t,_ = control()
    c.transport = transport
    source = DeploySource(c, SimpleNamespace(close=lambda:None))
    source.frame = object()
    value = source.health()
    assert value['serial_connected'] is (not detached)
    assert value['hardware_connected'] is (not detached)
    assert not t.writes


def test_connection_reports_disconnected_serial_before_motion(monkeypatch, tmp_path):
    from nexarm_act import run_factory_act
    token=tmp_path/'token'; token.write_text('test-token'); token.chmod(0o600)
    client=DeployClient({'base_url':'http://127.0.0.1:18767','token_file':str(token),'timeout_s':1})
    calls=[]
    def get_health(url, secret, path, **kwargs):
        calls.append(path)
        return {'protocol':run_factory_act.PROTOCOL,'serial_connected':False,'hardware_connected':False}
    monkeypatch.setattr(run_factory_act,'request',get_health)
    with pytest.raises(HardwareError,match='串口已断开或重新枚举'):
        client.connect()
    assert calls==['/v1/deploy/health'] and client.lease is None


@pytest.mark.parametrize('error', ["(5, 'Input/output error')", "[Errno 5] Input/output error", 'untrusted credential-bearing error'])
def test_deploy_serial_io_error_is_actionable_and_other_errors_remain_private(monkeypatch, error):
    from urllib.error import HTTPError
    from nexarm_act import remote_wire
    class Opener:
        def open(self, req, timeout):
            raise HTTPError(req.full_url,409,'Conflict',{},io.BytesIO(json.dumps({'error':error}).encode()))
    monkeypatch.setattr(remote_wire,'build_opener',lambda *args:Opener())
    expected='串口 I/O 错误' if 'Input/output error' in error else '本地观察服务返回错误'
    with pytest.raises(HardwareError,match=expected) as exc:
        request('http://127.0.0.1:18767','test-token','/v1/deploy/reset/start',body={})
    assert 'HTTP 409' in str(exc.value)
    assert 'credential-bearing' not in str(exc.value)


def test_connection_reports_latched_motion_fault_without_motion_request(monkeypatch,tmp_path):
    from nexarm_act import run_factory_act
    token=tmp_path/'token';token.write_text('test-token');token.chmod(0o600)
    client=DeployClient({'base_url':'http://127.0.0.1:18768','token_file':str(token),'timeout_s':1})
    calls=[]
    def get_health(url,secret,path,**kwargs):
        calls.append(path)
        return {'protocol':run_factory_act.PROTOCOL,'fault':'joint did not follow',
                'service_revision':'test-revision','motion_batches_sent':6,'reset_status':{'status':'failed'}}
    monkeypatch.setattr(run_factory_act,'request',get_health)
    with pytest.raises(HardwareError,match='joint did not follow.*已发送目标组数=6'):
        client.connect()
    assert calls==['/v1/deploy/health'] and client.lease is None


def test_legacy_fault_uses_action_chunk_name_and_partial_frame_count(monkeypatch,tmp_path):
    from nexarm_act import run_factory_act
    token=tmp_path/'token';token.write_text('test-token');token.chmod(0o600)
    client=DeployClient({'base_url':'http://127.0.0.1:18767','token_file':str(token),'timeout_s':1})
    monkeypatch.setattr(run_factory_act,'request',lambda *args,**kwargs:{
        'protocol':run_factory_act.PROTOCOL,'fault':'SafetyError: pi chunk target too far from measured feedback',
        'action_chunk_status':{'actions_sent':9,'actions_total':10}})
    with pytest.raises(HardwareError) as exc:client.connect()
    assert 'action chunk target too far' in str(exc.value)
    assert '9/10' in str(exc.value) and 'pi chunk' not in str(exc.value)


@pytest.mark.parametrize('gate',['motion','leader','validation','calibration'])
def test_local_motion_gates(gate):
    c,t,_=control()
    if gate=='motion': c.allow_motion=False
    if gate=='leader': c.leader_off=False
    if gate=='validation': c.config['safety']['validated_on_hardware']=False
    if gate=='calibration': c.config['calibration_id']=None
    with pytest.raises(SafetyError): c.arm()
    assert not t.writes


@pytest.mark.parametrize('allow_motion,leader_off',[(False,False),(True,False),(False,True)])
def test_skip_commissioning_requires_local_motion_declarations(allow_motion,leader_off):
    with pytest.raises(ValueError,match='requires'):
        FactoryController(config(),Transport(),allow_motion=allow_motion,
                          leader_off=leader_off,skip_commissioning=True)


@pytest.mark.parametrize('guard',[None,'bounds','step','tracking','stale','gap'])
def test_explicit_trial_keeps_runtime_guards_and_validation_history(tmp_path,guard):
    cfg=config();cfg['calibration_id']=None;cfg['safety']['validated_on_hardware']=False
    original=deepcopy(cfg);timer=[10.];t=Transport();audit=tmp_path/'audit.jsonl'
    c=FactoryController(cfg,t,allow_motion=True,leader_off=True,skip_commissioning=True,
                        clock=lambda:timer[0],audit_path=audit)
    health=DeploySource(c,SimpleNamespace(close=lambda:None)).health()
    assert health['commissioning_skipped'] is True and cfg==original
    c.arm();assert not t.writes
    timer[0]+=.034;body=command(c,timer)
    if guard=='bounds':body['action']=[5000]*6
    if guard=='step':body['action']=[2100]*6
    if guard=='tracking':t.state=[2100]*6
    if guard=='stale':
        body['observation_token']=c.remember(1,timer[0]-1,timer[0]-1,t.state)
    if guard=='gap':timer[0]+=.06
    if guard:
        with pytest.raises(SafetyError):c.command(body)
        assert not t.writes and c.fault and c.lease is None
    else:
        assert c.command(body)['wire_written'] and len(t.writes)==1
    c.close()
    assert cfg==original
    record=json.loads(audit.read_text().splitlines()[0])
    assert record['event']=='commissioning_skipped' and record['hardware_validation_passed'] is False


def test_valid_command_exact_counts_and_unacknowledged_wire():
    c,t,clock=control(); c.arm(); clock[0]+=.034
    result=c.command(command(c,clock))
    assert len(t.writes)==1 and result['sent_counts']==[2050]*6
    assert result['wire_written'] and not result['controller_acknowledged']
    assert not result['motion_complete'] and not result['synchronized_servo_write']


@pytest.mark.parametrize('failure',['bounds','step','rate','nan','epoch','lease','stale','gap','tracking','unknown_snapshot'])
def test_rejections_never_write_and_fault_latch(failure):
    c,t,clock=control(); c.arm(); clock[0]+=.034
    body=command(c,clock)
    if failure=='bounds': body['action']=[5000]*6
    if failure=='step': body['action']=[2100]*6
    if failure=='rate': body['action']=[2059]*6
    if failure=='nan': body['action']=[float('nan')]*6
    if failure=='epoch': body['service_epoch']='wrong'
    if failure=='lease': clock[0]+=1
    if failure=='stale':
        c.snapshots.clear()
        body['observation_token']=c.remember(1,clock[0]-1,clock[0]-1,t.state)
    if failure=='gap': clock[0]+=.06
    if failure=='tracking':
        t.state=[2100]*6; body['action']=[2100]*6
    if failure=='unknown_snapshot': body['observation_token']='missing'
    with pytest.raises((SafetyError,ValueError)): c.command(body)
    assert not t.writes and c.lease is None and c.fault
    with pytest.raises(SafetyError): c.arm()


def test_replay_and_reused_observation_rejected():
    for reuse_request in [True,False]:
        c,t,clock=control(); c.arm(); clock[0]+=.034
        body=command(c,clock); c.command(body); clock[0]+=.034
        if not reuse_request: body['request_id']=uuid4().hex
        with pytest.raises(SafetyError): c.command(body)
        assert len(t.writes)==1


def test_partial_write_is_not_retried_and_logged_before_send(tmp_path):
    path=tmp_path/'audit.jsonl'
    c,t,clock=control(audit_path=path); c.arm(); clock[0]+=.034
    t.fail=True
    with pytest.raises(HardwareError): c.command(command(c,clock))
    assert len(t.writes)==1 and c.fault and c.lease is None
    events=[json.loads(line)['event'] for line in path.read_text().splitlines()]
    assert events==['armed','send_attempt','disarm']
    c.close()


def test_stale_observation_uses_laptop_clock_not_server_clock():
    c,t,clock=control(); clock[0]=1_000_000.; c.arm(); clock[0]+=.034
    assert c.command(command(c,clock))['ok']


def test_read_only_http_observation_and_authentication():
    c,t,clock=control()
    source=DeploySource(c,SimpleNamespace(close=lambda:None))
    source.frame=CameraFrame(np.zeros((480,640,3),dtype=np.uint8),clock[0],frame_number=1)
    server=make_server(source,'test-token',port=0)
    thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
    url=f'http://127.0.0.1:{server.server_port}'
    try:
        with pytest.raises(HardwareError): request(url,'wrong-token','/v1/deploy/health')
        packet=request(url,'test-token','/v1/deploy/observe',body={'request_id':uuid4().hex,'after_frame':-1},binary=True)
        image,meta=decode_observation(packet)
        assert image.shape==(480,640,3) and meta['state_counts']==t.state
        assert meta['observation_token'] and not t.writes
        with pytest.raises(HardwareError):
            request(url,'test-token','/v1/deploy/command',body={'request_id':uuid4().hex,'action':[2048]*6})
        assert not t.writes
    finally:
        server.shutdown(); server.server_close(); thread.join(); c.close()


def test_timing_diagnostic_rejects_slow_loop():
    cfg={'fps':30,'max_inference_s':.025,'max_cycle_s':.05}
    rows=[{'server_start_s':i/30,'cycle_s':.02,'inference_s':.008,'observation_s':.012} for i in range(30)]
    assert summarize(rows,cfg)['timing_ready']
    rows[5]['cycle_s']=.06
    assert not summarize(rows,cfg)['timing_ready']


def test_pause_before_motion_always_disarms():
    calls=[]
    client=SimpleNamespace(arm=lambda:calls.append('arm'),disarm=lambda:calls.append('disarm'))
    policy=SimpleNamespace(reset=lambda:None)
    keys=SimpleNamespace(poll=lambda:[' '])
    assert execute_trial(client,policy,{'max_cycle_s':.05},keys,io.StringIO(),.2)==0
    assert calls==['arm','disarm']


def test_raw_rgb_observation_is_lossless_and_rejects_invalid_packets():
    import zipfile
    rgb=np.random.default_rng(12).integers(0,256,size=(480,640,3),dtype=np.uint8)
    decoded,meta=decode_observation(encode_observation(rgb,{'sequence':7}))
    assert np.array_equal(decoded,rgb) and meta=={'sequence':7}
    with pytest.raises(HardwareError): decode_observation(b'not a zip')
    with pytest.raises(HardwareError): decode_observation(b'x'*1_000_001)
    for shape in [(480,640),(240,320,3)]:
        with pytest.raises(HardwareError): encode_observation(np.zeros(shape,dtype=np.uint8),{})
    for compression in [zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED]:
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w',compression=compression) as archive:
            archive.writestr('rgb.u8',b'invalid image size')
            archive.writestr('metadata.json','{}')
        with pytest.raises(HardwareError): decode_observation(stream.getvalue())


def test_dual_raw_rgb_observation_requires_and_preserves_both_views():
    images={'front':np.full((480,640,3),17,dtype=np.uint8),
            'wrist':np.full((480,640,3),231,dtype=np.uint8)}
    packet=encode_observation(images,{'sequence':4})
    decoded,meta=decode_observation(packet,['observation.images.front','observation.images.wrist'])
    assert set(decoded)=={'front','wrist'} and meta['sequence']==4
    for key in images:np.testing.assert_array_equal(decoded[key],images[key])
    with pytest.raises(HardwareError):decode_observation(packet,['observation.images.front'])
    with pytest.raises(HardwareError):encode_observation({**images,'side':images['front']},{})


def test_dual_deploy_observation_validates_camera_identity_and_fresh_frame_numbers(monkeypatch,tmp_path):
    from nexarm_act import run_factory_act
    token=tmp_path/'token';token.write_text('test-token');token.chmod(0o600)
    cfg={'base_url':'http://127.0.0.1:18767','token_file':str(token),'timeout_s':1,
         'max_round_trip_s':1,'cameras':{'front':{'serial':'front-1'},'wrist':{'serial':'wrist-2'}},
         'max_pair_skew_s':.03,'persistent_observations':False}
    client=DeployClient(cfg);client.health={'service_epoch':'test-epoch'}
    image={'front':np.zeros((480,640,3),np.uint8),'wrist':np.ones((480,640,3),np.uint8)}
    n=[0]
    def endpoint(url,secret,path,**kwargs):
        n[0]+=1;stamp=10+n[0]
        meta={'protocol':run_factory_act.PROTOCOL,'service_epoch':'test-epoch',
              'clock_domain':'laptop_monotonic','request_id':kwargs['body']['request_id'],
              'sequence':n[0],'camera_frame_number':n[0]*6, 'state_counts':[2048]*6,
              'raw_feedback':Transport().feedback(),'state_receive_monotonic_s':stamp,
              'cameras':{name:{'serial':serial,'frame_number':n[0]*6,'receive_monotonic_s':stamp+.001,
                  'device_timestamp_ms':n[0]*200.,'timestamp_domain':'timestamp_domain.global_time'}
                  for name,serial in [('front','front-1'),('wrist','wrist-2')]}}
        if n[0]==2:meta['cameras']['wrist']['frame_number']=6
        return encode_observation(image,meta)
    monkeypatch.setattr(run_factory_act,'request',endpoint)
    views,_,_,_=client.observe()
    assert set(views)=={'front','wrist'}
    with pytest.raises(HardwareError,match='时间戳无效'):client.observe()


def test_lost_arm_response_still_sends_disarm(monkeypatch,tmp_path):
    from nexarm_act import run_factory_act
    path=tmp_path/'token';path.write_text('test-token');path.chmod(0o600)
    client=DeployClient({'base_url':'http://127.0.0.1:18767','token_file':str(path),'timeout_s':.2})
    client.health={'service_epoch':'test-epoch'}
    calls=[]
    def endpoint(url,token,path,**kwargs):
        calls.append(path)
        if path.endswith('/arm'): raise HardwareError('arm response lost')
        return {'ok':True}
    monkeypatch.setattr(run_factory_act,'request',endpoint)
    with pytest.raises(HardwareError):
        execute_trial(client,SimpleNamespace(reset=lambda:None),{},SimpleNamespace(poll=lambda:[]),io.StringIO(),1)
    assert calls==['/v1/deploy/arm','/v1/deploy/disarm']
    assert client.lease is None and not client.arm_pending


def test_execute_sends_one_first_action_then_operator_pauses(monkeypatch):
    from nexarm_act import run_factory_act
    calls=[]
    action=np.arange(6,dtype=np.float32)+2048
    client=SimpleNamespace(
        arm=lambda:calls.append('arm'),disarm=lambda:calls.append('disarm'),
        observe=lambda:(np.zeros((480,640,3),dtype=np.uint8),np.full(6,2048),{'observation_token':'one'},.001),
        send=lambda value,meta:(calls.append(value.tolist()) or {'wire_written':True}))
    monkeypatch.setattr(run_factory_act,'propose',lambda *args:(action,.001))
    events=iter([[],[],[' ']])
    log=io.StringIO()
    result=execute_trial(client,SimpleNamespace(reset=lambda:None),
                         {'fps':30,'max_cycle_s':.2,'max_inference_s':.025},
                         SimpleNamespace(poll=lambda:next(events)),log,1)
    assert result==1 and calls==['arm',action.tolist(),'disarm']
    assert [json.loads(line)['stage'] for line in log.getvalue().splitlines()]==['send_attempt','wire_written']


def test_slow_observation_is_diagnostic_only_execution_still_rejects(monkeypatch,tmp_path):
    from nexarm_act import run_factory_act
    path=tmp_path/'token';path.write_text('test-token');path.chmod(0o600)
    cfg={'base_url':'http://127.0.0.1:18767','token_file':str(path),'timeout_s':.5,'max_round_trip_s':.08,'persistent_observations':False}
    client=DeployClient(cfg);client.health={'service_epoch':'test-epoch'}
    sequence=[0]
    timer=iter([0,.09,.091,1,1.09,1.091])
    monkeypatch.setattr(run_factory_act.time,'monotonic',lambda:next(timer))
    def endpoint(url,token,path,**kwargs):
        sequence[0]+=1
        meta={'protocol':run_factory_act.PROTOCOL,'service_epoch':'test-epoch',
              'clock_domain':'laptop_monotonic','request_id':kwargs['body']['request_id'],
              'sequence':sequence[0],'camera_frame_number':sequence[0],
              'state_counts':[2048]*6,'raw_feedback':Transport().feedback()}
        return encode_observation(np.zeros((480,640,3),dtype=np.uint8),meta)
    monkeypatch.setattr(run_factory_act,'request',endpoint)
    _,_,_,elapsed=client.observe(enforce_timing=False)
    assert elapsed==pytest.approx(.091) and client.last_observation_timing['round_trip_budget_exceeded']
    with pytest.raises(HardwareError,match='超出预算'):client.observe()
    client.lease='active'
    with pytest.raises(SafetyError):client.observe(enforce_timing=False)


def test_shadow_reports_slow_samples_without_relaxing_readiness(monkeypatch):
    from nexarm_act import run_factory_act
    monkeypatch.setattr(run_factory_act.time,'sleep',lambda _:None)
    readonly=[]
    def observe(**kwargs):
        readonly.append(kwargs)
        return np.zeros((480,640,3),dtype=np.uint8),np.full(6,2048),{},.081
    client=SimpleNamespace(observe=observe,health={},last_observation_timing={'request_s':.080,'decode_s':.001})
    policy=SimpleNamespace(reset=lambda:None,propose=lambda obs:np.full((30,6),2048))
    cfg={'fps':30,'max_inference_s':.025,'max_cycle_s':.05,'max_round_trip_s':.08}
    result=shadow_measure(client,policy,cfg,30,io.StringIO())
    assert result['samples']==30 and result['measurement_complete']
    assert result['observation_budget_exceeded_samples']==30 and not result['timing_ready']
    assert result['motion_commands_sent']==0 and readonly==[{'enforce_timing':False}]*33


def test_shadow_local_failure_returns_diagnostic_and_no_readiness():
    def observe(**kwargs):raise HardwareError('feedback query exceeded local latency bound')
    cfg={'fps':30,'max_inference_s':.025,'max_cycle_s':.05}
    result=shadow_measure(SimpleNamespace(observe=observe),SimpleNamespace(reset=lambda:None),cfg,60,io.StringIO())
    assert not result['measurement_complete'] and not result['timing_ready']
    assert result['samples']==0 and result['motion_commands_sent']==0
    assert result['error_phase']=='warmup' and 'feedback query' in result['error']


def test_observation_pairs_frame_arriving_during_feedback_query():
    c,t,clock=control()
    source=DeploySource(c,SimpleNamespace(close=lambda:None))
    image=np.zeros((480,640,3),dtype=np.uint8)
    source.frame=CameraFrame(image,clock[0]-.025,frame_number=1)
    def feedback():
        clock[0]+=.015
        source.frame=CameraFrame(image,clock[0]-.003,frame_number=2)
        return Transport.feedback(t)
    t.feedback=feedback
    _,meta=decode_observation(source.observe(uuid4().hex,after_frame=0))
    assert meta['camera_frame_number']==2
    assert abs(meta['state_receive_monotonic_s']-meta['camera_receive_monotonic_s'])==pytest.approx(.003)
    assert not t.writes


def test_observation_still_rejects_when_all_available_frames_too_old():
    c,t,clock=control()
    source=DeploySource(c,SimpleNamespace(close=lambda:None))
    source.frame=CameraFrame(np.zeros((480,640,3),dtype=np.uint8),clock[0]-.04,frame_number=1)
    with pytest.raises(HardwareError,match='pairing'):
        source.observe(uuid4().hex,after_frame=0)
    assert not t.writes


def test_pairing_can_use_next_frame_without_relaxing_timestamp_limit(monkeypatch):
    c,t,clock=control()
    source=DeploySource(c,SimpleNamespace(close=lambda:None))
    image=np.zeros((480,640,3),dtype=np.uint8)
    source.frame=CameraFrame(image,clock[0]-.04,frame_number=1)
    def next_frame(timeout):
        source.frame=CameraFrame(image,clock[0]+.004,frame_number=2)
    monkeypatch.setattr(source.condition,'wait',next_frame)
    _,meta=decode_observation(source.observe(uuid4().hex,after_frame=0))
    assert meta['camera_frame_number']==2 and meta['pairing_skew_s']==pytest.approx(.004)
    assert meta['service_revision']=='factory-deploy-dual-camera-v29-aurora-recovery'
    assert source.last_pairing['accepted'] and not t.writes


def test_pairing_error_reports_measured_skew_and_revision():
    c,t,clock=control()
    source=DeploySource(c,SimpleNamespace(close=lambda:None))
    source.frame=CameraFrame(np.zeros((480,640,3),dtype=np.uint8),clock[0]-.07,frame_number=4)
    with pytest.raises(HardwareError,match=r'skew=70.0ms limit=30.0ms feedback_query=0.0ms frame=4'):
        source.observe(uuid4().hex,after_frame=0)
    assert source.health()['service_revision']=='factory-deploy-dual-camera-v29-aurora-recovery'
    assert source.last_pairing['accepted'] is False and not t.writes


def test_maintenance_restart_can_preserve_explicit_reset_requirement(monkeypatch,tmp_path):
    from nexarm_act import local_deploy
    c,t,clock=control()
    observed=[]
    monkeypatch.setattr(local_deploy,'FactorySerial',lambda config:t)
    monkeypatch.setattr(t,'connect',lambda:None,raising=False)
    monkeypatch.setattr(t,'close',lambda:None,raising=False)
    monkeypatch.setattr(local_deploy,'FactoryController',lambda *args,**kwargs:c)
    monkeypatch.setattr(local_deploy,'token_file',lambda path:'test-token')
    monkeypatch.setattr(local_deploy,'RealSenseCamera',lambda config:None)
    class Source:
        def __init__(self,controller,*args):self.controller=controller
        def start(self):observed.append(self.controller.reset_required)
        def close(self):self.controller.close()
    class Server:
        def serve_forever(self):raise KeyboardInterrupt
        def server_close(self):pass
    monkeypatch.setattr(local_deploy,'DeploySource',Source)
    monkeypatch.setattr(local_deploy,'make_server',lambda *a,**k:Server())
    config=Path(__file__).resolve().parents[1]/'configs/deploy.factory.local.json'
    result=local_deploy.main(['--config',str(config),'--token-file','unused',
                             '--audit',str(tmp_path/'audit.jsonl'),'--require-initial-reset'])
    assert result==0 and observed==[True] and c.reset_required and not t.writes


def test_pairing_future_frame_outside_limit_is_rejected():
    c,t,clock=control()
    source=DeploySource(c,SimpleNamespace(close=lambda:None))
    source.frame=CameraFrame(np.zeros((480,640,3),dtype=np.uint8),clock[0]+.05,frame_number=4)
    with pytest.raises(HardwareError,match='pairing'):
        source.observe(uuid4().hex,after_frame=0)
    assert source.last_pairing['accepted'] is False and not t.writes


def test_observation_keepalive_reuses_socket_and_never_writes_motion():
    c,t,clock=control()
    source=DeploySource(c,SimpleNamespace(close=lambda:None))
    server=make_server(source,'test-token',port=0)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    connection=ObservationConnection(f'http://127.0.0.1:{server.server_port}','test-token',1)
    try:
        previous_socket=None
        for index in range(3):
            source.frame=CameraFrame(np.zeros((480,640,3),dtype=np.uint8),clock[0],frame_number=index+1)
            payload=connection.observe({'request_id':uuid4().hex,'after_frame':index})
            _,meta=decode_observation(payload)
            assert meta['camera_frame_number']==index+1
            assert connection.connection.sock is not None
            if previous_socket is not None:assert connection.connection.sock is previous_socket
            previous_socket=connection.connection.sock
        assert not t.writes and connection.last_timing['response_bytes']>900000
    finally:
        connection.close();server.shutdown();server.server_close();thread.join();c.close()


def test_observation_keepalive_auth_failure_closes_connection_no_retry():
    c,t,clock=control()
    source=DeploySource(c,SimpleNamespace(close=lambda:None))
    server=make_server(source,'test-token',port=0)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    connection=ObservationConnection(f'http://127.0.0.1:{server.server_port}','wrong-token',1)
    try:
        with pytest.raises(HardwareError,match='HTTP 401'):
            connection.observe({'request_id':uuid4().hex,'after_frame':-1})
        assert connection.connection.sock is None and not t.writes
    finally:
        connection.close();server.shutdown();server.server_close();thread.join();c.close()


def test_camera_fault_does_not_block_cancelling_existing_action_operation():
    from uuid import uuid4
    c,t,_=control()
    calls=[]
    class Executor:
        def cancel(self,body):
            calls.append(body)
            return {'status':'cancelled','operation_id':body['operation_id']}
        def start(self,body):raise AssertionError('start invoked with failed camera')
        def heartbeat(self,body):raise AssertionError('heartbeat invoked with failed camera')
    source=DeploySource(c,SimpleNamespace(close=lambda:None),policy_chunker=Executor())
    source.error='RuntimeError'
    server=make_server(source,'test-token',port=0)
    worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
    try:
        body={'request_id':uuid4().hex,'service_epoch':c.epoch,'operation_id':uuid4().hex}
        result=request(f'http://127.0.0.1:{server.server_port}','test-token','/v1/deploy/action-chunk/cancel',body=body)
        assert result['status']=='cancelled' and len(calls)==1
        assert not t.writes
    finally:server.shutdown();server.server_close();worker.join()
