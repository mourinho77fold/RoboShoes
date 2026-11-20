"""Dual-view deployment through ACT packets and the actual OpenPI wire codec."""
from contextlib import contextmanager
import json
from pathlib import Path
import struct
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from nexarm_pi05 import chunk_control, codec, initialize
from nexarm_pi05.config import load_config, validate
from nexarm_pi05.contract import Contract
from nexarm_pi05.hardware import act_modules, build_io, deploy_client_config, observe
from test_websocket import server as websocket_server

ROOT=Path(__file__).resolve().parents[1]
act_modules({})
# Import before any tests patch remote_wire.request: this module binds request
# at import time, and must use the real transport in the HTTP integration tests.
from nexarm_act import run_factory_act


def config():
    return load_config(ROOT/'configs/server.dual.execute.json')


def metadata():
    return {'action_dim':6,'fps':5,'image_keys':['observation.images.front','observation.images.wrist'],
        'image_key':None,'image_format':'RGB uint8 HWC (480,640,3)',
        'state_key':'observation.state','state_shape':[6],
        'state_units':'absolute servo counts, original training joint order',
        'action_units':'first five are absolute servo counts; sixth is a continuous score for binary gripper_closed (threshold at 0.5)',
        'action_names':['servo_1_count','servo_2_count','servo_3_count','servo_4_count','servo_5_count','gripper_closed'],
        'action_feature_units':['raw_count']*5+['binary_open_closed']}


@contextmanager
def device(tmp_path):
    act_modules({})
    from nexarm_act.factory_control import PROTOCOL, encode_observation
    from nexarm_act.factory_reset import load_initial_pose
    from nexarm_act.local_deploy import make_server
    pose,digest=load_initial_pose(config()['initial_pose_path'])
    identity=deploy_client_config(config())['cameras']
    state=pose['target_counts']
    requests=[]
    images={'front':np.full((480,640,3),(235,10,20),np.uint8),
            'wrist':np.full((480,640,3),(30,210,40),np.uint8)}
    class Source:
        controller=SimpleNamespace(log=lambda *a,**k:None,disarm=lambda *a,**k:None)
        sequence=0
        def health(self):
            return {'ok':True,'protocol':PROTOCOL,'hardware_connected':True,
                'clock_domain':'laptop_monotonic','simulation_only':False,'fault':None,
                'service_epoch':'dual-test-epoch','fps':5,'armed':False,'motion_batches_sent':0,
                'camera':{**identity['front'],'width':640,'height':480,'fps':5},
                'cameras':{name:{**cfg,'width':640,'height':480} for name,cfg in identity.items()},
                'initial_pose':{'target_counts':state,'pose_sha256':digest,'pose_id':pose['pose_id']},
                'local_motion_enabled':True,'leader_off_declared':True,'commissioning_skipped':True,
                'safety':{'lower':[0]*6,'upper':[4096]*6},
                'pi_chunk':{'enabled':True,'fps':5,'chunk_size':10,'max_step_counts':[512]*6,
                    'max_observation_age_s':2,'binary_gripper_supported':True,
                    'binary_gripper':{'open_count':1197,'closed_count':2717},
                    'binary_gripper_close_wait':{'supported':True,'max_total_wait_s':24}}}
        def observe(self,rid,after_frame):
            requests.append('observe')
            self.sequence+=1
            stamp=time.monotonic()
            camera_meta={name:{'serial':cfg['serial'],'frame_number':self.sequence,
                'receive_monotonic_s':stamp,'device_timestamp_ms':stamp*1000,
                'timestamp_domain':'timestamp_domain.global_time'} for name,cfg in identity.items()}
            return encode_observation(images,{'protocol':PROTOCOL,'service_epoch':'dual-test-epoch',
                'request_id':rid,'sequence':self.sequence,'camera_frame_number':self.sequence,
                'observation_token':'test-snapshot','state_counts':state,
                'raw_feedback':{'command':11,'servo_units':'raw_counts','servo_positions':state,
                    'raw_args_hex':struct.pack('<12h',*([0]*6+state)).hex()},
                'cameras':camera_meta,'camera_receive_monotonic_s':stamp,
                'state_request_monotonic_s':stamp,'state_receive_monotonic_s':stamp,
                'hardware_synchronized':False,'clock_domain':'laptop_monotonic'})
    source=Source()
    token=tmp_path/'arm.token';token.write_text('test-token');token.chmod(0o600)
    http=make_server(source,'test-token',port=0)
    thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
    cfg=config();cfg['robot'].update(base_url=f'http://127.0.0.1:{http.server_port}',token_file=str(token))
    try:yield cfg,source,requests,images
    finally:
        http.shutdown();http.server_close();thread.join(timeout=2)


def test_dual_default_profile_matches_act_cameras_reset_and_new_gripper_semantics():
    cfg=config()
    act=json.loads((ROOT.parent/'ACT/configs/deploy.act.chunk.dual-5hz.json').read_text())
    assert cfg['robot']['base_url']==act['base_url']
    assert cfg['model']['host']=='127.0.0.1' and cfg['model']['port']==8005
    assert deploy_client_config(cfg)['cameras']=={
        name:{k:settings[k] for k in ('serial','mount')}
        for name,settings in act['cameras'].items()}
    pose=initialize.load_target(cfg['initial_pose_path'])
    assert Path(cfg['initial_pose_path'])==(ROOT.parent/'ACT/configs'/act['initial_pose_file']).resolve()
    assert pose['target_counts']==[2785,2820,1034,2093,2080,1197]
    assert cfg['control']['fps']==5 and cfg['control']['execute_horizon']==10
    assert cfg['control']['binary_gripper']['threshold']==.5
    Contract(cfg).check_metadata(metadata(),execute=True)


def test_http_two_views_and_counts_reach_websocket_without_swapping_or_duplicate_frames(tmp_path):
    received=[]
    def handler(ws):
        ws.send(codec.pack(metadata()))
        for _ in range(2):
            payload=codec.unpack(ws.recv(timeout=3));received.append(payload)
            actions=np.tile(payload['observation.state'],(10,1));actions[:,5]=.8
            ws.send(codec.pack({'actions':actions}))
    with device(tmp_path) as (cfg,source,requests,images),websocket_server(handler,max_size=4*1024*1024) as port:
        cfg['model'].update(host='127.0.0.1',port=port)
        result=chunk_control.run(cfg,'pick shoe',2,tmp_path/'dual.jsonl')
        assert result['completed_steps']==2 and result['submitted_operations']==0
        assert requests==['observe','observe']
        for payload in received:
            assert payload['prompt']=='pick shoe'
            np.testing.assert_array_equal(payload['observation.state'],source.health()['initial_pose']['target_counts'])
            for name in ('front','wrist'):
                np.testing.assert_array_equal(payload['observation.images.'+name],images[name])
                assert payload['observation.images.'+name].dtype==np.uint8
        events=[json.loads(s) for s in (tmp_path/'dual.jsonl').read_text().splitlines()]
        mapping=next(e for e in events if e['event']=='gripper_binary_mapping')
        assert mapping['binary_labels']==[1]*10 and mapping['threshold']==.5
        assert 'raw_gripper_counts' not in mapping


def test_doctor_shared_reader_exposes_both_views_from_same_packet(tmp_path):
    with device(tmp_path) as (cfg,_,requests,images):
        arm,cameras=build_io(cfg)
        try:
            arm.connect();cameras.start();sample=observe(cfg,arm,cameras)
            assert set(sample.frames)=={'front','wrist'} and requests==['observe']
            assert sample.frames['front'].frame_number==sample.frames['wrist'].frame_number==1
            for name in images:np.testing.assert_array_equal(sample.frames[name].image,images[name])
            assert sample.state.tolist()==list(sample.raw_servo_counts)
        finally:arm.close()


@pytest.mark.parametrize('change',['missing','extra','old_single','duplicate','wrong_size','old_count_gripper'])
def test_model_contract_mismatches_are_detected_for_both_views_and_score_units(change):
    cfg=config();m=metadata()
    if change=='missing':m['image_keys']=['observation.images.front']
    elif change=='extra':m['image_keys'].append('observation.images.side')
    elif change=='old_single':m.pop('image_keys');m['image_key']='observation.images.front'
    elif change=='duplicate':m['image_keys']=['observation.images.front']*2
    elif change=='wrong_size':cfg['cameras'][1]['resize']=[224,224]
    else:
        m.pop('action_feature_units');m.pop('action_names')
        m['action_units']='absolute servo counts'
    with pytest.raises(ValueError):Contract(cfg).check_metadata(m,execute=True)


def test_old_count_threshold_is_rejected_for_new_score_model():
    cfg=load_config(ROOT/'configs/server.execute.json')
    # Test the action semantic independently of the two-camera requirement.
    m=metadata();m['image_keys']=['observation.images.front']
    with pytest.raises(ValueError,match='binary score'):
        Contract(cfg).check_metadata(m,execute=True)


def sparse_action_metadata():
    m=metadata()
    for key in ('action_names','action_feature_units','action_units'):
        m.pop(key)
    return m


def test_confirmed_score_mode_accepts_missing_server_action_metadata():
    cfg=config()
    assert cfg['control']['binary_gripper']['input_mode_confirmed'] is True
    Contract(cfg).check_metadata(sparse_action_metadata(),execute=True)


def test_unconfirmed_score_mode_still_requires_server_semantics():
    cfg=config();cfg['control']['binary_gripper'].pop('input_mode_confirmed')
    with pytest.raises(ValueError,match='does not advertise'):
        Contract(cfg).check_metadata(sparse_action_metadata(),execute=True)


@pytest.mark.parametrize('declaration',[
    {'action_feature_units':['raw_count']*6},
    {'action_names':[f'servo_{i}_count' for i in range(1,7)]},
    {'action_units':'absolute servo counts'},
])
def test_confirmed_score_mode_rejects_conflicting_server_declaration(declaration):
    with pytest.raises(ValueError,match='conflict'):
        Contract(config()).check_metadata(dict(sparse_action_metadata(),**declaration),execute=True)


def test_conflicting_units_are_rejected_even_when_name_says_gripper_closed():
    m=metadata();m['action_feature_units']=['raw_count']*6
    with pytest.raises(ValueError,match='conflict'):
        Contract(config()).check_metadata(m,execute=True)


@pytest.mark.parametrize('value',['true',1,None])
def test_score_mode_confirmation_requires_boolean(value):
    cfg=config();cfg['control']['binary_gripper']['input_mode_confirmed']=value
    with pytest.raises(ValueError,match='must be boolean'):validate(cfg)


def test_score_threshold_maps_unrounded_values_without_changing_first_five_axes():
    cfg=config();raw=np.tile([1688.2,2240.3,1906.4,2796.2,1985.1,0.],(10,1))
    raw[:,5]=[-.1,0,.499,.49999,.5,.50001,.6,.9,1,1.1]
    targets,wire=chunk_control.binary_gripper_targets(raw,cfg['control']['binary_gripper'])
    np.testing.assert_array_equal(wire[:,:5],np.rint(raw[:,:5]))
    assert wire[:,5].tolist()==[0]*4+[1]*6
    assert targets[:,5].tolist()==[1197]*4+[2717]*6


def test_execute_sends_all_ten_frames_with_score_labels_and_close_wait(tmp_path,monkeypatch):
    act_modules({})
    from nexarm_act import remote_wire
    cfg=config();state=np.array([1688,2240,1906,2796,1985,1197])
    actions=np.tile(state,(10,1)).astype(float)
    actions[:,5]=[.2,.3,.49,.49999,.5,.6,.8,.9,1,1.1]
    submitted=[]
    class Client:
        token='test-token'
        def connect(self):
            return {'service_epoch':'test-epoch','local_motion_enabled':True,'leader_off_declared':True,
                'commissioning_skipped':True,'safety':{'lower':[0]*6,'upper':[4096]*6},
                'pi_chunk':{'enabled':True,'max_step_counts':[512]*6,'max_observation_age_s':2,
                    'fps':5,'chunk_size':10,'binary_gripper_supported':True,
                    'binary_gripper':{'open_count':1197,'closed_count':2717},
                    'binary_gripper_close_wait':{'supported':True,'max_total_wait_s':24}}}
        def observe(self):
            return {'front':np.zeros((480,640,3),np.uint8),
                    'wrist':np.ones((480,640,3),np.uint8)},state,{'observation_token':'snapshot'},0
        def close(self):pass
    class Policy:
        metadata=metadata()
        def connect(self):pass
        def infer(self,payload):
            assert payload['observation.state'][5]==1197
            assert payload['observation.images.front'][0,0,0]==0
            assert payload['observation.images.wrist'][0,0,0]==1
            return {'actions':actions}
        def close(self):pass
    def request(url,token,path,**kwargs):
        assert path=='/v1/deploy/pi-chunk/start'
        b=kwargs['body'];submitted.append(b)
        assert b['binary_gripper'] and b['binary_gripper_close_wait']
        wire=np.array(b['actions'])
        np.testing.assert_array_equal(wire[:,:5],actions[:,:5])
        assert wire[:,5].tolist()==[0]*4+[1]*6
        return {'service_epoch':'test-epoch','operation_id':b['request_id'],'status':'succeeded',
            'actions_sent':10,'motion_batches_sent':12,'gripper_close_motion_batches_sent':2,
            'binary_gripper_close_wait':True,'gripper_close_confirmations':1,
            'gripper_completion':'closed_feedback_stable','state_counts':state.tolist(),'error_counts':[0]*6}
    monkeypatch.setattr(remote_wire,'request',request)
    r=chunk_control.run(cfg,'test',1,tmp_path/'execute.jsonl',execute=True,client=Client(),policy=Policy())
    assert r['completed_steps']==1 and len(submitted)==1 and r['confirmed_wire_batches']==12


@pytest.mark.parametrize('failure',['model_single_camera','model_count_gripper','camera_swapped'])
def test_dual_preflight_rejects_mismatches_before_reset(failure,monkeypatch,tmp_path):
    with device(tmp_path) as (cfg,source,_,_),websocket_server(lambda ws:ws.send(codec.pack(
            dict(metadata(),image_keys=['observation.images.front']) if failure=='model_single_camera' else
            dict(metadata(),action_names=[],action_feature_units=[],action_units='absolute servo counts')
            if failure=='model_count_gripper' else metadata()))) as port:
        cfg['model'].update(host='127.0.0.1',port=port)
        if failure=='camera_swapped':
            cfg['cameras'][0]['serial'],cfg['cameras'][1]['serial']=cfg['cameras'][1]['serial'],cfg['cameras'][0]['serial']
        path=tmp_path/'profile.json';path.write_text(json.dumps(cfg))
        # The profile file normally resolves this path relative to configs/.
        data=json.loads(path.read_text());data['initial_pose_file']=cfg['initial_pose_path']
        path.write_text(json.dumps(data))
        def forbidden(*a,**k):raise AssertionError('reset or execution before compatible cameras/model')
        monkeypatch.setattr(initialize,'main',forbidden)
        monkeypatch.setattr(chunk_control,'run',forbidden)
        assert chunk_control.main(['--config',str(path),'--execute','--steps','1'])==1


def test_sparse_server_preflight_reaches_reset_with_explicit_local_confirmation(monkeypatch,tmp_path):
    with device(tmp_path) as (cfg,_,_,_),websocket_server(
            lambda ws:ws.send(codec.pack(sparse_action_metadata()))) as port:
        cfg['model'].update(host='127.0.0.1',port=port)
        cfg['initial_pose_file']=cfg['initial_pose_path']
        profile=tmp_path/'profile.json';profile.write_text(json.dumps(cfg))
        calls=[]
        def reset(args):
            calls.append(args)
            return 130  # Stop here; no motion or policy execution in this test.
        monkeypatch.setattr(initialize,'main',reset)
        monkeypatch.setattr(chunk_control,'run',lambda *a,**k:pytest.fail('unexpected policy execution'))
        assert chunk_control.main(['--config',str(profile),'--execute','--steps','1'])==130
        assert len(calls)==1
        assert Path(calls[0][calls[0].index('--target')+1])==Path(cfg['initial_pose_path'])


def test_default_execution_passes_exact_act_dual_pose_to_reset_before_policy_run(monkeypatch,tmp_path):
    from nexarm_act import remote_wire,run_factory_act
    cfg=config();pose=initialize.load_target(cfg['initial_pose_path'])
    calls=[]
    health={'ok':True,'hardware_connected':True,'simulation_only':False,'fault':None,
        'safety':{'lower':[0]*6,'upper':[4096]*6},
        'pi_chunk':{'enabled':True,'fps':5,'chunk_size':10,'binary_gripper_supported':True,
            'binary_gripper':{'open_count':1197,'closed_count':2717},
            'binary_gripper_close_wait':{'supported':True,'max_total_wait_s':24}}}
    monkeypatch.setattr(remote_wire,'token_file',lambda _: 'test-token')
    monkeypatch.setattr(remote_wire,'request',lambda *a,**k:health)
    class Client:
        def __init__(self,given):
            assert given['cameras']==deploy_client_config(cfg)['cameras']
        def connect(self):calls.append('camera_identity_check')
        def close(self):pass
    class Policy:
        metadata=metadata()
        def __init__(self,_):pass
        def connect(self):calls.append('model_check')
        def close(self):pass
    monkeypatch.setattr(run_factory_act,'DeployClient',Client)
    monkeypatch.setattr(chunk_control,'WebsocketPolicy',Policy)
    def reset(args):
        target=Path(args[args.index('--target')+1])
        assert target==Path(cfg['initial_pose_path'])
        assert initialize.load_target(target)['target_counts']==pose['target_counts']
        calls.append('reset');return 0
    monkeypatch.setattr(initialize,'main',reset)
    def run(given,prompt,*a,**k):
        assert prompt==cfg['task_prompt']
        calls.append('policy_run');return {}
    monkeypatch.setattr(chunk_control,'run',run)
    assert chunk_control.main(['--execute','--steps','1','--log',str(tmp_path/'unused.jsonl')])==0
    assert calls==['camera_identity_check','model_check','reset','policy_run']


def test_initialize_uses_act_pose_file_itself_for_device_digest(monkeypatch,tmp_path):
    act_modules({})
    from nexarm_act import remote_wire,run_factory_act
    from nexarm_act.factory_reset import load_initial_pose
    cfg=config();pose,digest=load_initial_pose(cfg['initial_pose_path']);calls=[]
    identity=deploy_client_config(cfg)
    h={'ok':True,'hardware_connected':True,'simulation_only':False,'fault':None,
        'local_motion_enabled':True,'leader_off_declared':True,'commissioning_skipped':True,
        'safety':{'lower':[0]*6,'upper':[4096]*6},'fps':5,
        'camera':{'serial':identity['camera_serial'],'mount':identity['camera_mount']},
        'cameras':identity['cameras'],'initial_pose':{'target_counts':pose['target_counts']}}
    monkeypatch.setattr(remote_wire,'token_file',lambda _: 'test-token')
    monkeypatch.setattr(remote_wire,'request',lambda *a,**k:h)
    class Client:
        last_reset_result={'status':'succeeded'}
        def __init__(self,given):assert given['cameras']==identity['cameras']
        def connect(self):pass
        def close(self):pass
    monkeypatch.setattr(run_factory_act,'DeployClient',Client)
    def reset(client,given,sha,*args):
        assert given==pose and sha==digest;calls.append('reset');return True
    monkeypatch.setattr(run_factory_act,'return_to_initial_pose',reset)
    monkeypatch.chdir(tmp_path)
    assert initialize.main(['--execute'])==0 and calls==['reset']


def test_real_http_expiry_refreshes_complete_dual_observation_before_start(tmp_path):
    from nexarm_act.hardware import SafetyError
    attempts=[];policy_requests=[]
    def handler(ws):
        ws.send(codec.pack(sparse_action_metadata()))
        for i in range(2):
            payload=codec.unpack(ws.recv(timeout=5));policy_requests.append(payload)
            actions=np.tile(payload['observation.state'],(10,1)).astype(float)
            actions[:,:5]+=i+1
            actions[:,5]=0.1
            ws.send(codec.pack({'actions':actions}))
    with device(tmp_path) as (cfg,source,observations,images),websocket_server(handler,max_size=4*1024*1024) as port:
        cfg['model'].update(host='127.0.0.1',port=port)
        source.error=None;source.stop=threading.Event()
        class Worker:
            def start(self,body):
                attempts.append(body)
                if len(attempts)==1:
                    raise SafetyError('action chunk inference observation expired')
                return {'service_epoch':'dual-test-epoch','operation_id':body['request_id'],
                    'status':'succeeded','motion_batches_sent':10,'actions_sent':10,
                    'binary_gripper_close_wait':True,'gripper_close_confirmations':0,
                    'state_counts':source.health()['initial_pose']['target_counts'],'error_counts':[0]*6}
            def heartbeat(self,*a,**k):pytest.fail('unexpected heartbeat')
            def cancel(self,*a,**k):pytest.fail('rejected start must not cancel an operation')
        source.policy_chunker=Worker()
        result=chunk_control.run(cfg,cfg['task_prompt'],1,tmp_path/'http-refresh.jsonl',execute=True)
    assert result['completed_steps']==1 and result['observation_refreshes']==1
    assert observations==['observe','observe'] and len(policy_requests)==2
    assert len(attempts)==2 and attempts[0]['request_id']!=attempts[1]['request_id']
    assert attempts[0]['actions']!=attempts[1]['actions']
    for payload in policy_requests:
        for name in images:
            np.testing.assert_array_equal(payload['observation.images.'+name],images[name])
