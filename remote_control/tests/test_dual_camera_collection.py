"""Dual-view packet, timing and official writer regressions; no USB access."""
import copy
import json
import os
import struct
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from nexarm_act import remote_capture as capture
from nexarm_act.dataset import V21Recorder, validate_dataset
from nexarm_act.hardware import CameraFrame, HardwareError
from nexarm_act.passive import PassiveEpisode, Sample, action_label
from nexarm_act.remote_factory import RemoteFactoryObserver
from nexarm_act.remote_wire import encode_packet, decode_packet, encode_batch, decode_batch

ROOT=Path(__file__).resolve().parents[2]/"local_control/tests/fixtures"
KEYS=('observation.images.front','observation.images.wrist')


def test_serial_query_runs_while_waiting_for_wrist():
    from types import SimpleNamespace
    cameras={name:SimpleNamespace(serial=name,fps=30,height=64,width=64,close=lambda:None)
             for name in ('front','wrist')}
    dual=capture.DualCamera(cameras)
    started=threading.Event()
    dual._primary=lambda first:'front'
    def pair(frame,feedback_future=None):
        assert started.wait(1), 'serial query was delayed until after wrist pairing'
        assert feedback_future is not None
        return {'front':frame,'wrist':'wrist'}
    dual._pair=pair
    def query():
        started.set()
        return (10.,10.004,{'read_only':True})
    try:
        frames,result=dual.read_with_feedback(query)
        assert frames=={'front':'front','wrist':'wrist'} and result[1]==10.004
    finally:dual.close()


def test_pair_avoids_early_wrist_when_feedback_reply_is_late():
    from concurrent.futures import Future
    from types import SimpleNamespace
    cameras={n:SimpleNamespace(serial=n,fps=30,height=64,width=64,close=lambda:None)
             for n in ('front','wrist')}
    dual=capture.DualCamera(cameras)
    rgb=np.zeros((64,64,3),np.uint8);domain='timestamp_domain.global_time'
    front=CameraFrame(rgb,10.,10000.,domain,60)
    early=CameraFrame(rgb,9.988,9988.,domain,59)
    later=CameraFrame(rgb,10.021,10021.,domain,60)
    future=Future();future.set_result((10.,10.022,{}))
    dual.frames.extend([early,later])
    try:
        assert dual._pair(front,feedback_future=future)['wrist'] is later
        assert dual.last_wrist==60
    finally:dual.close()


def test_parallel_pairing_accepts_wrist_after_feedback_but_within_span(monkeypatch,tmp_path):
    with link(monkeypatch,tmp_path) as (config,source,camera,paths):
        observer=RemoteFactoryObserver(config).connect()
        original=source._observe
        def changed(frame):
            images,meta=original(frame)
            meta['cameras']['wrist']['receive_monotonic_s']=meta['state_receive_monotonic_s']+.010
            return images,meta
        source._observe=changed
        try:
            sample=observer.read_sample(config)
            assert sample.timing['cameras']['wrist']['receive_monotonic_s']>sample.timing['state_receive_monotonic_s']
            def out_of_span(frame):
                images,meta=changed(frame)
                meta['cameras']['wrist']['receive_monotonic_s']=meta['state_receive_monotonic_s']+.031
                return images,meta
            source._observe=out_of_span
            with pytest.raises(HardwareError,match='配对时间差'):observer.read_sample(config)
        finally:observer.close()


def test_two_views_round_trip_without_swapping_or_silent_view_loss():
    images={'front':np.full((64,64,3),20,np.uint8),'wrist':np.full((64,64,3),180,np.uint8)}
    shape={name:rgb.shape for name,rgb in images.items()}
    packet=encode_packet(images,{'sequence':1})
    decoded,meta=decode_packet(packet,shape)
    for key in images:np.testing.assert_array_equal(decoded[key],images[key])
    assert meta['sequence']==1
    with pytest.raises(HardwareError):decode_packet(packet,(64,64,3))
    for decoded,_ in decode_batch(encode_batch([(images,{}),(images,{})],'request'),shape):
        assert decoded['wrist'][0,0,0]==180 and decoded['front'][0,0,0]==20


@contextmanager
def link(monkeypatch,tmp_path):
    class Camera:
        serial='245022302383';height=64;width=64;fps=5;max_skew_s=.03
        cameras={}
        def __init__(self):self.index=0
        def start(self):return self
        def close(self):pass
        def read(self):
            self.index+=1;now=time.monotonic()
            return {name:CameraFrame(np.full((64,64,3),value,np.uint8),
                now-(.001 if name=='wrist' else 0),self.index*200.,'timestamp_domain.global_time',
                self.index*6)
                for name,value in [('front',20),('wrist',180)]}
        def read_next(self):time.sleep(.2);return self.read()
    from types import SimpleNamespace
    camera=Camera()
    camera.cameras={name:SimpleNamespace(serial=serial,height=64,width=64,fps=fps)
        for name,serial,fps in [('front','245022302383',30),('wrist','327122074868',30)]}
    paths=[]
    def feedback(_url,_token,path,**kw):
        paths.append(path);assert path=='/v1/feedback' and 'body' not in kw
        counts=[2000+camera.index]*6
        return {'ok':True,'feedback':{'command':11,'servo_units':'raw_counts',
            'servo_positions':counts,'raw_args_hex':struct.pack('<12h',*([0]*6+counts)).hex()}}
    monkeypatch.setattr(capture,'request',feedback)
    source=capture.CaptureSource(camera,'http://127.0.0.1:1','arm-test',
        inventory=lambda:{'devices':[{'serial_number':c.serial} for c in camera.cameras.values()]})
    source.simulation_only=True
    server=capture.make_server(source,'camera-test',port=0)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    token=tmp_path/'camera.token';token.write_text('camera-test');token.chmod(0o600)
    config=json.loads((ROOT/'configs/factory.server.json').read_text())
    # This fixture intentionally tests the legacy RealSense dual path.
    config.pop('sampling_master',None);config.pop('camera_pairing_clock',None)
    config['max_period_error_s']=.015
    config['cameras']['wrist'].update(serial='327122074868',model='D435IF',native_fps=30)
    config['robot'].update(base_url=f'http://127.0.0.1:{server.server_port}',token_file=str(token))
    for c in [config['camera'],*config['cameras'].values()]:c.update(width=64,height=64)
    try:yield config,source,camera,paths
    finally:server.shutdown();server.server_close();thread.join(timeout=3);source.close()


def test_dual_continuous_http_has_one_feedback_and_two_views_per_row(monkeypatch,tmp_path):
    with link(monkeypatch,tmp_path) as (config,source,camera,paths):
        observer=RemoteFactoryObserver(config).connect()
        try:
            observer.read_sample(config)
            observer.begin_episode()
            rows=[observer.read_sample(config) for _ in range(5)]
            assert all(set(s.image)==set(KEYS) for s in rows)
            assert all(s.image[KEYS[0]][0,0,0]==20 and s.image[KEYS[1]][0,0,0]==180 for s in rows)
            assert all(s.timing['camera_pair_skew_s']<=.03 for s in rows)
            assert all(s.timing['cameras']['wrist']['frame_number']%6==0 for s in rows)
            assert len(paths)>=6 and set(paths)=={'/v1/feedback'}
            assert [s.timing['observation_sequence'] for s in rows]==list(range(2,7))
        finally:observer.close()


def test_reply_latency_does_not_change_dual_sampling_cadence(monkeypatch,tmp_path):
    with link(monkeypatch,tmp_path) as (config,source,camera,paths):
        original=source._observe
        def changed(frame):
            images,meta=original(frame)
            if meta['sequence']==2:meta['state_receive_monotonic_s']+=.022
            return images,meta
        source._observe=changed
        observer=RemoteFactoryObserver(config).connect()
        try:
            observer.begin_episode()
            rows=[observer.read_sample(config) for _ in range(3)]
            assert rows[1].timing['image_feedback_span_s']>.022
            assert rows[1].timing['image_feedback_span_s']<.03
        finally:observer.close()


def test_dual_request_cadence_still_rejects_real_query_jitter(monkeypatch,tmp_path):
    with link(monkeypatch,tmp_path) as (config,source,camera,paths):
        original=source._observe
        def changed(frame):
            images,meta=original(frame)
            if meta['sequence']==2:
                meta['state_request_monotonic_s']+=.020
                meta['state_receive_monotonic_s']+=.021
            return images,meta
        source._observe=changed
        observer=RemoteFactoryObserver(config).connect()
        try:
            observer.begin_episode();observer.read_sample(config)
            with pytest.raises(HardwareError,match='本地反馈请求间隔超限'):observer.read_sample(config)
        finally:observer.close()


@pytest.mark.parametrize('defect',['missing','serial','repeat','old','future','nan','domain'])
def test_dual_metadata_defects_stop_before_a_row_is_returned(monkeypatch,tmp_path,defect):
    with link(monkeypatch,tmp_path) as (config,source,camera,paths):
        observer=RemoteFactoryObserver(config).connect()
        try:
            first=observer.read_sample(config)
            original=source._observe
            def changed(frame):
                image,meta=original(frame);d=meta['cameras']['wrist']
                if defect=='missing':meta['cameras'].pop('wrist')
                if defect=='serial':d['serial']='wrong'
                if defect=='repeat':d['frame_number']=first.timing['cameras']['wrist']['frame_number']
                if defect=='old':d['receive_monotonic_s']-=.5
                if defect=='future':d['receive_monotonic_s']+=.5
                if defect=='nan':d['device_timestamp_ms']=None
                if defect=='domain':d['timestamp_domain']='changed'
                return image,meta
            source._observe=changed
            with pytest.raises(HardwareError):observer.read_sample(config)
        finally:observer.close()


@pytest.mark.skipif(os.environ.get('RUN_LEROBOT_INTEGRATION')!='1',reason='official writer integration opt-in')
def test_official_dual_writer_saves_two_equal_length_videos_and_resumes(tmp_path):
    provenance={'action_label':action_label(1),'simulation_only':True,
                'cameras':{'front':{'serial':'TEST-FRONT'},'wrist':{'serial':'TEST-WRIST'}}}
    root=tmp_path/'dual-data'
    def open_recorder(resume=False):
        return V21Recorder('local/dual-test',root,5,image_shape=(64,64,3),camera_keys=KEYS,
            control_mode='servo_counts_binary_gripper',provenance=provenance,resume=resume)
    # A discarded first attempt leaves a metadata-only root. Resume that same
    # root without deleting metadata, contacting the Hub, or changing indices.
    empty=open_recorder();empty.finalize()
    session_bytes=(root/'meta/nexarm/session.json').read_bytes()
    for index in range(2):
        recorder=open_recorder(True);episode=PassiveEpisode(recorder,1)
        for i in range(11):
            state=np.full(6,1900+i*20,dtype=np.float32)
            images={key:np.full((64,64,3),(30 if key==KEYS[0] else 180)+i,np.uint8) for key in KEYS}
            episode.append(Sample(state,images,{'state_request_monotonic_s':i*.2,
                'state_receive_monotonic_s':i*.2+.001,'capture_monotonic_ns':int(i*.2*1e9)}))
        assert episode.finish(success=True)==index
        recorder.finalize()
    report=validate_dataset(root,deep=True)
    assert report['valid'],report
    assert report['total_episodes']==2 and report['total_frames']==20
    assert (root/'meta/nexarm/session.json').read_bytes()==session_bytes
    import pyarrow.parquet as pq
    table=pq.read_table(root/'data/chunk-000/episode_000000.parquet')
    assert table['action'][0].as_py()[:5]==[1920.]*5
    assert set(a[5] for a in table['action'].to_pylist())=={0.,1.}
    from nexarm_act.train import TrainConfig,train
    from nexarm_act.policy import ACTInference
    run=root.parent/'dual-model'
    result=train(TrainConfig(str(root),'local/dual-test',str(run),steps=1,batch_size=1,
        chunk_size=3,image_size=(32,32),overfit=True,cache_frames=True,cpu_threads=1,
        eval_every=1,save_every=1,log_every=1,architecture={'dim_model':32,'n_heads':4,
        'dim_feedforward':64,'n_encoder_layers':1,'n_decoder_layers':1,'latent_dim':4,
        'n_vae_encoder_layers':1,'dropout':0.0}))
    assert result['steps']==1
    policy=ACTInference(run,expected_control_mode='servo_counts_binary_gripper',cpu_threads=1)
    observation={'observation.state':np.full(6,2000,dtype=np.float32),
        'observation.images.front':np.zeros((64,64,3),np.uint8),
        'observation.images.wrist':np.full((64,64,3),255,np.uint8)}
    assert policy.propose(observation).shape==(3,6)
    # Both views are mandatory on resume and during each add_frame.
    with pytest.raises(Exception,match='camera feature set'):
        V21Recorder('local/dual-test',root,5,image_shape=(64,64,3),resume=True,
            control_mode='servo_counts_binary_gripper',provenance=provenance)
    wrist=root/'videos/chunk-000/observation.images.wrist/episode_000001.mp4'
    wrist.unlink()
    assert not validate_dataset(root)['valid']
