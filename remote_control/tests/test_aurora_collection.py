"""Aurora/D455 receive-time pairing and new shoe-rack dataset invariants."""
import json
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import Future
import numpy as np
import pytest
from nexarm_act.aurora_camera import decode_nv12
from nexarm_act.hardware import CameraFrame, HardwareError
from nexarm_act.remote_capture import AuroraDualCamera
from nexarm_act.remote_factory import validate_remote
from nexarm_act.resume_collection import preflight, DEFAULT_ROOT

ROOT=Path(__file__).resolve().parents[2]/"local_control/tests/fixtures"


def test_aurora_nv12_letterbox_preserves_full_view_and_rgb():
    pytest.importorskip('cv2')
    # NV12 red image: Y=82,U=90,V=240. Verify RGB, not BGR.
    raw=np.empty((600,640),np.uint8);raw[:400]=82
    raw[400:,0::2]=90;raw[400:,1::2]=240
    image=decode_nv12(raw.tobytes())
    assert image.shape==(480,640,3)
    assert not image[:40].any() and not image[440:].any()
    assert image[40,0,0]>240 and image[439,-1,1]<10
    with pytest.raises(HardwareError):decode_nv12(b'wrong')


def test_cross_sdk_pair_uses_monotonic_not_unrelated_device_clocks():
    cameras={n:SimpleNamespace(serial=n,fps=fps,width=640,height=480,close=lambda:None)
        for n,fps in [('front',30),('wrist',10)]}
    dual=AuroraDualCamera(cameras)
    rgb=np.zeros((64,64,3),np.uint8)
    wrist=CameraFrame(rgb,10.,400.,'aurora_device_clock',100)
    early=CameraFrame(rgb,9.981,1794826800000.,'timestamp_domain.global_time',200)
    later=CameraFrame(rgb,10.007,1794826800033.,'timestamp_domain.global_time',201)
    dual.frames.extend([early,later])
    future=Future();future.set_result((10.003,10.015,{}))
    try:
        frames=dual._pair(wrist,future)
        assert frames['front'] is later and frames['wrist'] is wrist
        assert dual.last_front==201
    finally:dual.close()


def test_config_new_scene_new_root_episode_zero_and_explicit_task(monkeypatch,tmp_path):
    from nexarm_act import passive,resume_collection
    c=json.loads((ROOT/'configs/factory.server.json').read_text())
    validate_remote(c)
    assert c['sampling_master']=='wrist' and c['fps']==5
    assert c['cameras']['wrist']['serial']=='HY400516001016A12G00403'
    assert c['cameras']['front']['serial']=='245022302383'
    assert 'rack-aurora' in str(DEFAULT_ROOT)
    assert preflight(tmp_path/'fresh',c,'local/new')['next_episode_index']==0
    seen=[];monkeypatch.setattr(passive,'main',lambda args:seen.extend(args) or 0)
    resume_collection.main(['--root',str(tmp_path/'fresh')])
    assert seen[seen.index('--scene-id')+1]=='shoe_rack01'
    assert seen[seen.index('--task')+1]=='pick up the shoe and place it on the shoe rack'
    assert '--resume' not in seen


def test_aurora_observer_checks_wrist_master_frame_step(monkeypatch,tmp_path):
    # Exercise real HTTP serialization and observer timing validation, with
    # different device clock domains and changing independent frame counters.
    import importlib.util
    legacy_path=Path(__file__).resolve().parent/'test_dual_camera_collection.py'
    spec=importlib.util.spec_from_file_location('dual_fixture',legacy_path)
    legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
    from nexarm_act import remote_capture
    from nexarm_act.remote_factory import RemoteFactoryObserver
    with legacy.link(monkeypatch,tmp_path) as (config,source,camera,paths):
        original=source._observe
        camera.pairing_clock='laptop_monotonic_receive';camera.sampling_master='wrist'
        camera.cameras['wrist'].serial='HY400516001016A12G00403'
        camera.cameras['wrist'].fps=10
        config['cameras']['wrist'].update(serial=camera.cameras['wrist'].serial,model='Aurora930',native_fps=10)
        config.update(sampling_master='wrist',camera_pairing_clock=camera.pairing_clock)
        def changed(frame):
            images,meta=original(frame)
            wrist=meta['cameras']['wrist']
            wrist.update(frame_number=camera.index*2,device_timestamp_ms=camera.index*200.,timestamp_domain='aurora_device_clock')
            meta.update(camera_frame_number=wrist['frame_number'],camera_device_timestamp_ms=wrist['device_timestamp_ms'],camera_timestamp_domain='aurora_device_clock')
            return images,meta
        source._observe=changed
        observer=RemoteFactoryObserver(config).connect()
        try:
            observer.begin_episode()
            samples=[observer.read_sample(config) for _ in range(3)]
            assert all(s.timing['camera_device_pair_skew_s'] is None for s in samples)
            assert samples[-1].timing['cameras']['wrist']['frame_number']-samples[0].timing['cameras']['wrist']['frame_number']==4
            assert set(paths)=={'/v1/feedback'}
        finally:observer.close()


def test_auxiliary_d455_variable_frame_steps_do_not_fail_aurora_sampling(monkeypatch,tmp_path):
    import importlib.util
    legacy_path=Path(__file__).resolve().parent/'test_dual_camera_collection.py'
    spec=importlib.util.spec_from_file_location('dual_fixture_aux',legacy_path)
    legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
    from nexarm_act.remote_factory import RemoteFactoryObserver
    with legacy.link(monkeypatch,tmp_path) as (config,source,camera,paths):
        config.pop('sampling_master',None);config.pop('camera_pairing_clock',None)
        camera.pairing_clock='laptop_monotonic_receive';camera.sampling_master='wrist'
        camera.cameras['wrist'].serial='HY400516001016A12G00403'
        camera.cameras['wrist'].fps=10
        config['cameras']['wrist'].update(
            serial=camera.cameras['wrist'].serial,model='Aurora930',native_fps=10)
        config.update(sampling_master='wrist',camera_pairing_clock='laptop_monotonic_receive')
        original=source._observe
        front_times={}
        def changed(frame):
            images,meta=original(frame)
            idx=camera.index
            # A 30FPS auxiliary stream selected near the 10FPS Aurora ticks
            # naturally alternates 5/7 frame steps and 166/233ms intervals.
            front_times[idx]=front_times.get(idx-1,0.)+(233.333 if idx%2 else 166.667)
            d=meta['cameras']['front']
            d.update(frame_number=idx*6+(idx%2),device_timestamp_ms=front_times[idx])
            wrist=meta['cameras']['wrist']
            wrist.update(frame_number=idx*2,device_timestamp_ms=idx*200.,timestamp_domain='aurora_device_clock')
            meta.update(camera_frame_number=wrist['frame_number'],
                camera_device_timestamp_ms=wrist['device_timestamp_ms'],
                camera_timestamp_domain='aurora_device_clock')
            return images,meta
        source._observe=changed
        observer=RemoteFactoryObserver(config).connect()
        try:
            observer.begin_episode()
            samples=[observer.read_sample(config) for _ in range(8)]
            front_steps=[samples[i].timing['cameras']['front']['frame_number']
                -samples[i-1].timing['cameras']['front']['frame_number'] for i in range(1,len(samples))]
            assert set(front_steps)=={5,7}
            assert all(s.timing['camera_device_pair_skew_s'] is None for s in samples)
        finally:observer.close()


def test_sdk_startup_measures_native_rate_instead_of_assuming_it():
    from nexarm_act.aurora_camera import AuroraCamera
    camera=AuroraCamera({'serial':'test'})
    rgb=np.zeros((1,1,3),np.uint8)
    frames=iter(CameraFrame(rgb,i*.1,i*100.,'aurora_device_clock',i) for i in range(12))
    camera.read_next=lambda:next(frames)
    camera._validate_cadence()
    assert camera.measured_native_fps==10
    frames=iter(CameraFrame(rgb,i*.2,i*200.,'aurora_device_clock',i) for i in range(12))
    camera.read_next=lambda:next(frames)
    with pytest.raises(HardwareError,match='cadence'):camera._validate_cadence()


def test_camera_start_can_recover_from_one_failed_startup():
    from nexarm_act.remote_capture import DualCamera
    calls=[]
    class Camera:
        serial='test';fps=30;width=640;height=480
        def __init__(self,fail=False):self.fail=fail
        def start(self):
            if self.fail:self.fail=False;raise HardwareError('temporary camera warmup failure')
        def close(self):pass
    camera=DualCamera({'front':Camera(),'wrist':Camera(True)})
    with pytest.raises(HardwareError):camera.start()
    camera._wrist=lambda:None
    try:
        camera.start()
        assert camera.feedback_pool.submit(lambda:123).result(timeout=1)==123
    finally:camera.close()
