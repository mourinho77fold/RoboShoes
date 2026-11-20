import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from nexarm_act.execution_video import ExecutionVideo, PairedVideoWriter
from nexarm_act.factory_control import PROTOCOL, encode_observation, decode_observation
from nexarm_act.video_wire import encode_video_frame, decode_video_frame
from nexarm_act.hardware import CameraFrame
from nexarm_act.local_deploy import DeploySource, make_server
from nexarm_act.remote_wire import request


@pytest.mark.parametrize('execution_status', ['completed', 'failed', 'interrupted'])
def test_videos_decode_with_matching_pts_and_keep_real_time_gap(tmp_path, execution_status):
    av = pytest.importorskip('av')
    folder = tmp_path / 'video'
    writer = PairedVideoWriter(folder, ['front', 'wrist'], 5)
    stamps = [100., 100.2, 100.8]
    for index, stamp in enumerate(stamps):
        writer.write({'front': np.full((480, 640, 3), 40 + index * 20, np.uint8),
                      'wrist': np.full((480, 640, 3), 160 + index * 20, np.uint8)},
                     {'capture_monotonic_s': stamp})
    summary = writer.close(status=execution_status)
    assert writer.close() == summary
    assert summary['frames_per_view'] == 3 and summary['status'] == 'completed'
    assert summary['execution_status'] == execution_status
    timestamps = []
    for name in ['front', 'wrist']:
        with av.open(str(folder / f'{name}.mp4')) as video:
            frames = list(video.decode(video=0))
            assert len(frames) == 3
            timestamps.append([float(frame.pts * frame.time_base) for frame in frames])
            assert frames[0].to_ndarray(format='rgb24').mean() == pytest.approx(40 if name == 'front' else 160, abs=3)
    assert timestamps[0] == timestamps[1] == pytest.approx([0, .2, .8], abs=.001)
    rows = [json.loads(line) for line in (folder / 'frames.jsonl').read_text().splitlines()]
    assert rows[-1]['gap_exceeds_period']
    assert json.loads((folder / 'recording.json').read_text()) == summary
    with pytest.raises(FileExistsError):
        PairedVideoWriter(folder, ['front', 'wrist'], 5)


def test_video_compression_reduces_transport_while_policy_rgb_stays_lossless():
    rng = np.random.default_rng(12)
    images = {name: rng.integers(0, 256, (480, 640, 3), dtype=np.uint8) for name in ['front', 'wrist']}
    raw = encode_observation(images, {'kind': 'policy'})
    compressed = encode_video_frame(images, {'kind': 'video'})
    assert len(compressed) < len(raw) / 3
    decoded, meta = decode_video_frame(compressed, ['front', 'wrist'])
    assert meta['video_transport'] == 'jpeg-q85'
    assert set(decoded) == set(images)
    policy_images, _ = decode_observation(raw, ['observation.images.front', 'observation.images.wrist'])
    for name in images:
        assert decoded[name].shape == images[name].shape
        np.testing.assert_array_equal(policy_images[name], images[name])


def video_source():
    def forbidden(*args, **kwargs):
        raise AssertionError('video must not touch serial, control tokens or motion')
    controller = SimpleNamespace(epoch='video-test', config={'camera': {'serial': 'front-serial'}},
                                 read=forbidden, remember=forbidden, disarm=forbidden, log=lambda *a, **kw: None)
    cameras = {name: SimpleNamespace(serial=name + '-serial') for name in ['front', 'wrist']}
    source = DeploySource(controller, SimpleNamespace(cameras=cameras))
    now = time.monotonic()
    source.frame = {name: CameraFrame(np.full((480, 640, 3), 30, np.uint8), now,
                                      1000., 'timestamp_domain.global_time', 7)
                    for name in cameras}
    return source


def test_video_endpoint_only_taps_camera_frames_and_checks_auth():
    source = video_source()
    server = make_server(source, 'test-token', port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{server.server_port}'
    try:
        payload = request(url, 'test-token', '/v1/deploy/video-frame', binary=True,
                          body={'request_id': 'a' * 32, 'after_frame': -1})
        images, meta = decode_video_frame(payload, ['front', 'wrist'])
        assert set(images) == {'front', 'wrist'}
        assert meta['camera_frame_number'] == 7 and meta['service_epoch'] == 'video-test'
        assert 'observation_token' not in meta and 'state_counts' not in meta
        with pytest.raises(Exception, match='HTTP 401'):
            request(url, 'wrong', '/v1/deploy/video-frame', binary=True,
                    body={'request_id': 'b' * 32, 'after_frame': -1})
        with pytest.raises(Exception, match='HTTP 400'):
            request(url, 'test-token', '/v1/deploy/video-frame', binary=True,
                    body={'request_id': 'b' * 32, 'after_frame': 'bad'})
        source.error = RuntimeError('camera fault')
        with pytest.raises(Exception, match='HTTP 409'):
            request(url, 'test-token', '/v1/deploy/video-frame', binary=True,
                    body={'request_id': 'c' * 32, 'after_frame': 7})
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_video_frame_waits_for_new_pair_and_stops_on_camera_fault(monkeypatch):
    source = video_source()
    def advance(_):
        source.frame = {name: CameraFrame(f.image, time.monotonic(), 1200., f.device_timestamp_domain, 13)
                        for name, f in source.frame.items()}
    monkeypatch.setattr(source.condition, 'wait', advance)
    _, meta = decode_video_frame(source.video_frame('a' * 32, 7), ['front', 'wrist'])
    assert meta['camera_frame_number'] == 13
    source.error = RuntimeError('camera failure')
    with pytest.raises(Exception, match='camera worker unavailable'):
        source.video_frame('b' * 32, 13)


def test_background_recording_failure_keeps_readable_partial_videos(tmp_path, monkeypatch):
    av = pytest.importorskip('av')
    from nexarm_act import execution_video as recording
    config = {'fps': 5, 'cameras': {name: {'serial': name + '-serial'} for name in ['front', 'wrist']}}
    health = {'service_epoch': 'test', 'execution_video': {'supported': True, 'transport': 'jpeg-q85'}}
    calls = []
    allow_failure = threading.Event()
    def video_request(url, token, path, **kwargs):
        calls.append(path)
        body = kwargs['body']
        if len(calls) > 1:
            allow_failure.wait(2)
            raise RuntimeError('video connection lost')
        meta = {'protocol': PROTOCOL, 'service_epoch': 'test', 'request_id': body['request_id'],
                'clock_domain': 'laptop_monotonic', 'capture_monotonic_s': 100.,
                'cameras': {name: {'serial': name + '-serial', 'frame_number': 1} for name in config['cameras']}}
        return encode_video_frame({name: np.zeros((480, 640, 3), np.uint8) for name in config['cameras']}, meta)
    monkeypatch.setattr(recording, 'request', video_request)
    recorder = ExecutionVideo(config, health, tmp_path / 'video')
    recorder.start('http://127.0.0.1:1', 'test')
    allow_failure.set()
    recorder.thread.join(3)
    summary = recorder.close(status='interrupted')
    assert summary['status'] == 'failed' and 'video connection lost' in summary['error']
    assert summary['frames_per_view'] == 1
    assert set(calls) == {'/v1/deploy/video-frame'}
    for name in config['cameras']:
        with av.open(str(tmp_path / 'video' / f'{name}.mp4')) as video:
            assert len(list(video.decode(video=0))) == 1


def test_unsupported_service_fails_before_creating_recording(tmp_path):
    with pytest.raises(RuntimeError, match='v8'):
        ExecutionVideo({'fps': 5}, {}, tmp_path / 'video')
    assert not (tmp_path / 'video').exists()
