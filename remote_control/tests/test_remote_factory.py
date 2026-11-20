"""Real loopback HTTP with simulated hardware; no USB or SSH is opened."""
from contextlib import contextmanager
import importlib.util
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tarfile
import threading
import time
import zipfile

import numpy as np
import pytest

from nexarm_act import remote_capture as capture
from nexarm_act.hardware import CameraFrame, HardwareError
from nexarm_act.passive import PassiveEpisode, read_sample, validate_config
from nexarm_act.remote_factory import RemoteFactoryObserver
from nexarm_act.remote_wire import base_url, decode_packet, encode_packet, feedback_counts, request


class FakeCamera:
    serial, height, width, fps = "TEST-CAMERA", 24, 32, 15
    def __init__(self):
        self.index, self.starts, self.closed = 0, 0, False
        self.started = False
        self.freeze = False
    def start(self):
        if not self.started:
            self.starts += 1
            self.started = True
    def read(self):
        if not self.freeze: self.index += 1
        return CameraFrame(np.full((24, 32, 3), self.index % 256, dtype=np.uint8),
                           time.monotonic(), self.index * 100., "simulation_only", self.index)
    def close(self):
        self.closed = True


@contextmanager
def simulated_link(monkeypatch, tmp_path):
    camera = FakeCamera()
    paths = []
    def feedback(_url, _token, path, **kwargs):
        paths.append(path)
        assert path == "/v1/feedback" and "body" not in kwargs
        counts = [2000 + camera.index] * 6
        return {"ok": True, "feedback": {"command": 11, "servo_units": "raw_counts", "servo_positions": counts,
                 "raw_args_hex": struct.pack("<12h", *([0] * 6 + counts)).hex(), "response_id": 1}}
    monkeypatch.setattr(capture, "request", feedback)
    source = capture.CaptureSource(camera, "http://127.0.0.1:1", "arm-test-token",
                                  inventory=lambda: {"devices": [{"serial_number": camera.serial}]})
    source.simulation_only = True
    server = capture.make_server(source, "camera-test-token", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    token = tmp_path / "camera.token"
    token.write_text("camera-test-token")
    token.chmod(0o600)
    config = {"recording_mode": "factory_passive", "control_mode": "servo_counts", "fps": 5,
              "action_offset_frames": 1, "max_pair_skew_s": .25, "max_period_error_s": .15,
              "robot": {"backend": "factory_remote", "base_url": f"http://127.0.0.1:{server.server_port}",
                        "token_file": str(token), "timeout_s": 2, "max_round_trip_s": .5},
              "camera": {"backend": "paired_remote", "serial": camera.serial, "height": 24, "width": 32, "fps": 15}}
    try:
        yield config, source, camera, paths
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        source.close()


def test_persistent_camera_and_paired_counts_cross_clock_domains(monkeypatch, tmp_path):
    with simulated_link(monkeypatch, tmp_path) as (config, source, camera, paths):
        validate_config(config)
        original = source.capture
        def shifted(rid):
            image, meta = decode_packet(original(rid), (24, 32, 3))
            for name in ("camera_receive_monotonic_s", "state_request_monotonic_s", "state_receive_monotonic_s"):
                meta[name] += 1_000_000  # Must never be subtracted from server time.
            return encode_packet(image, meta)
        source.capture = shifted
        observer = RemoteFactoryObserver(config).connect()
        try:
            assert camera.starts == 0 and paths == []  # Health never opens hardware streams.
            samples = [read_sample(observer, observer, config) for _ in range(3)]
            assert camera.starts == 1 and len(paths) == 3
            for i, sample in enumerate(samples, 1):
                assert (sample.state == 2000 + i).all()
                assert (sample.image == i).all()
                assert sample.timing["observation_clock_domain"] == "laptop_monotonic"
                assert sample.timing["state_receive_monotonic_s"] > sample.timing["server_receive_monotonic_s"] + 999_999
            assert observer.simulation_only is True
        finally:
            observer.close()
        assert len(paths) == 3  # Closing the server client sends no robot command.


@pytest.mark.parametrize("failure", ["frame", "epoch", "request_id", "skew", "count", "round_trip", "nan"])
def test_bad_or_stale_packets_stop_collection(monkeypatch, tmp_path, failure):
    with simulated_link(monkeypatch, tmp_path) as (config, source, camera, _):
        observer = RemoteFactoryObserver(config).connect()
        try:
            observer.read()
            original = source.capture
            if failure == "frame": camera.freeze = True
            elif failure == "epoch": source.epoch = "different-boot"
            elif failure == "round_trip": config["robot"]["max_round_trip_s"] = 1e-9
            else:
                def invalid(rid):
                    image, meta = decode_packet(original(rid), (24, 32, 3))
                    if failure == "request_id": meta["request_id"] = "old-request"
                    if failure == "skew": meta["camera_receive_monotonic_s"] -= 1
                    if failure == "count": meta["state_counts"][0] += 1
                    if failure == "nan": meta["state_request_monotonic_s"] = "NaN"
                    return encode_packet(image, meta)
                source.capture = invalid
            with pytest.raises(HardwareError):
                observer.read_sample(config)
        finally:
            observer.close()


def test_auth_unknown_routes_and_no_motion_endpoint(monkeypatch, tmp_path):
    with simulated_link(monkeypatch, tmp_path) as (config, source, camera, paths):
        url = config["robot"]["base_url"]
        for path, token, body in [("/v1/act/health", "wrong", None), ("/v1/move", "camera-test-token", {}),
                                   ("/v1/act/observation", "camera-test-token", {})]:
            with pytest.raises(HardwareError):
                request(url, token, path, body=body)
        assert paths == [] and camera.starts == 0


def test_server_doctor_cli_saves_remote_preview_and_clock_evidence(monkeypatch, tmp_path, capsys):
    from nexarm_act.passive import main
    with simulated_link(monkeypatch, tmp_path) as (config, source, camera, paths):
        path = tmp_path / "server.json"
        path.write_text(json.dumps(config))
        trace, preview = tmp_path / "trace.jsonl", tmp_path / "preview.png"
        assert main(["doctor", "--config", str(path), "--camera", "--samples", "2",
                     "--trace-file", str(trace), "--preview-file", str(preview)]) == 0
        rows = [json.loads(row) for row in trace.read_text().splitlines()]
        assert len(rows) == 2 and preview.is_file()
        assert all(r["observation_clock_domain"] == "laptop_monotonic" for r in rows)
        assert camera.starts == 1 and len(paths) == 3
        assert '"simulation_only": true' in capsys.readouterr().out


@pytest.mark.parametrize("url", ["http://example.com", "http://127.0.0.1/path", "http://user:pass@127.0.0.1", "file:///tmp/x", None])
def test_credentials_cannot_be_sent_to_other_hosts(url):
    with pytest.raises(HardwareError): base_url(url)


def test_inconsistent_raw_feedback_and_oversized_packet_rejected():
    feedback = {"command": 11, "servo_units": "raw_counts", "servo_positions": [2000] * 6,
                "raw_args_hex": bytes(24).hex()}
    with pytest.raises(HardwareError): feedback_counts(feedback)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("metadata.json", b" " * 65537)
        archive.writestr("rgb.png", b"invalid")
    with pytest.raises(HardwareError): decode_packet(buffer.getvalue(), (24, 32, 3))




def continuous_camera(config, camera, fps=30):
    camera.fps = fps
    config.update(fps=fps, max_pair_skew_s=.03, max_period_error_s=.015)
    config["camera"]["fps"] = fps
    config["robot"].update(acquisition="continuous", max_round_trip_s=2)
    def read():
        time.sleep(1 / camera.fps)
        camera.index += 1
        return CameraFrame(np.full((24, 32, 3), camera.index % 256, dtype=np.uint8),
                           time.monotonic(), camera.index * 1000 / camera.fps,
                           "simulation_only", camera.index)
    camera.read = camera.read_next = read


@pytest.mark.parametrize('fps', [5,30])
def test_continuous_pairs_survive_network_batching_and_restart(monkeypatch, tmp_path, fps):
    from nexarm_act import remote_factory
    original_request=remote_factory.request
    batch_counts=[]
    def track_request(url, token, path, **kwargs):
        if path=='/v1/act/batch':batch_counts.append(kwargs['body']['count'])
        return original_request(url, token, path, **kwargs)
    monkeypatch.setattr(remote_factory,'request',track_request)
    with simulated_link(monkeypatch, tmp_path) as (config, source, camera, paths):
        continuous_camera(config, camera, fps)
        observer = RemoteFactoryObserver(config).connect()
        try:
            observer.begin_episode()
            first_id = observer.stream_id
            samples = [observer.read_sample(config) for _ in range(fps)]
            times = [s.timing["state_receive_monotonic_s"] for s in samples]
            assert np.median(np.diff(times)) == pytest.approx(1/fps, abs=.005)
            assert len(paths) >= fps and camera.starts == 1
            assert batch_counts and set(batch_counts)=={1 if fps==5 else 6}
            assert all(s.timing["sampling_clock"] == "laptop_camera_frames" for s in samples)
            assert [s.timing["camera_frame_number"] for s in samples] == list(range(1, fps+1))
            observer.end_episode()
            count = len(paths)
            time.sleep(.08)
            assert len(paths) == count and source.worker is None
            observer.begin_episode()
            assert observer.stream_id != first_id
            assert observer.read_sample(config).timing["acquisition_stream_id"] == observer.stream_id
        finally:
            observer.close()
        assert source.worker is None


@pytest.mark.parametrize("failure", ["gap", "period", "feedback_jitter", "sequence_gap", "domain", "skew", "feedback"])
def test_continuous_acquisition_rejects_bad_device_samples(monkeypatch, tmp_path, failure):
    with simulated_link(monkeypatch, tmp_path) as (config, source, camera, _):
        continuous_camera(config, camera)
        original = source._observe
        def corrupt(frame):
            image, meta = original(frame)
            if meta["sequence"] == 2:
                if failure == "gap": meta["camera_frame_number"] += 1
                if failure == "period": meta["camera_device_timestamp_ms"] += 100
                if failure == "feedback_jitter": meta["state_receive_monotonic_s"] += .02
                if failure == "sequence_gap":
                    source.sequence += 1
                    meta["sequence"] += 1
                if failure == "domain": meta["camera_timestamp_domain"] = "changed_domain"
                if failure == "skew": meta["camera_receive_monotonic_s"] -= .1
                if failure == "feedback": raise HardwareError("query failed")
            return image, meta
        source._observe = corrupt
        observer = RemoteFactoryObserver(config).connect()
        try:
            observer.begin_episode()
            with pytest.raises(HardwareError) as error:
                for _ in range(6):
                    observer.read_sample(config)
            expected = {"gap": "相机帧号不连续", "period": "相机设备帧间隔超限",
                        "feedback_jitter": "本地反馈接收间隔超限",
                        "sequence_gap": "采样序号不连续", "domain": "相机时间域改变"}
            if failure in expected:
                assert expected[failure] in str(error.value)
                for field in ("camera_dt=", "feedback_dt=", "camera_frame=", "sequence=", "目标=33.33±15.00 ms"):
                    assert field in str(error.value)
        finally:
            observer.close()


def test_continuous_mode_requires_matching_laptop_fps(monkeypatch, tmp_path):
    with simulated_link(monkeypatch, tmp_path) as (config, _, camera, _):
        continuous_camera(config, camera)
        camera.fps = 15
        with pytest.raises(HardwareError, match="更新本地"):
            RemoteFactoryObserver(config).connect()


def test_malformed_batch_rejected():
    from nexarm_act.remote_wire import decode_batch
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr("../00.zip", b"invalid")
    with pytest.raises(HardwareError):
        decode_batch(output.getvalue(), (24, 32, 3))


def test_batch_transfer_budget_is_independent_of_device_sampling(monkeypatch,tmp_path):
    from nexarm_act import remote_factory
    with simulated_link(monkeypatch,tmp_path) as (config,source,camera,_):
        continuous_camera(config,camera,5)
        config['robot'].update(max_round_trip_s=.02,max_batch_transfer_s=1.)
        observer=RemoteFactoryObserver(config).connect()
        original=remote_factory.request
        def delayed(url,token,path,**kwargs):
            result=original(url,token,path,**kwargs)
            if path=='/v1/act/batch':
                assert kwargs['timeout']>=1.
                time.sleep(.06)
            return result
        monkeypatch.setattr(remote_factory,'request',delayed)
        try:
            observer.begin_episode()
            rows=[observer.read_sample(config) for _ in range(3)]
            assert all(row.timing['receive_and_decode_s']>.02 for row in rows)
            assert max(abs(np.diff([r.timing['state_receive_monotonic_s'] for r in rows])-.2))<.015
            config['robot']['max_batch_transfer_s']=.001
            with pytest.raises(HardwareError,match='传输/解码超时'):observer.read_sample(config)
        finally:observer.close()


def test_slow_consumer_over_three_seconds_pause_drains_all_frames(monkeypatch, tmp_path):
    with simulated_link(monkeypatch, tmp_path) as (config, source, camera, _):
        continuous_camera(config, camera)
        original_observe = source._observe
        clock_origin = time.monotonic()
        def deterministic_feedback_timestamps(frame):
            image, metadata = original_observe(frame)
            # This test exercises spool/drain behavior, not OS scheduling.
            # Keep simulated feedback tied to the simulated frame clock.
            metadata['camera_receive_monotonic_s'] = clock_origin + frame.frame_number / camera.fps
            stamp = metadata['camera_receive_monotonic_s'] + .001
            metadata['state_request_monotonic_s'] = stamp
            metadata['state_receive_monotonic_s'] = stamp
            return image, metadata
        source._observe = deterministic_feedback_timestamps
        observer = RemoteFactoryObserver(config).connect()
        spool = None
        try:
            observer.begin_episode()
            time.sleep(3.4)  # Previous 90-frame memory queue overflowed here.
            remaining = observer.pause_episode()
            assert remaining > 90
            spool = Path(source.spool.name)
            assert spool.is_dir() and source.error is None
            count = len(source.queue)
            frames = [observer.read_sample(config) for _ in range(remaining)]
            assert len(frames) == count
            assert [s.timing["camera_frame_number"] for s in frames] == list(range(1, remaining+1))
            assert not source.queue and not list(spool.iterdir())
        finally:
            observer.close()
        assert spool is not None and not spool.exists()
