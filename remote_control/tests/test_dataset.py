"""Wrapper tests plus an opt-in official LeRobot v2.1 integration test."""
from __future__ import annotations

import json
import os
import types
from pathlib import Path

import numpy as np
import pytest

from nexarm_act import dataset as ds


class FakeMetadata:
    def __init__(self, info):
        self.info = info

    @property
    def total_episodes(self):
        return self.info["total_episodes"]


class OfficialAPITestDouble:
    """Checks public API calls; never used as a production serializer."""
    calls = []

    def __init__(self, repo_id, root, **kwargs):
        self.root = Path(root)
        self.meta = FakeMetadata(json.loads((self.root / "meta/info.json").read_text()))
        self.frames, self.saved = [], []
        self.stopped = False
        self.episode_buffer = None

    @classmethod
    def create(cls, **kwargs):
        cls.calls.append(kwargs)
        root = Path(kwargs["root"])
        (root / "meta").mkdir(parents=True)
        info = {"codebase_version": "v2.1", "robot_type": kwargs["robot_type"],
                "features": kwargs["features"], "fps": kwargs["fps"],
                "total_episodes": 0, "total_frames": 0, "chunks_size": 1000,
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
                "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"}
        (root / "meta/info.json").write_text(json.dumps(info))
        return cls(kwargs["repo_id"], root)

    def create_episode_buffer(self):
        return {"size": 0, "episode_index": self.meta.total_episodes}

    def add_frame(self, frame, task, timestamp=None):
        self.frames.append((frame, task, timestamp))
        path = self.root / "images" / ds.CAMERA_KEY / f"episode_{self.meta.total_episodes:06d}"
        path.mkdir(parents=True, exist_ok=True)
        (path / f"frame_{len(self.frames) - 1:06d}.png").write_bytes(b"test PNG")

    def save_episode(self):
        index, count = self.meta.total_episodes, len(self.frames)
        self.saved.append(list(self.frames))
        self.meta.info["total_episodes"] += 1
        self.meta.info["total_frames"] += count
        (self.root / "meta/info.json").write_text(json.dumps(self.meta.info))
        rows = [("episodes.jsonl", {"episode_index": index, "length": count, "tasks": ["pick up the shoe"]}),
                ("episodes_stats.jsonl", {"episode_index": index, "stats": {}}),
                ("tasks.jsonl", {"task_index": 0, "task": "pick up the shoe"})]
        for name, row in rows:
            with (self.root / "meta" / name).open("a") as file:
                file.write(json.dumps(row) + "\n")
        for template in [self.meta.info["data_path"], self.meta.info["video_path"]]:
            path = self.root / template.format(episode_chunk=0, episode_index=index, video_key=ds.CAMERA_KEY)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"test double, not a real file")
        self.frames.clear()

    def clear_episode_buffer(self):
        self.frames.clear()
        self.episode_buffer = self.create_episode_buffer()

    def stop_image_writer(self):
        self.stopped = True


@pytest.fixture
def recorder(tmp_path, monkeypatch):
    OfficialAPITestDouble.calls = []
    monkeypatch.setattr(ds, "_load_lerobot", lambda: types.SimpleNamespace(
        LeRobotDataset=OfficialAPITestDouble, CODEBASE_VERSION="v2.1"))
    result = ds.V21Recorder("local/shoes", tmp_path / "dataset", 10, image_shape=(64, 64, 3),
                            provenance={"source": "mock"})
    yield result
    result.finalize(discard_pending=True)


def frame():
    return np.array([200, 0, 100, 20, 0, 30], dtype=np.float32), np.zeros((64, 64, 3), dtype=np.uint8)


def test_checked_image_writer_waits_and_propagates_disk_errors(tmp_path):
    from PIL import Image
    writer = ds.CheckedImageWriter(4)
    try:
        for i in range(12):
            writer.save_image(np.full((64, 64, 3), i, dtype=np.uint8), tmp_path / f"{i}.png")
        writer.wait_until_done()
        assert all(np.asarray(Image.open(tmp_path / f"{i}.png"))[0, 0, 0] == i for i in range(12))
        writer.save_image(np.zeros((64, 64, 3), dtype=np.uint8), tmp_path / "missing" / "frame.png")
        with pytest.raises(FileNotFoundError):
            writer.wait_until_done()
    finally:
        writer.stop()


def test_uses_official_api_and_absolute_cartesian_features(recorder):
    call = OfficialAPITestDouble.calls[0]
    assert call["use_videos"] is True
    assert call["batch_encoding_size"] == 1
    assert call["video_backend"] == "pyav"
    assert call["features"]["action"]["names"] == ds.POSE_NAMES
    state, image = frame()
    action = state + 1
    recorder.add_frame(state, action, image, timing={"command_sent_ns": 123})
    buffered, task, timestamp = recorder.dataset.frames[0]
    assert set(buffered) == {"observation.state", "action", ds.CAMERA_KEY}
    np.testing.assert_array_equal(buffered["action"], action)
    assert timestamp == 0
    assert task == "pick up the shoe"
    action[:] = 0
    assert buffered["action"][0] == 201


def test_resume_metadata_only_root_preserves_session_and_rejects_leftovers(recorder):
    root=recorder.root
    recorder.finalize()
    original=(root/ds.SESSION_PATH).read_bytes()
    resumed=ds.V21Recorder('local/shoes',root,10,image_shape=(64,64,3),resume=True,
                           provenance={'source':'mock'})
    assert resumed.episode_index==0 and resumed.dataset.root==root and resumed.dataset.meta.root==root
    assert (root/ds.SESSION_PATH).read_bytes()==original
    resumed.finalize()
    leftover=root/'orphan.parquet';leftover.write_bytes(b'untracked')
    with pytest.raises(ds.DatasetError,match='untracked artifacts'):
        ds.V21Recorder('local/shoes',root,10,image_shape=(64,64,3),resume=True,provenance={'source':'mock'})
    assert leftover.read_bytes()==b'untracked'


def test_binary_gripper_contract_accepts_only_binary_sixth_action(recorder):
    root = recorder.root.parent / "binary"
    binary = ds.V21Recorder("local/binary", root, 5, image_shape=(64,64,3),
        control_mode="servo_counts_binary_gripper", provenance={"action_label":{"schema":"binary"}})
    state=np.asarray([2010,2335,1824,3064,1997,2399],dtype=np.float32)
    image=np.zeros((64,64,3),dtype=np.uint8)
    try:
        binary.add_frame(state,np.asarray([2000,2300,1800,3000,2000,1],dtype=np.float32),image)
        stored=binary.dataset.frames[0][0]
        np.testing.assert_array_equal(stored["observation.state"],state)
        assert stored["action"].tolist()==[2000,2300,1800,3000,2000,1]
        assert ds._feature_definitions((64,64,3),"servo_counts_binary_gripper")["action"]["names"][-1]=="gripper_closed"
        with pytest.raises(ValueError,match="gripper_closed"):
            binary.add_frame(state,np.asarray([2000,2300,1800,3000,2000,2],dtype=np.float32),image)
    finally:
        binary.finalize(discard_pending=True)


def test_binary_gripper_contract_preserves_raw_state_and_labels_only_action_gripper(recorder):
    state = np.asarray([2010, 2335, 1824, 3064, 1997, 2399], dtype=np.float32)
    action = np.asarray([2000, 2300, 1800, 3000, 2000, 1], dtype=np.float32)
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    binary = ds.V21Recorder("local/binary", recorder.root.parent / "binary", 5,
        image_shape=(64, 64, 3), control_mode="servo_counts_binary_gripper",
        provenance={"action_label": {"schema": "binary_gripper"}})
    try:
        binary.add_frame(state, action, image)
        stored, _, _ = binary.dataset.frames[0]
        np.testing.assert_array_equal(stored["observation.state"], state)
        np.testing.assert_array_equal(stored["action"], action)
        assert ds._feature_definitions((64,64,3), "servo_counts_binary_gripper")["action"]["names"][-1] == "gripper_closed"
        with pytest.raises(ValueError, match="gripper_closed"):
            binary.add_frame(state, np.asarray([*action[:5], 2], dtype=np.float32), image)
    finally:
        binary.finalize(discard_pending=True)


def test_nominal_timestamp_and_real_timing_are_separate(recorder):
    state, image = frame()
    for i, capture in enumerate([1_000_000_000, 1_105_000_000, 1_207_000_000]):
        recorder.add_frame(state, state, image, timing={"loop_start_ns": capture, "camera_frame_id": 5 + i})
    assert recorder.save_episode(success=True, metadata={"shoe_id": "shoe_01"}) == 0
    assert recorder.pending_frames == 0
    assert [x[2] for x in recorder.dataset.saved[0]] == [0.0, 0.1, 0.2]
    details = ds._read_json(recorder.root / "meta/nexarm/episode_000000.json")
    assert details["metadata"]["shoe_id"] == "shoe_01"
    assert details["timing_summary"]["actual_timing_available"]
    assert details["timing_summary"]["interval_max_s"] == pytest.approx(0.105)
    audit = ds._read_jsonl(recorder.root / "meta/nexarm/episode_000000.timing.jsonl")
    assert audit[1]["camera_frame_id"] == 6
    assert audit[1]["timestamp"] == 0.1
    assert ds.validate_dataset(recorder.root)["valid"]


def test_discard_removes_stale_pngs_without_incrementing_episode(recorder):
    state, image = frame()
    for _ in range(4):
        recorder.add_frame(state, state, image)
    temporary = recorder.root / "images" / ds.CAMERA_KEY / "episode_000000"
    assert len(list(temporary.glob("*.png"))) == 4
    recorder.discard_episode()
    assert not temporary.exists()
    assert recorder.pending_frames == recorder.episode_index == 0
    recorder.add_frame(state, state, image)
    assert len(list(temporary.glob("*.png"))) == 1
    recorder.save_episode(success=False, outcome="missed grasp")
    details = ds._read_json(recorder.root / "meta/nexarm/episode_000000.json")
    assert details["success"] is False


def test_unsafe_silent_data_loss_rejected(recorder):
    with pytest.raises(ds.DatasetError, match="empty episode"):
        recorder.save_episode()
    state, image = frame()
    recorder.add_frame(state, state, image)
    with pytest.raises(ds.DatasetError, match="Unsaved frames"):
        recorder.finalize()
    recorder.discard()
    recorder.finalize()
    recorder.finalize()
    with pytest.raises(ds.DatasetError, match="finalized"):
        recorder.add_frame(state, state, image)


@pytest.mark.parametrize("field,value", [
    ("state", np.zeros(6, dtype=np.float64)), ("action", np.zeros(5, dtype=np.float32)),
    ("action", np.full(6, np.nan, dtype=np.float32)), ("image", np.zeros((64, 64, 3), dtype=np.float32)),
    ("image", np.zeros((64, 64, 4), dtype=np.uint8)),
])
def test_invalid_arrays_rejected_before_official_api(recorder, field, value):
    state, image = frame()
    kwargs = {"state": state, "action": state, "image": image}
    kwargs[field] = value
    with pytest.raises(ValueError):
        recorder.add_frame(**kwargs)
    assert recorder.pending_frames == len(recorder.dataset.frames) == 0


def test_nonfinite_timing_rejected_before_official_api(recorder):
    state, image = frame()
    with pytest.raises(ValueError):
        recorder.add_frame(state, state, image, timing={"capture": float("nan")})
    assert recorder.pending_frames == 0


def test_missing_dependency_has_actionable_error(monkeypatch):
    def unavailable(name):
        raise ImportError("test missing dependency")
    monkeypatch.setattr(ds.importlib, "import_module", unavailable)
    with pytest.raises(ds.DatasetError, match="lerobot==0.3.3"):
        ds._load_lerobot()


def test_v3_writer_rejected(monkeypatch):
    monkeypatch.setattr(ds.importlib, "import_module", lambda _: types.SimpleNamespace(CODEBASE_VERSION="v3.0"))
    with pytest.raises(ds.DatasetError, match="v3.0"):
        ds._load_lerobot()


def test_resume_matches_fps_camera_and_conventions(recorder):
    state, image = frame()
    recorder.add_frame(state, state, image)
    recorder.save_episode()
    recorder.finalize()
    continued = ds.V21Recorder("local/shoes", recorder.root, 10, image_shape=(64, 64, 3), resume=True)
    assert continued.episode_index == 1
    continued.finalize()
    with pytest.raises(ds.DatasetError, match="fps/image_shape"):
        ds.V21Recorder("local/shoes", recorder.root, 20, image_shape=(64, 64, 3), resume=True)
    with pytest.raises(FileExistsError):
        ds.V21Recorder("local/shoes", recorder.root, 10, image_shape=(64, 64, 3))
    path = recorder.root / ds.SESSION_PATH
    metadata = ds._read_json(path)
    metadata["action_convention"] = "joint_position"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ds.DatasetError, match="Cannot resume"):
        ds.V21Recorder("local/shoes", recorder.root, 10, image_shape=(64, 64, 3), resume=True)


def test_validate_detects_missing_audit(recorder):
    state, image = frame()
    recorder.add_frame(state, state, image)
    recorder.save_episode()
    (recorder.root / "meta/nexarm/episode_000000.timing.jsonl").unlink()
    result = ds.validate_dataset(recorder.root)
    assert not result["valid"]
    assert any("timing.jsonl" in error for error in result["errors"])


def test_dataset_version_checked_on_read(recorder):
    path = recorder.root / "meta/info.json"
    info = ds._read_json(path)
    info["codebase_version"] = "v3.0"
    path.write_text(json.dumps(info))
    assert not ds.validate_dataset(recorder.root)["valid"]


def test_servo_count_schema_range_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(ds, "_load_lerobot", lambda: types.SimpleNamespace(
        LeRobotDataset=OfficialAPITestDouble, CODEBASE_VERSION="v2.1"))
    recorder = ds.V21Recorder("local/counts", tmp_path / "counts", 10, image_shape=(64, 64, 3),
                              control_mode="servo_counts")
    state = np.full(6, 2048, dtype=np.float32)
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    for invalid in [-1, 4097, 1.5]:
        bad = state.copy()
        bad[0] = invalid
        with pytest.raises(ValueError, match="integer-valued raw counts"):
            recorder.add_frame(state, bad, image)
    recorder.add_frame(state, state + 1, image, timing={"command_send_start_monotonic_s": 1.0})
    recorder.add_frame(state, state + 2, image, timing={"command_send_start_monotonic_s": 1.1})
    recorder.save_episode()
    recorder.finalize()
    summary = ds.inspect_dataset(recorder.root)
    assert summary["session"]["control_mode"] == "servo_counts"
    assert summary["session"]["state_action_names"] == ds.COUNT_NAMES
    assert summary["info"]["features"]["action"]["names"] == ds.COUNT_NAMES
    assert summary["session"]["units"] == ["raw_count"] * 6
    details = ds._read_json(recorder.root / "meta/nexarm/episode_000000.json")
    assert details["timing_summary"]["actual_timing_available"]
    with pytest.raises(ds.DatasetError, match="control_mode"):
        ds.V21Recorder("local/counts", recorder.root, 10, image_shape=(64, 64, 3), resume=True)
    resumed = ds.V21Recorder("local/counts", recorder.root, 10, image_shape=(64, 64, 3),
                            resume=True, control_mode="servo_counts")
    resumed.finalize()


def test_reject_small_av1_frames(tmp_path):
    with pytest.raises(ValueError, match="at least 64"):
        ds.V21Recorder("local/shoes", tmp_path / "bad", 10, image_shape=(32, 32, 3))


@pytest.mark.parametrize("original,current,mode,expected", [
    ({"simulation_only": True}, {"simulation_only": False}, "cartesian_pose", "simulated and real"),
    ({"simulation_only": False}, {"simulation_only": True}, "servo_counts", "simulated and real"),
    ({"control": {"fixed_speed_field": 100, "duration_ms_annotation": 200}},
     {"control": {"fixed_speed_field": 200, "duration_ms_annotation": 200}}, "servo_counts", "control provenance"),
    ({"control": {"fixed_speed_field": 100, "duration_ms_annotation": 200}},
     {"control": {"fixed_speed_field": 100, "duration_ms_annotation": 100}}, "servo_counts", "control provenance"),
    ({"camera": {"serial": "123"}}, {"camera": {"serial": "456"}}, "cartesian_pose", "camera.serial"),
    ({"camera": {"mount": "fixed"}}, {"camera": {"mount": "wrist"}}, "servo_counts", "camera.mount"),
    ({"calibration_id": "v1"}, {"calibration_id": "v2"}, "servo_counts", "calibration_id"),
])
def test_resume_rejects_known_physical_provenance_changes(tmp_path, monkeypatch, original, current, mode, expected):
    monkeypatch.setattr(ds, "_load_lerobot", lambda: types.SimpleNamespace(
        LeRobotDataset=OfficialAPITestDouble, CODEBASE_VERSION="v2.1"))
    root = tmp_path / "provenance"
    state, image = frame()
    if mode == "servo_counts":
        state = np.full(6, 2048, dtype=np.float32)
    recorder = ds.V21Recorder("local/shoes", root, 10, image_shape=(64, 64, 3),
                              control_mode=mode, provenance=original)
    recorder.add_frame(state, state, image)
    recorder.save_episode()
    recorder.finalize()
    with pytest.raises(ds.DatasetError, match=expected):
        ds.V21Recorder("local/shoes", root, 10, image_shape=(64, 64, 3),
                       control_mode=mode, provenance=current, resume=True)
    assert ds.inspect_dataset(root)["total_episodes"] == 1


def test_resume_provenance_allows_legacy_missing_values_and_operator_changes():
    ds._check_resume_provenance({}, {"simulation_only": False, "control": {"fixed_speed_field": 100}}, "servo_counts")
    ds._check_resume_provenance(
        {"camera": {"serial": None}, "calibration_id": None, "operator": "A", "shoe_id": "1", "session_id": "x"},
        {"camera": {"serial": "123"}, "calibration_id": "v1", "operator": "B", "shoe_id": "2", "session_id": "y"},
        "servo_counts",
    )


@pytest.mark.parametrize("control_mode", ["cartesian_pose", "servo_counts"])
@pytest.mark.skipif(os.environ.get("RUN_LEROBOT_INTEGRATION") != "1",
                    reason="Set RUN_LEROBOT_INTEGRATION=1 in the pinned LeRobot environment")
def test_official_v21_roundtrip_and_resume(tmp_path, control_mode):
    module = ds._load_lerobot()
    root = tmp_path / "real_v21"
    state, image = frame()
    if control_mode == "servo_counts":
        state = np.full(6, 2048, dtype=np.float32)
    with ds.V21Recorder("local/shoes_test", root, 10, image_shape=(64, 64, 3),
                        provenance={"source": "synthetic_test"}, control_mode=control_mode) as recorder:
        for _ in range(8):
            recorder.add_frame(state, state, image)
        recorder.discard_episode()
        for i in range(6):
            recorder.add_frame(state + i, state + i + 1, image, timing={"loop_start_ns": i * 100_000_000})
        recorder.save_episode()
    report = ds.validate_dataset(root, deep=True)
    assert report["valid"], report
    loaded = module.LeRobotDataset("local/shoes_test", root=root, video_backend="pyav")
    sample = loaded[2]
    assert tuple(sample["action"].shape) == (6,)
    assert tuple(sample[ds.CAMERA_KEY].shape) == (3, 64, 64)
    np.testing.assert_allclose(sample["action"].numpy(), state + 3)
    with ds.V21Recorder("local/shoes_test", root, 10, image_shape=(64, 64, 3),
                        resume=True, control_mode=control_mode) as recorder:
        assert recorder.episode_index == 1
        for _ in range(4):
            recorder.add_frame(state, state, image)
        recorder.save_episode(success=False)
    report = ds.validate_dataset(root, deep=True)
    assert report["valid"], report
    assert report["total_episodes"] == 2
    assert report["total_frames"] == 10
