import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import tarfile
import types

import numpy as np
import pytest

from nexarm_act import passive
from nexarm_act.dataset import DatasetError, _check_resume_provenance


class Writer:
    def __init__(self):
        self.frames, self.episodes = [], []

    @property
    def pending_frames(self):
        return len(self.frames)

    @property
    def episode_index(self):
        return len(self.episodes)

    def add_frame(self, state, action, image, **kwargs):
        self.frames.append((state.copy(), action.copy(), image.copy(), kwargs))

    def save_episode(self, **kwargs):
        index = self.episode_index
        self.episodes.append((self.frames, kwargs))
        self.frames = []
        return index

    def discard_episode(self):
        self.frames = []


def sample(index):
    return passive.Sample(np.full(6, index, dtype=np.float32), np.full((64, 64, 3), index, dtype=np.uint8),
        {"state_request_monotonic_s": index / 5, "state_receive_monotonic_s": index / 5 + .01})


def test_future_labels_and_unlabeled_tail_never_cross_episodes():
    writer = Writer()
    first = passive.PassiveEpisode(writer, 2)
    for i in range(1, 6):
        first.append(sample(i))
    assert first.finish(success=True) == 0
    frames, details = writer.episodes[0]
    assert len(frames) == 3
    assert details["metadata"]["unlabeled_tail_frames"] == 2
    for i, (state, action, image, extra) in enumerate(frames, 1):
        assert (state == i).all() and (action == i + 2).all() and (image == i).all()
        assert extra["timing"]["action_observation_offset_s"] == pytest.approx(.4)
        assert extra["timing"]["motion_command_sent"] is False
    second = passive.PassiveEpisode(writer, 2)
    second.append(sample(100))
    assert second.finish(success=True) is None
    assert writer.episode_index == 1 and not writer.frames


def test_binary_gripper_labels_future_count_and_preserves_measured_state():
    writer = Writer()
    writer.control_mode = "servo_counts_binary_gripper"
    episode = passive.PassiveEpisode(writer, 1, gripper_threshold=1965)
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    def measured(index, gripper):
        state = np.asarray([2000 + index, 2100, 2200, 2300, 2400, gripper], dtype=np.float32)
        timing = {"state_request_monotonic_s": index / 5,
                  "state_receive_monotonic_s": index / 5 + .01}
        return passive.Sample(state, image, timing)
    episode.append(measured(0, 1800))
    episode.append(measured(1, 2400))
    episode.append(measured(2, 1500))
    episode.finish(success=True)
    frames = writer.episodes[0][0]
    np.testing.assert_array_equal(frames[0][0], [2000,2100,2200,2300,2400,1800])
    assert frames[0][1].tolist() == [2001,2100,2200,2300,2400,1]
    assert frames[1][1].tolist() == [2002,2100,2200,2300,2400,0]
    assert frames[0][3]["timing"]["gripper_label_source_count"] == 2400


@pytest.mark.parametrize("count,expected", [(1500,0),(1964,0),(1965,0),(1966,1),(2400,1)])
def test_binary_gripper_threshold(count, expected):
    assert passive.label_gripper_closed(count, 1965) == expected


def test_discard_clears_pending_pairs():
    writer = Writer()
    episode = passive.PassiveEpisode(writer, 1)
    episode.append(sample(1))
    episode.append(sample(2))
    episode.finish(discard=True)
    assert not writer.frames and not episode.queue and writer.episode_index == 0


def test_only_feedback_command_can_reach_sdk_send(monkeypatch):
    sent = []
    monkeypatch.setattr(passive.sdk.NexArm, "_send", lambda self, cmd, args=b"": sent.append((cmd, args)))
    client = passive.ReadOnlyClient(port="/unused")
    frame = passive.sdk._Frame(1, 11, struct.pack("<12h", *([0] * 6 + [2000] * 6)))
    monkeypatch.setattr(client, "_next_frame", lambda: frame)
    assert client.get_feedback().servo_positions == (2000,) * 6
    for cmd, args in [(10, b""), (11, b"x"), (1, b"")]:
        with pytest.raises(passive.HardwareError):
            client._send(cmd, args)
    assert sent == [(11, b"")]


def test_feedback_timeouts_are_not_retried(monkeypatch):
    calls = []
    def request(self, command, args, **kwargs):
        calls.append(kwargs)
        raise passive.sdk.NexArmTimeout("test")
    monkeypatch.setattr(passive.sdk.NexArm, "_request", request)
    with pytest.raises(passive.sdk.NexArmTimeout):
        passive.ReadOnlyClient(port="/unused")._request(11, retries=5)
    assert calls[0]["retries"] == 0


@pytest.mark.parametrize("old,new", [(None, 1), (1, None), (1, 2)])
def test_cannot_resume_with_different_action_label(old, new):
    def provenance(h):
        return {} if h is None else {"action_label": passive.action_label(h)}
    with pytest.raises(DatasetError, match="action_label"):
        _check_resume_provenance(provenance(old), provenance(new), "servo_counts")


class FakeKeys:
    def __init__(self, batches):
        self.batches = iter(batches)

    def poll(self):
        return next(self.batches)


def test_terminal_success_discard_failure_and_quit(monkeypatch):
    writer = Writer()
    config = {"fps": 5, "action_offset_frames": 1, "max_period_error_s": .15}
    counter = iter(range(1, 20))
    monkeypatch.setattr(passive, "read_sample", lambda *_: sample(next(counter)))
    clock = iter(i * .25 for i in range(100))
    monkeypatch.setattr(passive.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(passive.time, "sleep", lambda *_: None)
    # Each empty batch permits another capture; the final q saves unknown.
    keys = FakeKeys([["\n"], [], ["s"], ["\n"], [], ["d"],
                     ["\n"], [], ["f"], ["\n"], [], ["q"]])
    passive.interactive(writer, None, None, config, keys)
    assert [kwargs["success"] for _, kwargs in writer.episodes] == [True, False, None]
    assert writer.episodes[-1][1]["outcome"] == "interrupted_or_quit"
    assert all(len(frames) == 1 for frames, _ in writer.episodes)


def test_paused_episode_cannot_resume_across_scene_reset(monkeypatch):
    writer = Writer()
    config = {"fps": 5, "action_offset_frames": 1, "max_period_error_s": .15}
    counter = iter(range(1, 20))
    monkeypatch.setattr(passive, "read_sample", lambda *_: sample(next(counter)))
    clock = iter(i * .25 for i in range(100))
    monkeypatch.setattr(passive.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(passive.time, "sleep", lambda *_: None)
    passive.interactive(writer, None, None, config,
                        FakeKeys([["\n"], [], ["\n"], ["\n"], ["s"], ["q"]]))
    assert len(writer.episodes[0][0]) == 1


def test_read_error_saves_unknown_without_filling_frames(monkeypatch, capsys):
    writer = Writer()
    config = {"fps": 5, "action_offset_frames": 1, "max_period_error_s": .15}
    results = iter([sample(1), sample(2), RuntimeError("USB lost")])
    def read(*_):
        result = next(results)
        if isinstance(result, Exception):
            raise result
        return result
    monkeypatch.setattr(passive, "read_sample", read)
    clock = iter(i * .25 for i in range(100))
    monkeypatch.setattr(passive.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(passive.time, "sleep", lambda *_: None)
    passive.interactive(writer, None, None, config, FakeKeys([["\n"], [], [], ["q"]]))
    assert len(writer.episodes[0][0]) == 1
    assert writer.episodes[0][1]["success"] is None
    assert writer.episodes[0][1]["outcome"] == "read_or_timing_error"
    assert writer.episodes[0][1]["metadata"]["stop_detail"] == "USB lost"
    after_error=capsys.readouterr().out.split('采集异常，已暂停：',1)[1]
    assert '可保存' not in after_error


def test_ten_minute_limit_pauses_and_requires_explicit_save(monkeypatch, capsys):
    writer = Writer()
    config = {"fps": 30, "action_offset_frames": 1, "max_period_error_s": .015,
              "max_episode_duration_s": 600}
    clock = [0.]
    class Observer:
        device_paced = True
        def begin_episode(self): pass
        def pause_episode(self): return 0
        def end_episode(self): pass
    def read(*_):
        clock[0] += 1/30
        index = round(clock[0] * 30)
        return passive.Sample(np.full(6, index, dtype=np.float32), np.zeros((2, 2, 3), dtype=np.uint8),
                              {"state_request_monotonic_s": clock[0], "state_receive_monotonic_s": clock[0] + .001})
    class Keys:
        calls = 0
        def poll(self):
            self.calls += 1
            if self.calls == 1: return ["\n"]
            if self.calls <= 18001: return []
            assert not writer.episodes  # Reaching 600s must not auto-save.
            return ["s", "q"]
    monkeypatch.setattr(passive.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(passive.time, "sleep", lambda _: None)
    monkeypatch.setattr(passive, "read_sample", read)
    passive.interactive(writer, Observer(), None, config, Keys())
    assert len(writer.episodes) == 1
    assert len(writer.episodes[0][0]) == 17999
    assert writer.episodes[0][1]["success"] is True
    assert writer.episodes[0][1]["metadata"]["pause_reason"] == "duration_limit"
    assert "已达到单集上限 600 秒，已暂停" in capsys.readouterr().out


def test_manual_enter_pauses_and_drains_before_saves(monkeypatch):
    writer = Writer()
    index = iter(range(1, 30))
    clock = [0.]
    class Observer:
        device_paced = True
        paused = False
        def begin_episode(self): pass
        def pause_episode(self): self.paused = True; return 3
        def end_episode(self): pass
    observer = Observer()
    def read(*_):
        clock[0] += .04
        return sample(next(index))
    class Keys:
        calls = 0
        def poll(self):
            self.calls += 1
            if self.calls == 1: return ["\n"]
            if self.calls == 3: return ["\n"]
            if self.calls == 4:
                assert observer.paused and not writer.episodes and writer.pending_frames == 4
                return ["s"]
            if self.calls == 5: return ["q"]
            return []
    monkeypatch.setattr(passive.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(passive.time, "sleep", lambda _: None)
    monkeypatch.setattr(passive, "read_sample", read)
    passive.interactive(writer, observer, None, {"fps": 30, "action_offset_frames": 1}, Keys())
    assert writer.episodes[0][1]["success"] is True
    assert len(writer.episodes[0][0]) == 4


def test_old_bridge_config_rejected():
    with pytest.raises(ValueError, match="factory_passive"):
        passive.validate_config({"robot": {"backend": "espnow_serial"}})


def test_diagnose_keeps_each_response_and_identifies_unchanged_channel(monkeypatch, capsys):
    values = iter([(100, 3244, 200, 300, 2068, 1000),
                   (120, 3244, 250, 400, 2068, 1500),
                   (110, 3244, 190, 350, 2068, 1200)])
    class Observer:
        def read(self):
            state = np.array(next(values), dtype=np.float32)
            self.last_response = types.SimpleNamespace(as_dict=lambda: {"raw_args_hex": "aabb"})
            return state, 10., 10.03
    monkeypatch.setattr(passive.time, "sleep", lambda *_: None)
    stream = io.StringIO()
    report, sample = passive.diagnose(Observer(), None, {"fps": 5}, 3, trace=stream, live=True)
    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert len(rows) == 3 and sample is None
    assert report["count_range_in_test"] == [20, 0, 60, 100, 0, 500]
    assert report["unchanged_feedback_channels"] == [2, 5]
    assert report["feedback_freshness_verified"] is False
    assert rows[0]["raw_feedback"]["raw_args_hex"] == "aabb"
    assert all(row["motion_command_sent"] is False for row in rows)
    assert "[0003/3]" in capsys.readouterr().out


def test_diagnose_partial_trace_survives_query_failure(monkeypatch):
    class Observer:
        calls = 0
        def read(self):
            self.calls += 1
            if self.calls > 1:
                raise RuntimeError("USB disconnected")
            return np.full(6, 2000, dtype=np.float32), 1., 1.02
    monkeypatch.setattr(passive.time, "sleep", lambda *_: None)
    stream = io.StringIO()
    with pytest.raises(RuntimeError, match="disconnected"):
        passive.diagnose(Observer(), None, {"fps": 5}, 3, trace=stream)
    assert len(stream.getvalue().splitlines()) == 1


def test_doctor_trace_never_overwrites_evidence_before_opening_devices(tmp_path, monkeypatch):
    config = Path(__file__).resolve().parents[2] / "local_control/tests/fixtures/configs/factory.example.json"
    trace = tmp_path / "existing.jsonl"
    trace.write_text("existing evidence\n")
    monkeypatch.setattr(passive.FactoryObserver, "connect", lambda self: pytest.fail("must not connect"))
    with pytest.raises(FileExistsError):
        passive.main(["doctor", "--config", str(config), "--trace-file", str(trace)])
    assert trace.read_text() == "existing evidence\n"


def test_missing_count_feedback_cannot_be_recorded():
    config = {"robot": {"port": "/unused", "timeout_s": .25, "baudrate": 1000000}}
    observer = passive.FactoryObserver(config)
    observer.client = types.SimpleNamespace(get_feedback=lambda: types.SimpleNamespace(
        servo_positions=None, as_dict=lambda: {"pose": "test"}))
    with pytest.raises(passive.HardwareError, match="没有六路"):
        observer.read()
