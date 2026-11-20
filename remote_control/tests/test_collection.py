from types import SimpleNamespace

import numpy as np
import pytest

from nexarm_act.collection import CollectionSession, TimingError
from nexarm_act.hardware import Command


class Recorder:
    def __init__(self):
        self.rows = []
    def add_frame(self, state, action, image, **kwargs):
        self.rows.append((state, action, image, kwargs))
    def save_episode(self, **kwargs):
        self.saved = kwargs
        return 0
    def discard_episode(self):
        self.rows.clear()


def fixture():
    obs = SimpleNamespace(state=np.zeros(6, dtype=np.float32), image=np.zeros((8,8,3), dtype=np.uint8),
                          capture_monotonic_s=9.99, state_monotonic_s=9.99)
    source = SimpleNamespace(read=lambda o: Command(np.ones(6, dtype=np.float32)*1.2, 9.99))
    executor = SimpleNamespace(prepare=lambda a: np.rint(a), execute=lambda a, **kwargs: a)
    recorder = Recorder()
    session = CollectionSession(None, executor, source, recorder, clock=lambda: 10.)
    return session, obs, recorder


def test_records_sent_target_and_precommand_measured_state():
    session, obs, recorder = fixture()
    session.start()
    session.step(obs)
    state, action, _, extra = recorder.rows[0]
    np.testing.assert_array_equal(state, np.zeros(6))
    np.testing.assert_array_equal(action, np.ones(6))
    assert extra['timing']['requested_action'][0] == pytest.approx(1.2)
    assert extra['timing']['sent_action'] == [1.] * 6
    session.save()
    assert not session.active


def test_stale_image_prevents_send():
    session, obs, recorder = fixture()
    session.start()
    obs.capture_monotonic_s = 1.
    with pytest.raises(TimingError, match='image'):
        session.step(obs)
    assert not recorder.rows


def test_unknown_send_error_is_not_retried_or_recorded():
    session, obs, recorder = fixture()
    calls = []
    def fail(*a, **kw):
        calls.append(1)
        raise TimeoutError('unknown send outcome')
    session.executor.execute = fail
    session.start()
    with pytest.raises(TimeoutError):
        session.step(obs)
    assert calls == [1] and recorder.rows == []


def test_gap_is_not_hidden_as_regular_sample():
    session, obs, recorder = fixture()
    session.start()
    session.step(obs)
    session._last_send = 8.
    with pytest.raises(TimingError, match='period'):
        session.step(obs)
    assert len(recorder.rows) == 1


def test_inactive_source_does_not_supply_false_labels():
    session, obs, recorder = fixture()
    session.start()
    session.source.read = lambda o: None
    with pytest.raises(TimingError, match='inactive'):
        session.step(obs)
    assert not recorder.rows


def test_control_lease_rechecked_after_blocking_expert_read():
    session, obs, recorder = fixture()
    session.start()
    with pytest.raises(TimingError, match="operator control lease"):
        session.step(obs, control_deadline_monotonic_s=9.9)
    assert not recorder.rows and not session.active


def test_control_lease_included_in_executor_deadline():
    session, obs, recorder = fixture()
    deadlines = []
    session.executor.execute = lambda a, **kw: deadlines.append(kw["deadline_monotonic_s"]) or a
    session.start()
    session.step(obs, control_deadline_monotonic_s=10.1)
    assert deadlines == [10.1]


def test_failed_first_send_has_persistent_attempt_audit(tmp_path):
    import json
    from nexarm_act.audit import CommandAudit
    session, obs, recorder = fixture()
    audit = CommandAudit(tmp_path)
    session.audit = audit
    session.executor.execute = lambda *a, **kw: (_ for _ in ()).throw(TimeoutError("unknown send outcome"))
    session.start()
    with pytest.raises(TimeoutError):
        session.step(obs)
    audit.close()
    events = [json.loads(line) for line in audit.path.read_text().splitlines()]
    assert [row["event"] for row in events] == ["step_started", "send_attempt", "step_failed"]
    assert not recorder.rows


def test_confirmed_late_command_retained_in_audit_not_training(tmp_path):
    import json
    from nexarm_act.audit import CommandAudit
    session, obs, recorder = fixture()
    audit = CommandAudit(tmp_path)
    session.audit = audit
    values = iter([10., 10., 11.])
    session.clock = lambda: next(values)
    session.start()
    with pytest.raises(TimingError, match="deadline"):
        session.step(obs)
    audit.close()
    events = [json.loads(line) for line in audit.path.read_text().splitlines()]
    assert "send_confirmed" in [row["event"] for row in events]
    assert events[-1]["event"] == "step_failed"
    assert not recorder.rows
