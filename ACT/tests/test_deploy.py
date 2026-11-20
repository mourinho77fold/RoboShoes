import json
from types import SimpleNamespace

import numpy as np
import pytest

from nexarm_act.deploy import rollout
from nexarm_act.collection import TimingError


def components():
    obs = SimpleNamespace(state=np.ones(6), image=np.zeros((8,8,3), dtype=np.uint8),
                          capture_monotonic_s=10., state_monotonic_s=10.)
    reader = SimpleNamespace(read=lambda: obs)
    policy = SimpleNamespace(reset=lambda: None, propose=lambda x: np.ones((3,6)))
    calls = []
    executor = SimpleNamespace(prepare=lambda x: x, execute=lambda a, **kw: calls.append(a) or a)
    return policy, reader, executor, calls


def test_shadow_has_no_motion(tmp_path):
    p,r,e,calls = components()
    result = rollout(p,r,e,fps=5,steps=2,log_path=tmp_path/'shadow.jsonl',clock=lambda:10.,sleep=lambda _:None)
    assert result['steps'] == 2 and not calls
    assert len((tmp_path/'shadow.jsonl').read_text().splitlines()) == 2


def test_execute_reobserves_and_only_sends_first_action(tmp_path):
    p,r,e,calls = components()
    rollout(p,r,e,fps=5,steps=2,log_path=tmp_path/'run.jsonl',execute=True,clock=lambda:10.,sleep=lambda _:None)
    assert len(calls) == 2
    assert all(a.shape == (6,) for a in calls)


def test_stale_observation_no_motion(tmp_path):
    p,r,e,calls = components()
    with pytest.raises(TimingError):
        rollout(p,r,e,fps=5,steps=1,log_path=tmp_path/'stale.jsonl',execute=True,clock=lambda:20.)
    assert not calls


def test_invalid_chunk_no_motion(tmp_path):
    p,r,e,calls = components()
    p.propose = lambda x: np.full((3,6),np.nan)
    with pytest.raises(ValueError, match='invalid action'):
        rollout(p,r,e,fps=5,steps=1,log_path=tmp_path/'nan.jsonl',execute=True,clock=lambda:10.)
    assert not calls


@pytest.mark.parametrize("failure", ["stale", "infer", "nan"])
def test_early_failures_are_logged(tmp_path, failure):
    p,r,e,calls = components()
    if failure == "infer":
        p.propose = lambda x: (_ for _ in ()).throw(RuntimeError("model failed"))
    elif failure == "nan":
        p.propose = lambda x: np.full((3,6),np.nan)
    path = tmp_path / "failure.jsonl"
    with pytest.raises((RuntimeError, ValueError)):
        rollout(p,r,e,fps=5,steps=1,log_path=path,execute=True,clock=lambda:20. if failure=="stale" else 10.)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 1 and "error" in rows[0] and not calls


def test_pending_send_written_before_ambiguous_failure(tmp_path):
    p,r,e,calls = components()
    path = tmp_path / "unknown.jsonl"
    def fail(*args, **kwargs):
        assert json.loads(path.read_text().splitlines()[0])["stage"] == "send_attempt"
        raise KeyboardInterrupt()
    e.execute = fail
    with pytest.raises(KeyboardInterrupt):
        rollout(p,r,e,fps=5,steps=1,log_path=path,execute=True,clock=lambda:10.)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[-1]["send_outcome"] == "unknown" and "error" in rows[-1]


@pytest.mark.parametrize("value", [float("nan"), 0., -1.])
def test_invalid_latency_bound_rejected(tmp_path, value):
    p,r,e,calls = components()
    with pytest.raises(ValueError, match="finite and positive"):
        rollout(p,r,e,fps=5,steps=1,log_path=tmp_path/"x",max_inference_s=value)
