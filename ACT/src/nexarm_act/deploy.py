"""Shadow-by-default ACT execution; all commands pass the recording executor."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

import numpy as np

from .collection import TimingError


def rollout(policy, reader, executor, *, fps, steps, log_path, execute=False,
            max_age_s=0.5, max_inference_s=0.2, clock=time.monotonic, sleep=time.sleep):
    """Reobserve after every action. Logs proposals even in shadow mode."""
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive")
    for value, name in ((max_age_s, "max_age_s"), (max_inference_s, "max_inference_s")):
        if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    policy.reset()
    count = 0
    with path.open("x", encoding="utf-8") as handle:
        for i in range(steps):
            start = clock()
            entry = {"step": i, "mode": "execute" if execute else "shadow",
                     "time_monotonic_s": start, "stage": "observation", "sent_action": None}
            try:
                obs = reader.read()
                infer_start = clock()
                state = np.asarray(obs.state)
                if state.shape != (6,) or not np.isfinite(state).all():
                    raise ValueError("invalid observation state")
                entry.update(state=state.tolist(), image_received_monotonic_s=obs.capture_monotonic_s,
                             state_received_monotonic_s=obs.state_monotonic_s)
                for stamp in (obs.capture_monotonic_s, obs.state_monotonic_s):
                    if not math.isfinite(stamp) or not 0 <= infer_start - stamp <= max_age_s:
                        raise TimingError("stale/future observation; no policy command sent")
                entry["stage"] = "inference"
                chunk = np.asarray(policy.propose({
                    "observation.state": obs.state, "observation.images.front": obs.image
                }))
                inferred = clock()
                if chunk.ndim != 2 or chunk.shape[1] != 6 or len(chunk) < 1 or not np.isfinite(chunk).all():
                    raise ValueError("policy returned invalid action chunk")
                entry.update(chunk=chunk.tolist(), inference_s=inferred - infer_start,
                             time_monotonic_s=inferred, stage="guard")
                if execute:
                    if inferred - infer_start > max_inference_s:
                        raise TimingError("inference exceeded latency budget")
                    if inferred - min(obs.capture_monotonic_s, obs.state_monotonic_s) > max_age_s:
                        raise TimingError("observation expired during inference")
                    action = executor.prepare(chunk[0])
                    entry.update(guarded_action=np.asarray(action).tolist(), stage="send_attempt",
                                 command_send_start_monotonic_s=clock(), send_outcome="unknown")
                    handle.write(json.dumps(entry, allow_nan=False) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                    sent = executor.execute(action, duration_ms=max(1, round(1000 / fps)),
                        deadline_monotonic_s=min(obs.capture_monotonic_s, obs.state_monotonic_s) + max_age_s)
                    entry["sent_action"] = np.asarray(sent).tolist()
                    entry.update(send_outcome="confirmed", command_send_return_monotonic_s=clock(),
                                 transport_ack=getattr(getattr(executor, "arm", None), "last_ack", None))
                else:
                    try:
                        entry["guarded_action"] = np.asarray(executor.prepare(chunk[0])).tolist()
                    except Exception as exc:
                        entry["guard_rejection"] = f"{type(exc).__name__}: {exc}"
                elapsed = clock() - start
                entry["cycle_s"] = elapsed
                if execute and elapsed > 1 / fps + 0.05:
                    entry["stage"] = "cycle_budget"
                    raise TimingError("control cycle exceeded budget; no further command sent")
                entry["stage"] = "completed"
            except BaseException as exc:
                entry["error"] = f"{type(exc).__name__}: {exc}"
                entry["transport_snapshot"] = getattr(getattr(executor, "arm", None), "last_snapshot", None)
                entry["transport_ack"] = getattr(getattr(executor, "arm", None), "last_ack", None)
                handle.write(json.dumps(entry, allow_nan=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                raise
            handle.write(json.dumps(entry, allow_nan=False) + "\n")
            handle.flush()
            count += 1
            elapsed = clock() - start
            sleep(max(0, 1 / fps - elapsed))
    return {"steps": count, "mode": "execute" if execute else "shadow", "log": str(path)}
