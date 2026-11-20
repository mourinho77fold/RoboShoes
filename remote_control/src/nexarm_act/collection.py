"""Local observation -> expert command -> exact sent label recording."""
from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np


class TimingError(RuntimeError):
    pass


class CollectionSession:
    """One writer, one clock domain; never substitute measured pose for a label."""

    def __init__(self, reader, executor, source, recorder, *, fps: int = 5,
                 max_observation_age_s: float = 0.5, max_source_age_s: float = 0.5,
                 max_period_error_s: float = 0.1, clock: Callable = time.monotonic, audit=None):
        if isinstance(fps, bool) or not isinstance(fps, int) or not 1 <= fps <= 60:
            raise ValueError("fps must be an integer between 1 and 60")
        for value in (max_observation_age_s, max_source_age_s, max_period_error_s):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("timing bounds must be finite and positive")
        self.reader, self.executor, self.source, self.recorder = reader, executor, source, recorder
        self.fps, self.clock = fps, clock
        self.audit = audit
        self._attempt = 0
        self.max_observation_age_s = max_observation_age_s
        self.max_source_age_s = max_source_age_s
        self.max_period_error_s = max_period_error_s
        self.active = False
        self.frames = 0
        self._last_send = None

    def start(self):
        if self.active:
            raise RuntimeError("episode is already recording")
        self.active, self.frames, self._last_send = True, 0, None

    def step(self, observation=None, *, control_deadline_monotonic_s=None):
        obs = self.reader.read() if observation is None else observation
        if not self.active:
            return obs, None
        self._attempt += 1
        attempt = self._attempt
        frame_index = self.frames
        def log(event, **fields):
            if self.audit is not None:
                self.audit.write(event, attempt=attempt,
                    episode_index=getattr(self.recorder, "episode_index", None),
                    frame_index=frame_index, **fields)
        log("step_started", state=np.asarray(obs.state).tolist(),
            image_received_monotonic_s=obs.capture_monotonic_s,
            state_received_monotonic_s=obs.state_monotonic_s)
        try:
            return self._step(obs, control_deadline_monotonic_s, log)
        except BaseException as exc:
            self.active = False
            log("step_failed", error_type=type(exc).__name__, error=str(exc),
                transport_snapshot=getattr(getattr(self.executor, "arm", None), "last_snapshot", None),
                transport_ack=getattr(getattr(self.executor, "arm", None), "last_ack", None))
            raise

    def _step(self, obs, control_deadline_monotonic_s, log):
        command = self.source.read(obs)
        if command is None:
            raise TimingError("expert source inactive: save/discard episode before releasing control")
        now = self.clock()
        if control_deadline_monotonic_s is not None:
            if not math.isfinite(control_deadline_monotonic_s) or now > control_deadline_monotonic_s:
                raise TimingError("operator control lease expired; no command sent")
        for stamp, bound, name in (
            (obs.capture_monotonic_s, self.max_observation_age_s, "image"),
            (obs.state_monotonic_s, self.max_observation_age_s, "state"),
            (command.source_monotonic_s, self.max_source_age_s, "expert command"),
        ):
            if not math.isfinite(stamp) or not 0 <= now - stamp <= bound:
                raise TimingError(f"stale or future {name}; no command sent")
        if self._last_send is not None:
            interval = now - self._last_send
            if abs(interval - 1 / self.fps) > self.max_period_error_s:
                raise TimingError(f"irregular period {interval:.3f}s; episode must be reviewed")
        prepared = self.executor.prepare(command.action)
        before = self.clock()
        # An ambiguous send exception propagates: no retry and no fabricated row.
        deadline = min(obs.capture_monotonic_s + self.max_observation_age_s,
                       obs.state_monotonic_s + self.max_observation_age_s,
                       command.source_monotonic_s + self.max_source_age_s)
        if control_deadline_monotonic_s is not None:
            deadline = min(deadline, control_deadline_monotonic_s)
        log("send_attempt", requested_action=np.asarray(command.action).tolist(),
            prepared_action=np.asarray(prepared).tolist(), deadline_monotonic_s=deadline,
            selected_expert_snapshot=getattr(getattr(self.executor, "arm", None), "selected_snapshot", None))
        sent = self.executor.execute(prepared, duration_ms=max(1, round(1000 / self.fps)),
                                     deadline_monotonic_s=deadline)
        after = self.clock()
        log("send_confirmed", sent_action=np.asarray(sent).tolist(),
            command_send_start_monotonic_s=before, command_send_return_monotonic_s=after,
            transport_ack=getattr(getattr(self.executor, "arm", None), "last_ack", None))
        if after > deadline:
            self.active = False
            raise TimingError("send completed after command deadline; motion outcome requires review")
        self.recorder.add_frame(np.asarray(obs.state, dtype=np.float32),
                                np.asarray(sent, dtype=np.float32), obs.image, timing={
            "image_received_monotonic_s": obs.capture_monotonic_s,
            "state_received_monotonic_s": obs.state_monotonic_s,
            "command_source_monotonic_s": command.source_monotonic_s,
            "command_send_start_monotonic_s": before,
            "command_send_return_monotonic_s": after,
            "camera_timestamp_ms": getattr(obs, "camera_timestamp_ms", None),
            "camera_timestamp_domain": getattr(obs, "camera_timestamp_domain", None),
            "raw_servo_counts": getattr(obs, "raw_servo_counts", None),
            "camera_frame_number": getattr(obs, "camera_frame_number", None),
            "state_request_monotonic_s": getattr(obs, "state_request_monotonic_s", None),
            "command_source_request_monotonic_s": getattr(command, "request_monotonic_s", None),
            "source": command.source,
            "requested_action": np.asarray(command.action).tolist(),
            "sent_action": np.asarray(sent).tolist(),
            "transport_snapshot": getattr(getattr(self.executor, "arm", None), "last_snapshot", None),
            "selected_expert_snapshot": getattr(getattr(self.executor, "arm", None), "selected_snapshot", None),
            "transport_ack": getattr(getattr(self.executor, "arm", None), "last_ack", None),
            "hardware_synchronized": False,
        })
        self.frames += 1
        self._last_send = before
        log("frame_recorded")
        return obs, sent

    def save(self, success=True, *, metadata=None, outcome=None):
        if not self.frames:
            raise ValueError("cannot save an empty episode")
        index = self.recorder.save_episode(success=success, metadata=metadata, outcome=outcome)
        self.active, self.frames, self._last_send = False, 0, None
        return index

    def discard(self):
        self.recorder.discard_episode()
        self.active, self.frames, self._last_send = False, 0, None
