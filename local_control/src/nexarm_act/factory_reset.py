"""Locally timed joint-space return to a recorded episode first-frame state.

No collision planner: the operator must clear the swept workspace. No reset,
torque, master remapping or firmware command is issued. Includes gripper axis.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import threading

import numpy as np

from .factory_control import position_frames
from .hardware import SafetyError, vector6


# Cancelling delivery does not stop an already delivered servo goal. Read
# feedback until that motion settles before defining the first reset corridor.
INITIAL_RESET_SETTLE = {'stable_span_counts':6,'stable_samples':4,
                        'stable_min_s':.6,'max_wait_s':15.}


class ResetTrackingStop(SafetyError):
    """End a measured reset failure; only a new explicit reset can recover."""


def load_initial_pose(path):
    data = Path(path).read_bytes()
    value = json.loads(data)
    source=value.get('source',{})
    episode=source.get('episode_index')
    if (value.get("schema_version") != 1 or value.get("control_mode") != "servo_counts"
            or type(episode) is not int or episode<0
            or value.get("pose_id") != f"episode-{episode:06d}-frame-000000"
            or source.get("field") != "observation.state" or source.get("frame_index") != 0):
        raise ValueError("initial pose must identify a recorded episode frame 0 observation.state")
    target = vector6(value["target_counts"], "initial target")
    if np.any(target != np.rint(target)) or np.any(target < 0) or np.any(target > 4096):
        raise ValueError("initial pose requires six integer raw counts")
    reset = value["reset"]
    if reset.get('strategy','incremental') not in ('incremental','segmented'):
        raise ValueError('unknown initial-pose return strategy')
    if reset.get('strategy')=='segmented':
        segment=vector6(reset.get('segment_counts'),'reset segment_counts')
        if np.any(segment!=np.rint(segment)) or np.any(segment<1) or np.any(segment>512):
            raise ValueError('reset segment_counts must be integers in 1..512')
    for name, low, high in (("control_hz",1,30),("timeout_s",1,300),
                            ("heartbeat_timeout_s",.2,2)):
        v = reset[name]
        if type(v) not in (int,float) or not math.isfinite(v) or not low <= v <= high:
            raise ValueError("invalid reset " + name)
    for name in ("max_velocity_counts_s", "tolerance_counts"):
        if np.any(vector6(reset[name], name) <= 0):
            raise ValueError("reset " + name + " must be positive")
    if type(reset["stable_samples"]) is not int or not 2 <= reset["stable_samples"] <= 50:
        raise ValueError("reset requires consecutive stable feedback samples")
    if np.any(vector6(reset["max_velocity_counts_s"]) / reset["control_hz"] < 1):
        raise ValueError("reset rate must permit at least one integer count per tick")
    position_frames(target,reset["speed_field"],reset["acceleration_field"])
    return value, hashlib.sha256(data).hexdigest()


class InitialPoseReturn:
    """One return operation; each local tick validates fresh measured counts.

    Heartbeat refreshes only this slow return's lease. Loss of server heartbeat
    stops new targets locally; already delivered targets may continue moving.
    """
    def __init__(self, controller, pose, digest):
        self.controller, self.pose, self.digest = controller, pose, digest
        self.target = vector6(pose["target_counts"])
        controller._bounds(self.target)
        self.settings = pose["reset"]
        self.velocity = vector6(self.settings["max_velocity_counts_s"])
        self.tolerance = vector6(self.settings["tolerance_counts"])
        self.segmented=self.settings.get('strategy')=='segmented'
        self.segment=vector6(self.settings['segment_counts']) if self.segmented else controller.limits['max_step']
        if np.any(self.tolerance > self.segment):
            raise ValueError("reset tolerance cannot exceed local maximum step")
        if np.any(self.velocity > controller.limits["max_velocity_counts_s"]):
            raise ValueError("reset speed cannot exceed local safety velocity")
        if (self.settings["speed_field"] > controller.config["robot"]["speed_field"]
                or self.settings["acceleration_field"] > controller.config["robot"]["acceleration_field"]):
            raise ValueError("reset register speed/acceleration cannot exceed local settings")
        self.operation = None
        self.thread = None
        self.stop_event = threading.Event()

    def info(self):
        return {"pose_id":self.pose["pose_id"], "pose_sha256":self.digest,
                "target_counts":self.target.astype(int).tolist(), "reset":self.settings,
                "startup_settle":dict(INITIAL_RESET_SETTLE) if self.segmented and getattr(self,'scope','initial_pose')=='initial_pose' else None,
                "gripper_corridor_mode":('wait_without_new_targets_until_waypoint_deadline'
                    if self.segmented and getattr(self,'scope','initial_pose')=='initial_pose' else 'strict'),
                "trajectory":('joint_space_segmented_no_collision_planner' if self.segmented
                               else 'joint_space_incremental_no_collision_planner')}

    def status(self):
        with self.controller.lock:
            return {"ok":True,"service_epoch":self.controller.epoch,
                    "initial_pose":self.info(), **(self.operation or {"status":"idle"})}

    def _identity(self, body):
        if (body.get("service_epoch") != self.controller.epoch
                or self.operation is None or body.get("operation_id") != self.operation["operation_id"]):
            raise SafetyError("local initial-pose operation identity mismatch")

    def start(self, body, *, launch_worker=True):
        c = self.controller
        with c.lock:
            if body.get("service_epoch") != c.epoch:
                raise SafetyError("service restarted before initial-pose return")
            if body.get("pose_id") != self.pose["pose_id"] or body.get("pose_sha256") != self.digest:
                raise SafetyError("local initial-pose file differs from server")
            if self.operation is not None and self.operation["status"] == "running":
                raise SafetyError("local initial-pose return is already running")
            rid = body.get("request_id")
            if (not isinstance(rid,str) or len(rid)!=32
                    or any(ch not in '0123456789abcdef' for ch in rid) or rid in c.seen):
                raise SafetyError("invalid or replayed initial-pose operation")
            full_validation = (c.config["safety"].get("validated_on_hardware") is True
                               and bool(c.config.get("calibration_id")))
            if not full_validation and (self.settings["speed_field"]>50 or self.settings["acceleration_field"]>5
                                        or np.any(self.velocity>50)):
                raise SafetyError("local small-step I/O qualification permits slow initial-pose return only")
            c.arm(scope=getattr(self,'scope','initial_pose'))
            try:
                c.seen.append(rid)
                c.reset_active = True
                self.started = self.last_tick = self.last_write = c.clock()
                self.heartbeat_deadline = c.clock() + self.settings["heartbeat_timeout_s"]
                c.expires = self.heartbeat_deadline
                self.lease = c.lease
                self.last_target = c.last_action.copy()
                self.segment_origin=self.last_target.copy()
                self.progress_state = self.last_target.copy()
                self.progress_at = np.full(6,c.clock())
                self.commanded_axes = np.zeros(6,dtype=bool)
                self.waiting_feedback = False
                self.stable = 0
                self.segment_pending=False
                self.segment_sent_at=c.clock()
                self.startup_settling=(self.segmented and getattr(self,'scope','initial_pose')=='initial_pose')
                self.startup_samples=[(c.clock(),self.last_target.copy())]
                self.operation = {"operation_id":rid,"status":"running","pose_reached":False,
                                  "state_counts":self.last_target.astype(int).tolist(),
                                  "error_counts":(self.target-self.last_target).tolist(),
                                  "motion_batches_sent":0,"elapsed_s":0.,"reason":None}
                if self.startup_settling:
                    self.operation.update(waiting_for_previous_motion=True,startup_settle_elapsed_s=0.,
                                          waiting_for_gripper_transient=False)
                self.stop_event = threading.Event()
                c.log({"event":"initial_pose_start", **self.status()},durable=True)
                if launch_worker:
                    self.thread = threading.Thread(target=self._run,args=(rid,self.stop_event),daemon=True)
                    self.thread.start()
                return self.status()
            except BaseException:
                c.reset_active = False
                c.disarm("initial-pose start failed")
                raise

    def _finish(self, status, reason=None):
        c = self.controller
        if status == "succeeded" and getattr(self, 'scope', 'initial_pose') == 'initial_pose':
            c.reset_required = False
        self.operation.update(status=status,reason=reason,pose_reached=status=="succeeded",
                              elapsed_s=c.clock()-self.started,waiting_for_feedback=False)
        if 'waiting_for_previous_motion' in self.operation:
            self.operation['waiting_for_previous_motion']=False
            self.operation['waiting_for_gripper_transient']=False
        self.stop_event.set()
        c.reset_active = False
        c.disarm("initial-pose " + status)
        c.log({"event":"initial_pose_finished",**self.status()})

    def heartbeat(self, body):
        c = self.controller
        with c.lock:
            self._identity(body)
            if self.operation["status"] == "running":
                if c.clock() >= self.heartbeat_deadline:
                    self._finish("cancelled","server heartbeat expired; no further targets")
                else:
                    self.heartbeat_deadline = c.clock() + self.settings["heartbeat_timeout_s"]
                    c.expires = self.heartbeat_deadline
            return self.status()

    def cancel(self, body=None, reason="operator"):
        with self.controller.lock:
            if body is not None:
                self._identity(body)
            if self.operation is not None and self.operation["status"] == "running":
                self._finish("cancelled",reason)
            return self.status()

    def tick(self):
        c = self.controller
        with c.lock:
            if self.operation is None or self.operation["status"] != "running":
                return self.status()
            if self.segmented:
                return self._tick_segmented()
            try:
                now = c.clock()
                if c.lease != self.lease or now >= self.heartbeat_deadline:
                    self._finish("cancelled","authorization withdrawn or server heartbeat expired")
                    return self.status()
                if now-self.started >= self.settings["timeout_s"]:
                    raise SafetyError("local initial-pose return timed out")
                period = 1/self.settings["control_hz"]
                cycle_budget = max(3*period,c.config["safety"]["max_feedback_s"]*2)
                if now-self.last_tick > cycle_budget:
                    raise SafetyError("local initial-pose control loop stalled")
                if now-self.last_tick < period*.95:
                    return self.status()
                self.last_tick = now
                current,_,_,received = c.read()
                c._bounds(current)
                if c.clock() >= min(self.heartbeat_deadline,self.started+self.settings["timeout_s"]):
                    raise SafetyError("local initial-pose deadline expired during feedback")
                if np.any(np.abs(current-self.last_target) > c.limits["max_tracking_error"]):
                    raise SafetyError("tracking error during initial-pose return")
                self.operation.update(state_counts=current.astype(int).tolist(),
                                      error_counts=(self.target-current).tolist(),elapsed_s=c.clock()-self.started)
                progress = np.abs(self.progress_state-self.target)-np.abs(current-self.target)
                progressed = progress >= 2
                self.progress_at[progressed] = c.clock()
                self.progress_state[progressed] = current[progressed]
                stalled = (self.commanded_axes & (np.abs(current-self.target)>self.tolerance)
                           & ((c.clock()-self.progress_at)>2.))
                if np.any(stalled):
                    axes=(np.flatnonzero(stalled)+1).tolist()
                    raise SafetyError(f"initial-pose joints made no measured progress for 2s: axes={axes} "
                                      f"state={current.astype(int).tolist()} last_target={self.last_target.astype(int).tolist()}")
                self.stable = self.stable+1 if np.all(np.abs(current-self.target)<=self.tolerance) else 0
                if self.stable >= self.settings["stable_samples"]:
                    self._finish("succeeded")
                    return self.status()
                dt = min(max(0,c.clock()-self.last_write),period)
                step = np.floor(np.minimum(c.limits["max_step"],self.velocity*dt))
                target = self.last_target + np.clip(self.target-self.last_target,-step,step)
                if np.array_equal(target,self.last_target):
                    return self.status()  # Await fresh feedback after the last write.
                c._bounds(target)
                if np.any(np.abs(target-current)>c.limits["max_step"]):
                    # Do not keep advancing the reference ahead of slow motors.
                    # Keep the last delivered goal and wait for real feedback;
                    # no duplicate motion write, no increase of max_step.
                    self.operation['waiting_for_feedback']=True
                    if not self.waiting_feedback:
                        c.log({"event":"initial_pose_waiting_feedback","state":current.astype(int).tolist(),
                               "last_target":self.last_target.astype(int).tolist()})
                    self.waiting_feedback=True
                    return self.status()
                self.operation['waiting_for_feedback']=False
                self.waiting_feedback=False
                deadline = min(self.heartbeat_deadline,self.started+self.settings["timeout_s"],
                               now+cycle_budget)
                payload = position_frames(target,self.settings["speed_field"],self.settings["acceleration_field"])
                audit_started = c.clock()
                c.log({"event":"initial_pose_send_attempt","operation_id":self.operation["operation_id"],
                       "target":target.astype(int).tolist(),"state":current.astype(int).tolist()},durable=True)
                audit_elapsed = c.clock()-audit_started
                deadline = min(deadline,self.heartbeat_deadline)
                if c.clock() >= deadline or c.lease != self.lease:
                    raise SafetyError(f"local initial-pose deadline expired after audit: audit_ms={audit_elapsed*1000:.1f}")
                # fsync may exceed the lifetime of the pre-audit feedback. Keep
                # the audited target fixed, query again, and validate it against
                # fresh measured counts. Never extend heartbeat/cycle deadlines
                # or silently relax the configured feedback freshness bound.
                fresh,_,_,fresh_received = c.read()
                c._bounds(fresh)
                if np.any(np.abs(fresh-self.last_target)>c.limits["max_tracking_error"]):
                    raise SafetyError("tracking error after audit during initial-pose return")
                if np.any(np.abs(target-fresh)>c.limits["max_step"]):
                    raise SafetyError("target step from fresh feedback exceeds limit after audit")
                deadline = min(deadline,self.heartbeat_deadline,
                               fresh_received+c.config["safety"]["max_feedback_s"])
                if c.clock() >= deadline or c.lease != self.lease:
                    raise SafetyError(f"local initial-pose deadline expired before write: audit_ms={audit_elapsed*1000:.1f}")
                feedback_age_before_write_ms = (c.clock()-fresh_received)*1000
                c.transport.write(payload,deadline=deadline)
                self.last_target,self.last_write = target.copy(),c.clock()
                self.commanded_axes |= target != self.progress_state
                c.last_action,c.last_send = target.copy(),c.clock()
                c.motion_batches_sent += 1
                self.operation["motion_batches_sent"] += 1
                c.log({"event":"initial_pose_wire_written","operation_id":self.operation["operation_id"],
                       "target":target.astype(int).tolist(),"controller_acknowledged":False,
                       "fresh_state":fresh.astype(int).tolist(),"audit_ms":audit_elapsed*1000,
                       "feedback_age_before_write_ms":feedback_age_before_write_ms})
            except BaseException as exc:
                c.fault = type(exc).__name__ + ": " + str(exc)
                self._finish("failed",c.fault)
                if not isinstance(exc,Exception):
                    raise
            return self.status()

    def _settle_before_first_reset_target(self,current):
        """No write or goal replay while a cancelled command is still moving."""
        c=self.controller;p=INITIAL_RESET_SETTLE;now=c.clock()
        elapsed=now-self.started
        self.operation.update(waiting_for_previous_motion=True,startup_settle_elapsed_s=elapsed)
        candidate=self.startup_samples+[(now,current.copy())]
        span=np.ptp(np.asarray([state for _,state in candidate]),axis=0)
        if np.any(span>p['stable_span_counts']):
            self.startup_samples=[(now,current.copy())]
        else:self.startup_samples=candidate
        duration=now-self.startup_samples[0][0]
        self.operation.update(startup_settle_stable_samples=len(self.startup_samples),
                              startup_settle_stable_duration_s=duration)
        if len(self.startup_samples)>=p['stable_samples'] and duration>=p['stable_min_s']-1e-9:
            # The first segment is anchored to stable measured state, not the
            # earlier arm()/authorization sample while a previous goal moved.
            self.last_target=current.copy();self.segment_origin=current.copy()
            c.last_action=current.copy()
            self.startup_settling=False
            self.operation['waiting_for_previous_motion']=False
            c.log({'event':'initial_pose_previous_motion_stable',
                   'operation_id':self.operation['operation_id'],'state':current.astype(int).tolist(),
                   'elapsed_s':elapsed,'stable_duration_s':duration,
                   'sample_span_counts':span.astype(int).tolist()})
            return True
        if elapsed>=p['max_wait_s']:
            raise SafetyError(f'initial-pose previous motion did not settle before first target: '
                              f'elapsed_s={elapsed:.2f}, state={current.astype(int).tolist()}')
        return False

    def _tick_segmented(self):
        """Slow bounded waypoints independent of the policy's per-cycle step.

        Each waypoint is sent once and held until measured feedback arrives.
        Larger target separation avoids the observed small-command deadband.
        """
        c=self.controller
        try:
            now=c.clock()
            if c.lease!=self.lease or now>=self.heartbeat_deadline:
                self._finish('cancelled','authorization withdrawn or server heartbeat expired')
                return self.status()
            if now-self.started>=self.settings['timeout_s']:
                raise SafetyError('local initial-pose return timed out')
            period=1/self.settings['control_hz']
            cycle_budget=max(3*period,c.config['safety']['max_feedback_s']*2)
            if now-self.last_tick>cycle_budget:
                raise SafetyError('local initial-pose control loop stalled')
            if now-self.last_tick<period*.95:return self.status()
            self.last_tick=now
            current,_,_,_=c.read();c._bounds(current)
            if c.clock()>=min(self.heartbeat_deadline,self.started+self.settings['timeout_s']):
                raise SafetyError('local initial-pose deadline expired during feedback')
            self.operation.update(state_counts=current.astype(int).tolist(),
                error_counts=(self.target-current).tolist(),elapsed_s=c.clock()-self.started)
            c.log({'event':'initial_pose_feedback','operation_id':self.operation['operation_id'],
                   'state':current.astype(int).tolist(),'target':self.last_target.astype(int).tolist(),
                   'elapsed_s':c.clock()-self.started})
            if self.startup_settling and not self._settle_before_first_reset_target(current):
                return self.status()
            # All commanded waypoints and measured states remain in the
            # segment corridor; tolerance reflects observed loaded-joint error.
            corridor_low=np.minimum(self.segment_origin,self.last_target)-self.tolerance
            corridor_high=np.maximum(self.segment_origin,self.last_target)+self.tolerance
            outside=(current<corridor_low)|(current>corridor_high)
            initial_reset=getattr(self,'scope','initial_pose')=='initial_pose'
            gripper_transient=bool(initial_reset and self.segment_pending and outside[5])
            if gripper_transient:
                # One reverse gripper sample is not a new command. Hold the
                # existing waypoint; never advance or resend while outside.
                if not self.operation.get('waiting_for_gripper_transient'):
                    c.log({'event':'initial_pose_gripper_transient_wait',
                           'operation_id':self.operation['operation_id'],
                           'measured':int(current[5]),'target':int(self.last_target[5]),
                           'allowed':[float(corridor_low[5]),float(corridor_high[5])]})
                outside[5]=False
            self.operation['waiting_for_gripper_transient']=gripper_transient
            if np.any(outside):
                axis=int(np.flatnonzero(outside)[0])
                raise ResetTrackingStop(f'measured state left initial-pose segment corridor: '
                    f'axis {axis+1}, measured {int(current[axis])}, '
                    f'allowed [{corridor_low[axis]:g},{corridor_high[axis]:g}]')
            arrived=np.abs(current-self.target)<=self.tolerance
            if getattr(self,'force_first_write',False):
                # pi goals must actually be delivered once, even when their
                # displacement is smaller than the loaded-joint tolerance.
                if self.operation['motion_batches_sent']==0:
                    arrived[:]=False
                elif c.clock()-self.segment_sent_at < float(np.max(np.abs(self.last_target-self.segment_origin)/self.velocity))+.5:
                    return self.status()
            self.stable=self.stable+1 if np.all(arrived) else 0
            if self.stable>=self.settings['stable_samples']:
                self._finish('succeeded');return self.status()
            if np.all(arrived):return self.status()
            if self.segment_pending:
                pending=np.abs(current-self.last_target)>self.tolerance
                if np.any(pending):
                    # Loaded joints may settle short of an intermediate
                    # waypoint. After its nominal travel time, accept measured
                    # forward progress to plan the next bounded waypoint from
                    # actual feedback. Final-pose tolerance remains unchanged.
                    sent_delta=self.last_target-self.segment_origin
                    progress=np.sign(sent_delta)*(current-self.segment_origin)
                    waypoint_threshold=np.maximum(2.,np.abs(sent_delta)*.25)
                    meaningful=(np.abs(sent_delta)<=self.tolerance)|(progress>=waypoint_threshold)
                    waypoint_time=float(np.max(np.abs(sent_delta)/self.velocity))+.5
                    intermediate=np.any(self.last_target!=self.target)
                    if (intermediate and np.all(meaningful) and not gripper_transient
                            and c.clock()-self.segment_sent_at>=waypoint_time):
                        self.segment_pending=False
                    else:
                        wait_limit=float(np.max(np.abs(sent_delta)/self.velocity))+3.
                        if c.clock()-self.segment_sent_at>wait_limit:
                            axes=(np.flatnonzero(pending)+1).tolist()
                            raise ResetTrackingStop(f'initial-pose waypoint not reached: axes={axes}, window_s={wait_limit:g}')
                        self.operation['waiting_for_feedback']=True
                        return self.status()
                self.segment_pending=False
            delta=self.target-current
            target=current+np.clip(delta,-self.segment,self.segment)
            target[arrived]=self.target[arrived]
            c._bounds(target)
            payload=position_frames(target,self.settings['speed_field'],self.settings['acceleration_field'])
            c.log({'event':'initial_pose_send_attempt','operation_id':self.operation['operation_id'],
                'strategy':'segmented','target':target.astype(int).tolist(),'state':current.astype(int).tolist()},durable=True)
            deadline=min(self.heartbeat_deadline,self.started+self.settings['timeout_s'],now+cycle_budget)
            if c.clock()>=deadline or c.lease!=self.lease:
                raise SafetyError('local initial-pose deadline expired after audit')
            fresh,_,_,received=c.read();c._bounds(fresh)
            if np.any(np.abs(fresh-current)>self.tolerance):
                raise SafetyError('initial-pose state changed during audit')
            if np.any(np.abs(target-fresh)>self.segment+self.tolerance):
                raise SafetyError('initial-pose target exceeds segment allowance')
            deadline=min(deadline,self.heartbeat_deadline,received+c.config['safety']['max_feedback_s'])
            if c.clock()>=deadline or c.lease!=self.lease:
                raise SafetyError('local initial-pose deadline expired before write')
            if (getattr(self,'force_first_write',False)
                    and self.operation['motion_batches_sent']==0 and c.clock()>=self.input_deadline):
                raise SafetyError('pi inference observation expired before serial write')
            c.transport.write(payload,deadline=deadline)
            self.segment_origin=fresh.copy();self.last_target=target.copy()
            self.segment_sent_at=self.last_write=c.clock();self.segment_pending=True
            self.operation['waiting_for_feedback']=True
            c.last_action,c.last_send=target.copy(),c.clock()
            c.motion_batches_sent+=1;self.operation['motion_batches_sent']+=1
            c.log({'event':'initial_pose_wire_written','operation_id':self.operation['operation_id'],
                'strategy':'segmented','target':target.astype(int).tolist(),'controller_acknowledged':False})
        except ResetTrackingStop as exc:
            reason=type(exc).__name__+': '+str(exc)
            if getattr(self,'scope','initial_pose')=='initial_pose':
                c.reset_required=True
                c.last_tracking_stop={'operation_id':self.operation['operation_id'],
                    'reason':reason,'motion_batches_sent':self.operation['motion_batches_sent'],
                    'local_monotonic_s':c.clock()}
            else:c.fault=reason
            self._finish('failed',reason)
        except BaseException as exc:
            c.fault=type(exc).__name__+': '+str(exc)
            self._finish('failed',c.fault)
            if not isinstance(exc,Exception):raise
        return self.status()

    def _run(self, operation_id, stop_event):
        period = 1/self.settings["control_hz"]
        due = self.controller.clock() + period
        while not stop_event.wait(max(0,due-self.controller.clock())):
            with self.controller.lock:
                if self.operation["operation_id"] != operation_id or self.operation["status"] != "running":
                    return
                self.tick()
                # Compensate for query/fsync time, but never burst catch-up writes.
                due = max(due+period,self.controller.clock()+period*.05)

    def close(self):
        self.cancel(reason="local service stopping")
        if self.thread is not None:
            self.thread.join(timeout=2)
