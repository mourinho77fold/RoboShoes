"""Execute complete action chunks with an explicit device-monotonic 5/30Hz clock.

This path does not wait for each low-precision joint to settle. It validates
counts, ownership, input age, and feedback before each serial submission.
ACT may explicitly request bounded gripper pacing. Binary-gripper ACT can hold
the previous arm target briefly when feedback lags; targets remain unchanged.
"""
from __future__ import annotations

import threading
import numpy as np

from .factory_control import position_frames
from .hardware import SafetyError, vector6


ACT_GRIPPER_PACING = {
    'supported': True, 'axis': 6, 'tolerance_counts': 20, 'stable_samples': 3,
    'settled_tolerance_counts': 26, 'settled_stable_samples': 6,
    'settled_sample_span_counts': 6, 'settled_min_s': 0.5,
    'stall_timeout_s': 2.0, 'max_wait_s': 5.0, 'max_chunk_duration_s': 15.0,
}

# A position plateau is an execution barrier, not a contact/grasp sensor.
BINARY_CLOSE_WAIT = {
    'supported': True, 'stable_span_counts': 6, 'stable_samples': 4,
    'stable_min_s': .6, 'minimum_command_s': 1.,
    # Full closure was still settling at 8s in the field (feedback 2701),
    # then held 2701..2702. Leave time to confirm its measured plateau.
    'max_wait_s': 12., 'max_total_wait_s': 24.,
}


class TrackingStop(SafetyError):
    """A measured tracking stop permits an explicit initial-pose recovery."""


class PolicyChunkExecutor:
    def __init__(self,controller,settings,*,enabled=False):
        self.controller=controller;self.enabled=enabled;self.settings=settings
        if (type(settings['fps']) is not int or settings['fps'] not in (5,30)
                or settings['chunk_size']!=10 or settings['fps']!=controller.config['fps']):
            raise ValueError('action chunk requires 10 actions at the configured device rate (5 or 30Hz)')
        self.max_step=vector6(settings['max_step_counts'],'action max_step_counts')
        self.max_tracking=vector6(settings['max_tracking_error_counts'],'action max_tracking_error_counts')
        self.binary_gripper=settings.get('binary_gripper')
        self.arm_pacing=settings.get('arm_feedback_pacing')
        if self.arm_pacing is not None:
            if settings['fps'] != 5 or not isinstance(self.arm_pacing, dict):
                raise ValueError('arm feedback pacing requires 5Hz settings')
            for key,low,high in (('max_wait_s',.2,2.),('max_total_wait_s',.2,4.)):
                value=self.arm_pacing.get(key)
                if type(value) not in (int,float) or not np.isfinite(value) or not low<=value<=high:
                    raise ValueError('invalid arm feedback pacing '+key)
        if self.binary_gripper is not None:
            if not isinstance(self.binary_gripper,dict):
                raise ValueError('binary_gripper settings must be an object')
            self.gripper_open_count=self.binary_gripper.get('open_count')
            self.gripper_closed_count=self.binary_gripper.get('closed_count')
            if (type(self.gripper_open_count) is not int or type(self.gripper_closed_count) is not int
                    or not controller.limits['lower'][5] <= self.gripper_open_count <= controller.limits['upper'][5]
                    or not controller.limits['lower'][5] <= self.gripper_closed_count <= controller.limits['upper'][5]
                    or self.gripper_open_count >= self.gripper_closed_count):
                raise ValueError('binary gripper endpoints must be ordered, bounded servo counts')
        if np.any(self.max_step<=0) or np.any(self.max_step>512) or np.any(self.max_tracking<=0):
            raise ValueError('invalid action chunk step/tracking limits')
        for key,low,high in (('max_observation_age_s',.2,5),('heartbeat_timeout_s',.2,2),('max_tick_lateness_s',.01,.5)):
            v=settings[key]
            if type(v) not in (int,float) or not np.isfinite(v) or not low<=v<=high:
                raise ValueError('invalid action chunk '+key)
        if (not 1<=settings['speed_field']<=controller.config['robot']['speed_field']
                or not 1<=settings['acceleration_field']<=controller.config['robot']['acceleration_field']):
            raise ValueError('action register speed/acceleration exceeds configured hardware values')
        position_frames([2048]*6,settings['speed_field'],settings['acceleration_field'])
        self.operation=None;self.thread=None;self.stop_event=threading.Event()

    def info(self):
        return {'enabled':self.enabled,'mode':'action_chunk',**self.settings,
                'binary_gripper_supported':self.binary_gripper is not None,
                'binary_gripper_close_wait':dict(BINARY_CLOSE_WAIT) if self.binary_gripper is not None else None,
                'arm_feedback_pacing_supported':self.arm_pacing is not None,
                'act_gripper_pacing': dict(ACT_GRIPPER_PACING)}

    def status(self):
        with self.controller.lock:
            return {'ok':True,'service_epoch':self.controller.epoch,
                    'reset_required':self.controller.reset_required,
                    'action_chunk':self.info(), 'pi_chunk':self.info(),**(self.operation or {'status':'idle'})}

    def _identity(self,body):
        if (body.get('service_epoch')!=self.controller.epoch or self.operation is None
                or body.get('operation_id')!=self.operation['operation_id']):
            raise SafetyError('action chunk operation identity mismatch')

    def start(self,body,*,launch_worker=True):
        c=self.controller
        with c.lock:
            if not self.enabled:raise SafetyError('action chunk execution disabled on device')
            if c.reset_active or (self.operation and self.operation['status']=='running'):
                raise SafetyError('another operation is running')
            if body.get('service_epoch')!=c.epoch:raise SafetyError('action chunk service identity mismatch')
            rid=body.get('request_id')
            if not isinstance(rid,str) or len(rid)!=32 or any(ch not in '0123456789abcdef' for ch in rid) or rid in c.seen:
                raise SafetyError('invalid or replayed action chunk request')
            snapshot=next((s for s in c.snapshots if s[0]==body.get('observation_token')),None)
            if snapshot is None:raise SafetyError('action chunk observation missing or consumed')
            input_deadline=min(snapshot[2],snapshot[3])+self.settings['max_observation_age_s']
            if c.clock()>=input_deadline:raise SafetyError('action chunk inference observation expired')
            paced = body.get('gripper_feedback_pacing', False)
            if type(paced) is not bool:
                raise ValueError('invalid gripper_feedback_pacing; boolean required')
            binary_gripper = body.get('binary_gripper', False)
            if type(binary_gripper) is not bool or binary_gripper and self.binary_gripper is None:
                raise SafetyError('binary gripper actions require matching local binary-gripper endpoint configuration')
            if binary_gripper and paced:
                raise ValueError('binary gripper labels use bounded command mapping, not position-reached pacing')
            close_wait=body.get('binary_gripper_close_wait',False)
            if type(close_wait) is not bool or close_wait and not binary_gripper:
                raise ValueError('binary_gripper_close_wait requires binary gripper labels')
            actions=np.asarray(body.get('actions'),dtype=float)
            if actions.shape!=(self.settings['chunk_size'],6) or not np.isfinite(actions).all():
                raise ValueError('action chunk requires finite [10,6] absolute counts')
            if binary_gripper and not np.isin(actions[:,5],(0,1)).all():
                raise ValueError('binary gripper label must be exactly 0 (open) or 1 (closed)')
            targets=np.rint(actions)
            if binary_gripper:
                if np.any(actions[:,:5]<c.limits['lower'][:5]) or np.any(actions[:,:5]>c.limits['upper'][:5]):
                    raise SafetyError('binary-gripper action has a non-gripper axis outside configured count bounds')
            else:
                for action,target in zip(actions,targets):c._bounds(action);c._bounds(target)
            checked_axes = slice(0,5) if binary_gripper else slice(None)
            if np.any(np.abs(targets[0,checked_axes]-snapshot[4][checked_axes])>self.max_step[checked_axes]):
                raise SafetyError('action chunk first action exceeds configured step')
            if np.any(np.abs(np.diff(targets[:,checked_axes],axis=0))>self.max_step[checked_axes]):
                raise SafetyError('action chunk adjacent actions exceed configured step')
            current,_,_,_=c.read();c._bounds(current)
            if np.any(np.abs(current[checked_axes]-snapshot[4][checked_axes])>self.max_tracking[checked_axes]):
                raise SafetyError('action chunk robot drift during inference exceeds limit')
            if np.any(np.abs(targets[0,checked_axes]-current[checked_axes])>self.max_step[checked_axes]):
                raise SafetyError('action chunk first action exceeds step from fresh feedback')
            if binary_gripper:
                position=int(current[5]);expanded=[]
                for label in targets[:,5]:
                    endpoint=self.gripper_closed_count if label==1 else self.gripper_open_count
                    delta=np.clip(endpoint-position,-self.max_step[5],self.max_step[5])
                    position=int(position+delta)
                    expanded.append(position)
                targets[:,5]=expanded
                for target in targets:c._bounds(target)
            c.log({'event':'action_chunk_accepted','operation_id':rid,'actions':actions.tolist(),
                'targets':targets.astype(int).tolist(),'inference_state':np.asarray(snapshot[4]).tolist(),
                'settings':self.settings, 'gripper_feedback_pacing':paced,
                'binary_gripper':binary_gripper,
                'binary_gripper_endpoints': ({'open_count':self.gripper_open_count,
                    'closed_count':self.gripper_closed_count} if binary_gripper else None)},durable=True)
            if c.clock()>=input_deadline:raise SafetyError('action input expired during durable audit')
            c.arm(scope='policy_chunk')
            try:
                self.targets=targets;self.input_deadline=input_deadline
                self.started=self.due=c.clock();self.last_sent=self.started
                self.gripper_paced=paced;self.binary_gripper_active=binary_gripper
                self.binary_close_wait=close_wait
                self.binary_labels=actions[:,5].astype(int).tolist() if binary_gripper else []
                self.binary_previous_label=None
                self.close_started=None;self.close_samples=[];self.close_total=0.
                self.close_stable_at=None;self.close_confirmed_count=0
                self.arm_paced=binary_gripper and self.arm_pacing is not None
                self.arm_wait_started=None;self.arm_wait_total=0.
                self.wait_started=None;self.wait_total=0.
                self.gripper_progress=current[5];self.gripper_progress_at=self.started
                self.gripper_stable=0
                self.gripper_settle_samples=[];self.gripper_settle_started=None
                self.heartbeat_deadline=self.started+self.settings['heartbeat_timeout_s']
                c.expires=self.heartbeat_deadline;self.lease=c.lease;c.seen.append(rid);c.reset_active=True
                self.stop_event=threading.Event()
                self.operation={'operation_id':rid,'status':'running','actions_total':len(targets),
                    'actions_sent':0,'motion_batches_sent':0,'pose_reached':False,
                    'state_counts':current.astype(int).tolist(),'elapsed_s':0.,'reason':None,
                    'target_counts':targets[-1].astype(int).tolist(),'max_lateness_ms':0.}
                if self.arm_paced:
                    self.operation.update(waiting_for_arm=False,arm_wait_s=0.,arm_feedback_pacing=True)
                if close_wait:
                    self.operation.update(binary_gripper_close_wait=True,waiting_for_gripper_close=False,
                        gripper_close_wait_s=0.,gripper_close_confirmations=0,
                        gripper_close_motion_batches_sent=0,gripper_close_stable=False)
                if paced:
                    self.operation.update(gripper_feedback_pacing=True, gripper_reached=False,
                                          gripper_settled=False,
                                          waiting_for_gripper=False, gripper_wait_s=0.)
                if launch_worker:
                    self.thread=threading.Thread(target=self._run,args=(rid,self.stop_event),daemon=True)
                    self.thread.start()
                return self.status()
            except BaseException:
                c.reset_active=False;c.disarm('action chunk start failed');raise

    def _finish(self,status,reason=None):
        c=self.controller
        if self.arm_paced:
            self._end_arm_wait()
        if self.gripper_paced:
            self._end_gripper_wait()
        if self.binary_close_wait and self.close_started is not None:
            self.operation.update(waiting_for_gripper_close=False,
                gripper_close_wait_s=self.close_total+c.clock()-self.close_started)
        self.operation.update(status=status,reason=reason,elapsed_s=c.clock()-self.started)
        self.stop_event.set();c.reset_active=False;c.disarm('action chunk '+status)
        c.log({'event':'action_chunk_finished',**self.status()})

    def heartbeat(self,body):
        c=self.controller
        with c.lock:
            self._identity(body)
            if self.operation['status']=='running':
                if c.clock()>=self.heartbeat_deadline:self._finish('cancelled','action chunk heartbeat expired')
                else:
                    self.heartbeat_deadline=c.clock()+self.settings['heartbeat_timeout_s']
                    c.expires=self.heartbeat_deadline
            return self.status()

    def cancel(self,body=None,reason='operator'):
        with self.controller.lock:
            if body is not None:self._identity(body)
            if self.operation and self.operation['status']=='running':self._finish('cancelled',reason)
            return self.status()

    def _tracking_failure(self, message, index, target, current, delta):
        axis=int(np.flatnonzero(np.abs(delta)>self.max_tracking)[0])
        raise TrackingStop(f'{message}: frame {index+1}/{len(self.targets)}, axis {axis+1}, '
                          f'target {int(target[axis])}, measured {int(current[axis])}, '
                          f'error {int(delta[axis])}, limit {self.max_tracking[axis]:g}')

    def _end_arm_wait(self):
        if self.arm_wait_started is not None:
            self.arm_wait_total+=self.controller.clock()-self.arm_wait_started
            self.arm_wait_started=None
        self.operation.update(waiting_for_arm=False,arm_wait_s=self.arm_wait_total)

    def _wait_for_arm(self,current,target,index):
        c=self.controller;now=c.clock()
        if self.arm_wait_started is None:
            self.arm_wait_started=now
            c.log({'event':'act_arm_wait','operation_id':self.operation['operation_id'],
                'index':index,'target':target.astype(int).tolist(),
                'held_target':c.last_action.astype(int).tolist(),'state':current.astype(int).tolist()})
        elapsed=now-self.arm_wait_started
        total=self.arm_wait_total+elapsed
        if elapsed>=self.arm_pacing['max_wait_s'] or total>=self.arm_pacing['max_total_wait_s']:
            delta=target-current;delta[5]=0
            self._tracking_failure('action chunk arm feedback wait timed out',index,target,current,delta)
        self.operation.update(waiting_for_arm=True,arm_wait_s=total,
            pending_frame=index+1,error_counts=(target-current).tolist())
        # Keep the previous wire target. Never resend, skip, or burst catch-up.
        self.due=now+1/self.settings['fps']
        return self.status()

    def _end_gripper_wait(self):
        if self.wait_started is not None:
            self.wait_total+=self.controller.clock()-self.wait_started
            self.wait_started=None
        self.operation.update(waiting_for_gripper=False, gripper_wait_s=self.wait_total)

    def _final_gripper_confirmed(self, current):
        """Keep strict accuracy separate from bounded near-target settling."""
        c=self.controller;p=ACT_GRIPPER_PACING
        error=abs(self.targets[-1,5]-current[5])
        self.gripper_stable=self.gripper_stable+1 if error<=p['tolerance_counts'] else 0
        if self.gripper_stable>=p['stable_samples']:
            self.operation.update(gripper_reached=True,gripper_settled=False,
                                  gripper_completion='within_strict_tolerance')
            return True
        if error>p['settled_tolerance_counts']:
            self.gripper_settle_samples=[];self.gripper_settle_started=None
            return False
        samples=self.gripper_settle_samples
        samples.append(int(current[5]))
        if max(samples)-min(samples)>p['settled_sample_span_counts']:
            samples[:]=[int(current[5])];self.gripper_settle_started=None
        if self.gripper_settle_started is None:self.gripper_settle_started=c.clock()
        if len(samples)>=p['settled_stable_samples'] and c.clock()-self.gripper_settle_started>=p['settled_min_s']:
            self.operation.update(gripper_reached=False,gripper_settled=True,
                                  gripper_completion='near_target_settled',
                                  gripper_error_counts=float(self.targets[-1,5]-current[5]))
            c.log({'event':'act_gripper_near_target_settled',
                   'operation_id':self.operation['operation_id'],
                   'target':int(self.targets[-1,5]),'measured':int(current[5]),
                   'strict_tolerance_counts':p['tolerance_counts'],
                   'settled_tolerance_counts':p['settled_tolerance_counts'],
                   'gripper_reached':False})
            return True
        return False

    def _wait_for_gripper(self, current, target, reason):
        c=self.controller;now=c.clock();p=ACT_GRIPPER_PACING
        if self.wait_started is None:
            self.wait_started=now
            self.gripper_progress=current[5];self.gripper_progress_at=now
            c.log({'event':'act_gripper_wait','operation_id':self.operation['operation_id'],
                   'reason':reason,'actions_sent':self.operation['actions_sent'],
                   'target':target.astype(int).tolist(),'state':current.astype(int).tolist()})
        # Progress must be toward the pending target, not just encoder jitter.
        if abs(target[5]-current[5])<=abs(target[5]-self.gripper_progress)-6:
            self.gripper_progress=current[5];self.gripper_progress_at=now
        elapsed=self.wait_total+now-self.wait_started
        self.operation.update(waiting_for_gripper=True, gripper_wait_s=elapsed,
                              error_counts=(target-current).tolist())
        if elapsed>=p['max_wait_s']:
            raise SafetyError(f'ACT gripper wait timeout: axis 6, target {int(target[5])}, measured {int(current[5])}; no further targets')
        if now-self.gripper_progress_at>=p['stall_timeout_s']:
            raise SafetyError(f'ACT gripper stalled: axis 6, target {int(target[5])}, measured {int(current[5])}; no further targets')
        self.due=now+1/self.settings['fps']
        return self.status()

    def _tick_binary_close(self,current,received):
        """Hold the arm while closing, then require a measured plateau."""
        c=self.controller;now=c.clock();p=BINARY_CLOSE_WAIT
        elapsed=now-self.close_started
        self.operation.update(waiting_for_gripper_close=True,
            gripper_close_wait_s=self.close_total+elapsed,
            gripper_close_elapsed_s=elapsed,
            gripper_close_measured_count=int(current[5]),
            gripper_close_command_count=int(c.last_action[5]))
        if elapsed>=p['max_wait_s'] or self.close_total+elapsed>=p['max_total_wait_s']:
            raise TrackingStop(f'action chunk gripper closure did not stabilize before timeout: '
                f'measured {int(current[5])}, command {int(c.last_action[5])}, '
                f'elapsed {elapsed:.2f}s/{p["max_wait_s"]:g}s, '
                f'stable samples {len(self.close_samples)}; explicit reset required')
        # Reach the configured close command through bounded increments. The
        # first five command counts remain exactly those of the closing frame.
        if c.last_action[5]!=self.gripper_closed_count:
            target=c.last_action.copy()
            target[5]+=np.clip(self.gripper_closed_count-target[5],-self.max_step[5],self.max_step[5])
            c._bounds(target)
            deadline=min(self.heartbeat_deadline,received+c.config['safety']['max_feedback_s'],
                         self.due+self.settings['max_tick_lateness_s'])
            if c.clock()>=deadline:raise SafetyError('action chunk close write deadline expired')
            c.log({'event':'binary_gripper_close_send_attempt','operation_id':self.operation['operation_id'],
                   'target':target.astype(int).tolist(),'state':current.astype(int).tolist()})
            c.transport.write(position_frames(target,self.settings['speed_field'],self.settings['acceleration_field']),deadline=deadline)
            sent=c.clock();c.last_action=target.copy();c.last_send=sent;c.motion_batches_sent+=1
            self.operation['motion_batches_sent']+=1
            self.operation['gripper_close_motion_batches_sent']+=1
            self.close_command_at=sent;self.close_samples=[];self.close_stable_at=None
            self.operation['gripper_close_command_count']=int(target[5])
            c.log({'event':'binary_gripper_close_wire_written','operation_id':self.operation['operation_id'],
                   'target':target.astype(int).tolist(),'sent_monotonic_s':sent})
        elif now-self.close_command_at>=p['minimum_command_s']:
            value=int(current[5])
            if not self.close_samples or max(self.close_samples+[value])-min(self.close_samples+[value])>p['stable_span_counts']:
                self.close_samples=[value];self.close_stable_at=now
            else:self.close_samples.append(value)
            span=max(self.close_samples)-min(self.close_samples)
            stable_duration=now-self.close_stable_at
            self.operation.update(gripper_close_stable_samples=len(self.close_samples),
                gripper_close_sample_span_counts=span,
                gripper_close_stable_duration_s=stable_duration)
            c.log({'event':'binary_gripper_close_sample','operation_id':self.operation['operation_id'],
                   'measured':value,'command_count':int(c.last_action[5]),'elapsed_s':elapsed,
                   'stable_samples':len(self.close_samples),'sample_span_counts':span,
                   'stable_duration_s':stable_duration})
            if (len(self.close_samples)>=p['stable_samples']
                    and now-self.close_stable_at>=p['stable_min_s']-1e-9):
                self.close_total+=elapsed;self.close_started=None;self.close_confirmed_count+=1
                self.operation.update(waiting_for_gripper_close=False,gripper_close_stable=True,
                    gripper_close_confirmations=self.close_confirmed_count,
                    gripper_close_wait_s=self.close_total,
                    gripper_close_measured_count=value,gripper_reached=None,
                    gripper_completion='closed_feedback_stable')
                c.log({'event':'binary_gripper_close_stable','operation_id':self.operation['operation_id'],
                       'measured':value,'command_count':self.gripper_closed_count,
                       'sample_span_counts':max(self.close_samples)-min(self.close_samples),
                       'stable_duration_s':now-self.close_stable_at,'grasp_confirmed':False})
        # No catch-up burst when the barrier opens.
        self.due=c.clock()+1/self.settings['fps']
        return self.status()

    def tick(self):
        c=self.controller
        with c.lock:
            if not self.operation or self.operation['status']!='running':return self.status()
            try:
                now=c.clock()
                if c.lease!=self.lease or now>=self.heartbeat_deadline:
                    self._finish('cancelled','authorization withdrawn or heartbeat expired');return self.status()
                if now<self.due:return self.status()
                period=1/self.settings['fps'];late=now-self.due
                if late>self.settings['max_tick_lateness_s']:
                    raise SafetyError('action chunk local scheduler stalled; no catch-up burst')
                self.operation['max_lateness_ms']=max(self.operation['max_lateness_ms'],late*1000)
                current,_,_,received=c.read();c._bounds(current)
                index=self.operation['actions_sent']
                self.operation.update(state_counts=current.astype(int).tolist(),elapsed_s=c.clock()-self.started)
                if self.binary_close_wait:
                    delta=current-c.last_action;delta[5]=0
                    if np.any(np.abs(delta)>self.max_tracking):
                        self._tracking_failure('action chunk arm tracking error during closure',index,c.last_action,current,delta)
                    if self.close_started is not None:return self._tick_binary_close(current,received)
                if self.gripper_paced and c.clock()-self.started>=ACT_GRIPPER_PACING['max_chunk_duration_s']:
                    raise SafetyError('ACT gripper paced chunk duration exceeded; no further targets')
                if self.arm_paced and c.clock()-self.started>=(len(self.targets)/self.settings['fps']
                        +self.arm_pacing['max_total_wait_s']+.5
                        +(self.close_total if self.binary_close_wait else 0.)):
                    raise TrackingStop('action chunk arm paced duration exceeded; explicit reset required')
                if index==len(self.targets):
                    if self.binary_close_wait:
                        self.targets[-1,5]=c.last_action[5]
                        self.operation['target_counts']=c.last_action.astype(int).tolist()
                    self.operation['error_counts']=(self.targets[-1]-current).tolist()
                    if self.binary_gripper_active:
                        self.operation.update(gripper_reached=None,
                            gripper_completion=('closed_feedback_stable' if self.binary_close_wait and self.binary_previous_label==1
                                else 'binary_command_written_feedback_not_required'),
                            gripper_command_count=int(self.targets[-1,5]))
                    if self.gripper_paced:
                        delta=c.last_action-current
                        if np.any(np.abs(delta)>self.max_tracking):
                            self._tracking_failure('action chunk measured tracking error exceeds limit',index-1,c.last_action,current,delta)
                        if not self._final_gripper_confirmed(current):
                            return self._wait_for_gripper(current,self.targets[-1],'final gripper feedback')
                    self._finish('succeeded');return self.status()
                target=self.targets[index]
                if self.binary_close_wait:
                    target=target.copy()
                    endpoint=self.gripper_closed_count if self.binary_labels[index] else self.gripper_open_count
                    target[5]=c.last_action[5]+np.clip(endpoint-c.last_action[5],-self.max_step[5],self.max_step[5])
                    self.targets[index]=target
                    self.operation['target_counts']=self.targets[-1].astype(int).tolist()
                if index==0 and c.clock()>=self.input_deadline:
                    raise SafetyError('action chunk input expired before first write')
                tracking_delta=current-c.last_action
                if self.binary_gripper_active:tracking_delta[5]=0
                if np.any(np.abs(tracking_delta)>self.max_tracking):
                    self._tracking_failure('action chunk measured tracking error exceeds limit',index,c.last_action,current,tracking_delta)
                delta=target-current
                outside=np.abs(delta)>self.max_tracking
                if self.binary_gripper_active:outside[5]=False
                if np.any(outside):
                    if self.arm_paced and index>0 and np.any(outside[:5]):
                        return self._wait_for_arm(current,target,index)
                    if self.gripper_paced and index>0 and outside[5] and not np.any(outside[:5]):
                        return self._wait_for_gripper(current,target,'next gripper target exceeds tracking distance')
                    self._tracking_failure('action chunk target too far from measured feedback',index,target,current,delta)
                if self.arm_paced:
                    self._end_arm_wait()
                if self.gripper_paced:
                    self._end_gripper_wait()
                deadline=min(self.heartbeat_deadline,received+c.config['safety']['max_feedback_s'],
                    self.due+self.settings['max_tick_lateness_s'])
                if index==0:deadline=min(deadline,self.input_deadline)
                if c.clock()>=deadline:raise SafetyError('action chunk write deadline expired')
                c.log({'event':'action_chunk_send_attempt','operation_id':self.operation['operation_id'],
                       'index':index,'target':target.astype(int).tolist(),'state':current.astype(int).tolist()})
                payload=position_frames(target,self.settings['speed_field'],self.settings['acceleration_field'])
                c.transport.write(payload,deadline=deadline)
                sent=c.clock();self.last_sent=sent
                c.last_action,c.last_send=target.copy(),sent;c.motion_batches_sent+=1
                self.operation['actions_sent']+=1;self.operation['motion_batches_sent']+=1
                c.log({'event':'action_chunk_wire_written','operation_id':self.operation['operation_id'],
                       'index':index,'target':target.astype(int).tolist(),'controller_acknowledged':False,
                       'sent_monotonic_s':sent})
                if self.binary_close_wait:
                    label=self.binary_labels[index]
                    if label==1 and self.binary_previous_label!=1:
                        self.close_started=sent;self.close_command_at=sent
                        self.close_samples=[];self.close_stable_at=None
                        self.operation.update(waiting_for_gripper_close=True,gripper_close_stable=False,
                            gripper_close_elapsed_s=0.,gripper_close_measured_count=int(current[5]),
                            gripper_close_command_count=int(target[5]),gripper_close_stable_samples=0,
                            gripper_close_sample_span_counts=0,gripper_close_stable_duration_s=0.)
                        c.log({'event':'binary_gripper_close_wait','operation_id':self.operation['operation_id'],
                               'frame':index+1,'held_arm_counts':target[:5].astype(int).tolist()})
                    self.binary_previous_label=label
                # No catch-up bursts if feedback/OS scheduling took too long.
                self.due=max(self.due+period,sent+period*.8)
            except TrackingStop as exc:
                reason=type(exc).__name__+': '+str(exc)
                c.reset_required=True
                c.last_tracking_stop={'operation_id':self.operation['operation_id'],
                    'reason':reason,'actions_sent':self.operation['actions_sent'],
                    'local_monotonic_s':c.clock()}
                self._finish('failed',reason)
            except BaseException as exc:
                c.fault=type(exc).__name__+': '+str(exc);self._finish('failed',c.fault)
                if not isinstance(exc,Exception):raise
            return self.status()

    def _run(self,rid,stop):
        while not stop.wait(max(0,self.due-self.controller.clock())):
            with self.controller.lock:
                if self.operation['operation_id']!=rid or self.operation['status']!='running':return
                self.tick()

    def close(self):
        self.cancel(reason='service stopping')
        if self.thread is not None:self.thread.join(timeout=2)
