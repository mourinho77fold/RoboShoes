"""Explicit slow pi trial: one predicted absolute target, then real feedback."""
from __future__ import annotations

import copy
import numpy as np

from .factory_reset import InitialPoseReturn
from .hardware import SafetyError, vector6


class PolicyStepExecutor(InitialPoseReturn):
    def __init__(self,controller,pose,digest,*,enabled=False):
        configured=copy.deepcopy(pose)
        configured['reset'].update(strategy='segmented',control_hz=10,
            segment_counts=[100]*6,max_velocity_counts_s=[50]*6,speed_field=50,
            acceleration_field=5,timeout_s=15)
        super().__init__(controller,configured,digest)
        self.enabled=enabled
        self.scope='policy_step'
        self.force_first_write=True
        self.observation_age_s=2.

    def info(self):
        return {'enabled':self.enabled,'mode':'predict_then_move_then_observe',
            'max_step_counts':self.segment.astype(int).tolist(),
            'tolerance_counts':self.tolerance.tolist(),'speed_field':50,
            'acceleration_field':5,'max_observation_age_s':self.observation_age_s,
            'heartbeat_timeout_s':self.settings['heartbeat_timeout_s'],
            'timeout_s':self.settings['timeout_s'],
            'training_fps':30,'executes_chunk_index':0}

    def start(self,body,*,launch_worker=True):
        c=self.controller
        with c.lock:
            if not self.enabled:raise SafetyError('restart local service with --enable-pi-step')
            if c.reset_active or (self.operation and self.operation['status']=='running'):
                raise SafetyError('another positioning operation is already running')
            if body.get('service_epoch')!=c.epoch:raise SafetyError('pi step service identity mismatch')
            snapshot=next((s for s in c.snapshots if s[0]==body.get('observation_token')),None)
            if snapshot is None:raise SafetyError('pi step observation missing or consumed')
            # These are exclusively device monotonic timestamps.
            deadline=min(snapshot[2],snapshot[3])+self.observation_age_s
            if c.clock()>=deadline:raise SafetyError('pi step inference observation expired')
            action=vector6(body.get('action'),'pi absolute target')
            c._bounds(action);target=np.rint(action);c._bounds(target)
            if np.any(np.abs(target-snapshot[4])>self.segment):
                raise SafetyError('pi target exceeds 100-count step from inference state')
            current,_,_,_=c.read();c._bounds(current)
            if np.any(np.abs(current-snapshot[4])>10):
                raise SafetyError('robot moved while pi was inferring')
            if np.any(np.abs(target-current)>self.segment):
                raise SafetyError('pi target exceeds 100-count step from fresh feedback')
            if c.clock()>=deadline:raise SafetyError('pi observation expired during feedback')
            self.target=target;self.pose['target_counts']=target.astype(int).tolist()
            self.pose['pose_id']='pi-step-'+body['request_id']
            self.digest=body['request_id']
            translated={**body,'pose_id':self.pose['pose_id'],'pose_sha256':self.digest}
            result=super().start(translated,launch_worker=False)
            self.input_deadline=deadline
            c.log({'event':'pi_step_accepted','operation_id':body['request_id'],
                   'requested_action':action.tolist(),'wire_target':target.astype(int).tolist(),
                   'inference_state':np.asarray(snapshot[4]).tolist(),'mode':'slow_pi_trial'},durable=True)
            # The actual write rechecks the inference deadline after its audit.
            if launch_worker:
                import threading
                self.thread=threading.Thread(target=self._run,args=(body['request_id'],self.stop_event),daemon=True)
                self.thread.start()
            return result
