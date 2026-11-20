"""Receding-horizon inference, observation expiry and guarded execution."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import time
import numpy as np
from .config import integer, require_execution, validate
from .contract import Contract
from .hardware import CameraRig, build_arm, build_executor, observe
from .policy import MockPolicy, WebsocketPolicy

def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)

def log_event(handle, event, *, durable=True):
    handle.write(json.dumps(event, ensure_ascii=False, default=json_value, allow_nan=False) + chr(10))
    handle.flush()
    if durable:
        os.fsync(handle.fileno())

def run(config, prompt, steps, log_path, *, execute=False, arm=None, cameras=None, policy=None,
        clock=time.monotonic, sleep=time.sleep, stop_requested=lambda: False):
    """steps counts commands/proposals. Shadow never takes auto ownership or sends motion."""
    cfg = validate(config)
    integer(steps, 'steps', 1, 1000000000)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('task prompt cannot be empty')
    if execute:
        require_execution(cfg)
        if cfg['robot']['backend'] == 'factory_deploy':
            if arm is not None or cameras is not None:
                raise ValueError('factory_deploy execution owns paired device observations')
            if cfg['control'].get('execution_mode')=='action_chunk':
                from .chunk_control import run as deploy_run
            else:
                from .deploy import run as deploy_run
            return deploy_run(cfg, prompt, steps, log_path, policy=policy,
                              clock=clock, sleep=sleep, stop_requested=stop_requested)
    contract = Contract(cfg)
    arm = arm if arm is not None else build_arm(cfg)
    cameras = cameras if cameras is not None else (arm if getattr(arm, 'paired_observations', False) else CameraRig(cfg))
    policy = policy if policy is not None else (MockPolicy(cfg) if cfg['model']['backend'] == 'mock' else WebsocketPolicy(cfg['model']))
    executor = build_executor(cfg, arm, execute)
    output = Path(log_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    control, count, motion_count, inference_count = cfg['control'], 0, 0, 0
    with output.open('x', encoding='utf-8') as handle, ExitStack() as stack:
        log_event(handle, {'event': 'session', 'mode': 'execute' if execute else 'shadow',
                          'simulation_only': cfg['robot']['backend'] == 'mock', 'prompt': prompt, 'config': cfg})
        try:
            stack.callback(arm.close)
            stack.callback(cameras.close)
            stack.callback(policy.close)
            policy.connect()
            contract.check_metadata(policy.metadata, execute=execute)
            if execute and not arm.is_mock and policy.metadata.get('simulation_only') is True:
                raise ValueError('simulation-only policy cannot control real hardware')
            log_event(handle, {'event': 'server', 'metadata': policy.metadata})
            arm.connect()
            cameras.start()
            next_action_at = None
            while count < steps and not stop_requested():
                obs = observe(cfg, arm, cameras, clock)
                if stop_requested():
                    break
                if execute and not arm.is_mock and getattr(cameras, 'simulation_only', False):
                    raise ValueError('simulation-only camera service cannot control real hardware')
                payload = contract.observation(obs.state, obs.frames, prompt)
                start = clock()
                if start - obs.oldest_monotonic_s > control['max_observation_age_s']:
                    raise RuntimeError('observation expired before inference')
                response = policy.infer(payload)
                end = clock()
                inference_count += 1
                actions = contract.actions(response, obs.state)
                horizon = min(control['execute_horizon'], len(actions), steps - count)
                log_event(handle, {'event': 'inference', 'inference': inference_count,
                    'state': obs.state, 'raw_servo_counts': obs.raw_servo_counts,
                    'frame_numbers': {name: getattr(frame, 'frame_number', None) for name, frame in obs.frames.items()},
                    'observation_monotonic_s': obs.oldest_monotonic_s, 'inference_s': end - start,
                    'action_chunk': actions, 'server_timing': response.get('server_timing', {})})
                if execute and end - start > control['max_inference_s']:
                    raise RuntimeError('inference exceeded max_inference_s; no new command sent')
                for index, action in enumerate(actions[:horizon]):
                    if stop_requested():
                        break
                    if next_action_at is not None:
                        sleep(max(0.0, next_action_at - clock()))
                    if stop_requested():
                        break
                    tick = clock()
                    next_action_at = tick + 1.0 / control['fps']
                    deadline = obs.oldest_monotonic_s + control['max_observation_age_s']
                    if execute and tick > deadline:
                        raise RuntimeError('action chunk observation expired; no new command sent')
                    entry = {'event': 'action', 'step': count, 'chunk_index': index,
                             'proposed_action': action, 'sent_action': None, 'monotonic_s': tick}
                    if execute:
                        if cfg['robot']['backend'] == 'espnow_serial' and count == 0:
                            arm.take_control('auto', limits=executor.limits)
                        prepared = executor.prepare(action)
                        if stop_requested():
                            break
                        log_event(handle, dict(entry, event='send_attempt', prepared_action=prepared, send_outcome='unknown'))
                        if stop_requested():
                            log_event(handle, dict(entry, event='send_cancelled', send_outcome='not_sent'))
                            break
                        sent = executor.execute(prepared, duration_ms=control['duration_ms'], deadline_monotonic_s=deadline)
                        motion_count += 1
                        entry.update(sent_action=sent, transport_ack=getattr(arm, 'last_ack', None))
                    elif executor is not None:
                        try:
                            entry['guarded_action'] = executor.prepare(action)
                        except Exception as exc:
                            entry['guard_rejection'] = f'{type(exc).__name__}: {exc}'
                    else:
                        entry['guard_status'] = 'not_configured_shadow_only'
                    log_event(handle, entry)
                    count += 1
                    # Observation and inference for the next cycle may run
                    # during the period; the next send waits on next_action_at.
            result = {'steps': count, 'inferences': inference_count, 'motion_commands_sent': motion_count,
                      'mode': 'execute' if execute else 'shadow', 'log': str(output), 'interrupted': bool(stop_requested())}
            log_event(handle, {'event': 'completed', **result})
            return result
        except BaseException as exc:
            log_event(handle, {'event': 'error', 'error': f'{type(exc).__name__}: {exc}',
                              'motion_commands_sent': motion_count, 'completed_steps': count})
            raise
