"""pi0.5 execution through the existing authenticated ACT deploy controller.

The device owns commissioning flags and limits. This client never changes
them, retries motion, changes model timing, clips or interpolates actions.
"""
from contextlib import ExitStack
from pathlib import Path
import time
import numpy as np

from .config import vector
from .contract import Contract
from .hardware import act_modules
from .policy import WebsocketPolicy


def execution_limits(health):
    failures = []
    for key in ('local_motion_enabled', 'leader_off_declared'):
        if health.get(key) is not True:
            failures.append(key + '=false')
    safety = health.get('safety') or {}
    if safety.get('validated_on_hardware') is not True:
        failures.append('validated_on_hardware=false')
    if not health.get('calibration_id'):
        failures.append('calibration_id missing')
    if health.get('armed') or (health.get('reset_status') or {}).get('status') == 'running':
        failures.append('another device operation is active')
    if failures:
        raise RuntimeError('device execution unavailable: ' + '; '.join(failures)
                           + '. Device startup/configuration must be updated locally.')
    limits = {key: vector(safety.get(key), 'device.' + key)
              for key in ('lower', 'upper', 'max_step', 'max_tracking_error')}
    if (np.any(limits['lower'] >= limits['upper']) or np.any(limits['max_step'] <= 0)
            or np.any(limits['max_tracking_error'] <= 0)):
        raise ValueError('invalid device execution limits')
    for key in ('max_observation_age_s', 'max_cycle_s', 'lease_s', 'max_pair_skew_s'):
        value = safety.get(key)
        if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
            raise ValueError('invalid device.' + key)
        limits[key] = value
    return limits


def check_action(action, state, limits):
    action, state = vector(action, 'pi action'), vector(state, 'measured counts')
    target = np.rint(action)
    for value in (action, target, state):
        if np.any(value < limits['lower']) or np.any(value > limits['upper']):
            raise RuntimeError('pi action or measured state exceeds device count bounds')
    if np.any(np.abs(target - state) > limits['max_step']):
        raise RuntimeError('pi action exceeds device max_step from measured counts; '
                           'initialize the arm before policy execution')
    return target


def run(config, prompt, steps, log_path, *, stop_requested=lambda: False,
        client=None, policy=None, clock=time.monotonic, sleep=time.sleep):
    from .pipeline import log_event
    act_modules(config)
    from nexarm_act.run_factory_act import DeployClient
    camera, robot, control = config['cameras'][0], config['robot'], config['control']
    client = client or DeployClient({
        'base_url': robot['base_url'], 'token_file': robot['token_file'],
        'fps': camera['fps'], 'camera_serial': camera['serial'], 'camera_mount': camera['mount'],
        'timeout_s': robot['timeout_s'], 'max_round_trip_s': robot['max_round_trip_s']})
    policy = policy or WebsocketPolicy(config['model'])
    contract = Contract(config)
    output = Path(log_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    count, inferences, pending, attempts = 0, 0, False, 0
    with output.open('x', encoding='utf-8') as log, ExitStack() as stack:
        stack.callback(client.close)
        stack.callback(policy.close)
        log_event(log, {'event': 'session', 'mode': 'execute', 'prompt': prompt, 'config': config})
        try:
            health = client.connect()
            log_event(log, {'event': 'device', 'health': health})
            limits = execution_limits(health)
            policy.connect()
            contract.check_metadata(policy.metadata, execute=True)
            if policy.metadata.get('simulation_only') is True:
                raise RuntimeError('simulation-only policy cannot control real hardware')
            log_event(log, {'event': 'server', 'metadata': policy.metadata})
            # Warm up/measure BEFORE acquiring a lease. The observation used
            # for inference remains subject to the device age bound.
            next_at, last_sent, previous = None, None, None
            while count < steps and not stop_requested():
                requested = clock()
                image, state, meta, _ = client.observe()
                from types import SimpleNamespace
                frames = {camera['name']: SimpleNamespace(image=image)}
                started = clock()
                response = policy.infer(contract.observation(state, frames, prompt))
                finished = clock()
                inferences += 1
                actions = contract.actions(response, state)
                log_event(log, {'event': 'inference', 'inference': inferences, 'state': state,
                               'action_chunk': actions, 'inference_s': finished - started,
                               'server_timing': response.get('server_timing', {})})
                if stop_requested():
                    break
                deadline = requested + min(control['max_observation_age_s'], limits['max_observation_age_s'])
                if finished > deadline or finished - started > control['max_inference_s']:
                    raise RuntimeError('pi inference exceeds device observation-age budget; no action from this chunk sent')
                if last_sent is not None and finished - last_sent > limits['max_cycle_s']:
                    raise RuntimeError('pi inference exceeds device control-cycle budget; no new action sent')
                horizon = min(control['execute_horizon'], len(actions), steps - count)
                for index, action in enumerate(actions[:horizon]):
                    if stop_requested():
                        break
                    if next_at is not None:
                        sleep(max(0., next_at - clock()))
                    if stop_requested():
                        break
                    # Validate against the original measured state before
                    # requesting ownership. arm() clears old snapshot tokens.
                    if not pending:
                        check_action(action, state, limits)
                    if clock() > deadline:
                        raise RuntimeError('policy observation expired before motion ownership')
                    if not pending:
                        pending = True  # revoke even if the arm reply is lost
                        client.arm()
                    _, current, command_meta, _ = client.observe()
                    skew = abs(command_meta['camera_receive_monotonic_s'] - command_meta['state_receive_monotonic_s'])
                    if skew > limits['max_pair_skew_s']:
                        raise RuntimeError('device image/feedback pairing exceeds execution limit')
                    target = check_action(action, current, limits)
                    if previous is not None:
                        if np.any(np.abs(current - previous) > limits['max_tracking_error']):
                            raise RuntimeError('device tracking error exceeds execution limit')
                        if np.any(np.abs(target - previous) > limits['max_step']):
                            raise RuntimeError('pi action exceeds step from previous command')
                    if stop_requested():
                        break
                    if clock() > deadline or (last_sent is not None and clock() - last_sent > limits['max_cycle_s']):
                        raise RuntimeError('execution deadline expired before command; no new action sent')
                    log_event(log, {'event': 'send_attempt', 'step': count, 'chunk_index': index,
                                    'prepared_action': target, 'send_outcome': 'unknown'})
                    if stop_requested():
                        break
                    if clock() > deadline or (last_sent is not None and clock() - last_sent > limits['max_cycle_s']):
                        raise RuntimeError('execution deadline expired while recording command; no new action sent')
                    attempts += 1
                    acknowledgement = client.send(action, command_meta)
                    last_sent, previous = clock(), target.copy()
                    next_at = last_sent + 1 / control['fps']
                    count += 1
                    log_event(log, {'event': 'action', 'step': count - 1, 'sent_action': target,
                                    'transport_ack': acknowledgement})
            result = {'mode': 'execute', 'steps': count, 'inferences': inferences,
                      'motion_commands_sent': count, 'interrupted': bool(stop_requested()), 'log': str(output)}
            log_event(log, {'event': 'completed', **result})
            return result
        except BaseException as exc:
            log_event(log, {'event': 'error', 'error': f'{type(exc).__name__}: {exc}',
                            'motion_commands_sent': count, 'send_attempts': attempts,
                            'unconfirmed_send': attempts > count})
            raise
        finally:
            if pending:
                try:
                    result = client.disarm()
                    log_event(log, {'event': 'disarm', 'result': result})
                except Exception as exc:
                    log_event(log, {'event': 'disarm_failed', 'error': type(exc).__name__})
                    raise RuntimeError('device disarm was not confirmed; review device state') from exc
