"""Dataset first-frame extraction and bounded, feedback-driven initialization.

This is a manual positioning path, independent of policy inference timing.
It never changes validation flags, arm ownership, torque or firmware.
"""
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from .config import vector
from .hardware import act_modules

DEFAULT_DATASET = Path(__file__).resolve().parents[3] / 'remote_control/data/shoes-rack-aurora-dual-5hz-v001'


def dataset_target(dataset=DEFAULT_DATASET, episode_index=0):
    import pyarrow.parquet as pq
    dataset = Path(dataset).expanduser().resolve()
    info = json.loads((dataset / 'meta/info.json').read_text())
    names = [f'servo_{i}_count' for i in range(1, 7)]
    if info['features']['observation.state'].get('names') != names:
        raise ValueError('dataset state is not six servo counts in controller order')
    relative = info['data_path'].format(episode_chunk=episode_index // info['chunks_size'], episode_index=episode_index)
    source = (dataset / relative).resolve()
    if dataset not in source.parents:
        raise ValueError('dataset data_path escapes dataset root')
    first = next(pq.ParquetFile(source).iter_batches(batch_size=1,
        columns=['observation.state', 'episode_index', 'frame_index', 'timestamp'])).to_pylist()[0]
    if first['episode_index'] != episode_index or first['frame_index'] != 0:
        raise ValueError('first parquet record is not requested episode frame zero')
    target = vector(first['observation.state'], 'first-frame measured state')
    if np.any(target != np.rint(target)) or np.any(target < 0) or np.any(target > 4096):
        raise ValueError('first-frame state is not raw integer servo counts')
    return {'schema_version': 1, 'dataset': str(dataset), 'source_parquet': relative,
            'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'episode_index': episode_index, 'frame_index': 0, 'timestamp': first['timestamp'],
            'state_key': 'observation.state', 'control_mode': 'servo_counts',
            'names': names, 'target_counts': target.astype(int).tolist()}


def load_target(path):
    result = json.loads(Path(path).read_text())
    if result.get('schema_version') == 1 and result.get('source'):
        act_modules({})
        from nexarm_act.factory_reset import load_initial_pose
        return load_initial_pose(path)[0]
    if (result.get('control_mode') != 'servo_counts' or result.get('state_key') != 'observation.state'
            or result.get('names') != [f'servo_{i}_count' for i in range(1, 7)]
            or type(result.get('episode_index')) is not int or result['episode_index'] < 0
            or result.get('frame_index') != 0):
        raise ValueError('initial pose must be a dataset frame-zero measured count state')
    target = vector(result['target_counts'], 'initial target')
    if np.any(target != np.rint(target)) or np.any(target < 0) or np.any(target > 4096):
        raise ValueError('initial target must contain six integer servo counts')
    return result


def require_service_ready(health):
    """Explain actual device faults without clearing them or retrying motion."""
    if health.get('fault'):
        detail = ['local hardware service fault latched: ' + str(health['fault'])]
        detail.append('service_revision=' + str(health.get('service_revision', 'unknown')))
        operation = health.get('pi_chunk_status') or {}
        if operation.get('status') == 'failed':
            detail.append(f"last_chunk={operation['status']}, written={operation.get('actions_sent', '?')}/{operation.get('actions_total', '?')}")
        detail.append('本次未发送新目标；确认现场状态后重启本地部署服务，保留原启动参数再运行。不会自动重试失败动作。')
        raise RuntimeError('；'.join(detail))
    missing = [key + '=' + repr(health.get(key))
               for key, expected in (('ok', True), ('hardware_connected', True), ('simulation_only', False))
               if health.get(key) is not expected]
    if missing:
        raise RuntimeError('local hardware service is not ready: ' + ', '.join(missing)
                           + '; 检查设备服务、相机和 USB 连接。')


def preflight(health, target, *, allow_reset_io=False):
    """No motion request is sent when local commissioning gates are missing."""
    target = vector(target, 'initial target')
    require_service_ready(health)
    for key in ('local_motion_enabled', 'leader_off_declared'):
        if health.get(key) is not True:
            raise RuntimeError(f'local service requires {key}=true; restart locally with --enable-motion --leader-off')
    full_validation = (health.get('safety', {}).get('validated_on_hardware') is True
                       and bool(health.get('calibration_id')))
    scoped_reset = (allow_reset_io and health.get('initial_pose')
                    and (health.get('reset_io_qualified') is True
                         or health.get('commissioning_skipped') is True))
    if not full_validation and not scoped_reset:
        raise RuntimeError('local hardware limits are not validated; do not change validation flags merely to suppress this check')
    low, high = [vector(health['safety'][key], key) for key in ('lower', 'upper')]
    if np.any(target < low) or np.any(target > high):
        raise ValueError('dataset target exceeds configured hardware limits')


def move_controller(controller, target, *, timeout_s=30.0, period_s=.1,
                    tolerance_counts=6.0, stop_requested=lambda: False, clock=time.monotonic, sleep=time.sleep):
    """Slow incremental positioning using the existing local serial transport.

    Holds the same controller lock as policy requests. Small steps are derived
    from the configured max_step and velocity limits; tracking/freshness/bounds
    checks remain active. No inference or 30-Hz cycle check applies here.
    """
    for value in (timeout_s, period_s, tolerance_counts):
        if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
            raise ValueError('initialization timing/tolerance must be positive and finite')
    if timeout_s > 60 or not .05 <= period_s <= .2 or tolerance_counts > 10:
        raise ValueError('initialization requires timeout <=60s, period 50..200ms, tolerance <=10 counts')
    target = vector(target, 'initial target')
    if np.any(target != np.rint(target)):
        raise ValueError('initial target must use integer counts')
    with controller.lock:
        preflight({'ok': True, 'hardware_connected': True, 'simulation_only': False,
            'fault': controller.fault, 'local_motion_enabled': controller.allow_motion,
            'leader_off_declared': controller.leader_off, 'calibration_id': controller.config.get('calibration_id'),
            'safety': controller.config['safety']}, target)
        if controller.lease is not None:
            raise RuntimeError('policy controller is armed; initialization requires it to be disarmed')
        controller._bounds(target)
        limits = controller.limits
        step = np.minimum(limits['max_step'], limits['max_velocity_counts_s'] * period_s)
        step = np.floor(step)
        if np.any(step < 1):
            raise ValueError('configured velocity/step does not allow a one-count initialization step')
        start, batches, stable, previous = clock(), 0, 0, None
        controller.log({'event': 'initialize_start', 'target_counts': target.tolist()}, durable=True)
        try:
            while clock() - start < timeout_s:
                if stop_requested():
                    raise InterruptedError('initial positioning interrupted; no further target sent')
                state, _, _, _ = controller.read()
                controller._bounds(state)
                if previous is not None and np.any(np.abs(state - previous) > limits['max_tracking_error']):
                    raise RuntimeError('initialization tracking error exceeded configured limit')
                delta = target - state
                if np.all(np.abs(delta) <= tolerance_counts):
                    stable += 1
                    if stable >= 3:
                        result = {'ok': True, 'target_counts': target.astype(int).tolist(),
                                  'measured_counts': state.astype(int).tolist(), 'motion_batches_sent': batches,
                                  'elapsed_s': clock() - start, 'within_tolerance': True}
                        controller.log({'event': 'initialize_complete', **result}, durable=True)
                        return result
                    sleep(period_s)
                    continue
                stable = 0
                # Preserve joint-space direction; avoid independently driving
                # near joints to completion while distant joints lag behind.
                fraction = min(1., float(np.min(step[np.abs(delta) > 0] / np.abs(delta[np.abs(delta) > 0]))))
                command = np.rint(state + delta * fraction)
                controller._bounds(command)
                from nexarm_act.factory_control import position_frames
                payload = position_frames(command, controller.config['robot']['speed_field'],
                                           controller.config['robot']['acceleration_field'])
                controller.log({'event': 'initialize_send_attempt', 'target': command.astype(int).tolist(),
                                'state': state.tolist()}, durable=True)
                if stop_requested() or clock() - start >= timeout_s:
                    raise InterruptedError('initial positioning stopped before write')
                controller.transport.write(payload, deadline=clock() + controller.config['safety']['max_feedback_s'])
                controller.motion_batches_sent += 1
                batches += 1
                previous = command
                sleep(period_s)
            raise TimeoutError('initial positioning did not reach target before deadline')
        except BaseException as exc:
            controller.fault = f'{type(exc).__name__}: {exc}'
            controller.log({'event': 'initialize_failed', 'error': controller.fault,
                            'motion_batches_sent': batches}, durable=True)
            raise


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=Path, default=Path(__file__).resolve().parents[3] / 'local_control/configs/initial_pose.rack-aurora.episode19.json')
    parser.add_argument('--base-url', default='http://127.0.0.1:18769')
    parser.add_argument('--token-file', default=str(Path(__file__).resolve().parents[3] / '.secrets/arm.token'))
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    act_modules({})
    from nexarm_act.remote_wire import request, token_file
    target = load_target(args.target)
    token = token_file(args.token_file)
    health = request(args.base_url, token, '/v1/deploy/health', timeout=3)
    result = {'target': target, 'health': health, 'motion_commands_sent': 0}
    if args.execute:
        preflight(health, target['target_counts'], allow_reset_io=bool(health.get('initial_pose')))
        if health.get('initial_pose'):
            # Prefer the existing device-timed reset worker, including its
            # heartbeat/cancel semantics and source-pose digest verification.
            from nexarm_act.run_factory_act import DeployClient, return_to_initial_pose
            from nexarm_act.factory_reset import load_initial_pose
            from contextlib import ExitStack
            import signal
            import threading
            camera = health['camera']
            client_config={'base_url': args.base_url, 'token_file': args.token_file,
                'timeout_s': 3, 'max_round_trip_s': .5, 'fps': health['fps'],
                'camera_serial': camera['serial'], 'camera_mount': camera['mount']}
            if health.get('cameras'):
                client_config['cameras']={name:{'serial':c['serial'],'mount':c['mount']}
                                          for name,c in health['cameras'].items()}
                client_config['max_pair_skew_s']=.03
            client = DeployClient(client_config)
            pose_path = (args.target if target.get('source') else
                         Path(__file__).resolve().parents[3] / 'local_control/configs/initial_pose.episode0.json')
            pose, digest = load_initial_pose(pose_path)
            if pose['target_counts'] != target['target_counts']:
                raise ValueError('ACT initial-pose counts differ from requested dataset target')
            stopped = threading.Event()
            class Keys:
                def poll(self):
                    return ['q'] if stopped.is_set() else []
            with ExitStack() as stack:
                stack.callback(client.close)
                client.connect()
                # Never overwrite the initialization audit trail.
                from datetime import datetime, timezone
                from uuid import uuid4
                path = Path('runs') / ('initialize-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid4().hex[:8] + '.jsonl')
                path.parent.mkdir(parents=True, exist_ok=True)
                log = stack.enter_context(path.open('x', encoding='utf-8'))
                previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
                for sig, handler in previous.items():
                    stack.callback(signal.signal, sig, handler)
                    signal.signal(sig, lambda *_: stopped.set())
                reached = return_to_initial_pose(client, pose, digest, Keys(), log)
                print(json.dumps({'ok': reached, 'target_counts': target['target_counts'],
                                  'device_result': client.last_reset_result, 'log': str(path)}, ensure_ascii=False, indent=2))
                return 0 if reached else 130 if stopped.is_set() else 1
        if health.get('pi05_initialization_supported') is not True:
            raise RuntimeError('current local service has no initialization endpoint; start nexarm_pi05.local_service on the device computer')
        from uuid import uuid4
        # Exactly one request, never retry an uncertain physical operation.
        result = request(args.base_url, token, '/v1/pi05/initialize', timeout=40,
                         body={'request_id': uuid4().hex, 'service_epoch': health['service_epoch'],
                               'target_counts': target['target_counts']})
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError) as exc:
        import sys
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        raise SystemExit(1)
