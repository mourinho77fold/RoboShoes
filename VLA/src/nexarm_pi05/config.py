"""Strict configuration and explicit policy/robot unit contracts."""
import copy
import json
import math
from pathlib import Path
import numpy as np


def number(value, name, high=None):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0 or (high is not None and value > high):
        raise ValueError(f'{name} must be a finite positive number <= {high or "infinity"}')
    return float(value)


def integer(value, name, low=1, high=65535):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{name} must be an integer in [{low}, {high}]')
    return value


def vector(value, name, size=6):
    array = np.asarray(value)
    if array.dtype.kind not in 'iuf' or array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f'{name} must contain {size} finite numbers')
    return array.astype(np.float64)


def path(value, name):
    if not isinstance(value, list) or not value or any(not isinstance(x, str) or not x for x in value):
        raise ValueError(f'{name} must be a nonempty list of dictionary keys')
    return tuple(value)


def load_config(filename):
    def reject(value):
        raise ValueError(f'nonfinite JSON value: {value}')
    with Path(filename).open(encoding='utf-8') as handle:
        cfg = validate(json.load(handle, parse_constant=reject))
    if cfg.get('initial_pose_file'):
        cfg['initial_pose_path'] = str((Path(filename).resolve().parent / cfg['initial_pose_file']).resolve())
    return cfg


def validate(config):
    cfg = copy.deepcopy(config)
    if cfg.get('control_mode') not in ('cartesian_pose', 'servo_counts'):
        raise ValueError('control_mode must be cartesian_pose or servo_counts')
    robot = cfg['robot']
    if robot.get('backend') not in ('mock', 'serial', 'remote', 'espnow_serial', 'factory_remote', 'factory_deploy'):
        raise ValueError('unknown robot.backend')
    if robot['backend'] in ('espnow_serial', 'factory_remote', 'factory_deploy') and cfg['control_mode'] != 'servo_counts':
        raise ValueError('count backend requires servo_counts')
    if robot['backend'] in ('factory_remote', 'factory_deploy'):
        if not isinstance(robot.get('token_file'), str) or not robot['token_file']:
            raise ValueError('factory observation/deploy backend requires token_file')
        if not str(robot.get('base_url', '')).startswith('http://'):
            raise ValueError('factory observation/deploy backend requires loopback HTTP base_url')
        number(robot['max_round_trip_s'], 'robot.max_round_trip_s')
        number(robot['max_pair_skew_s'], 'robot.max_pair_skew_s')
    if robot['backend'] in ('serial', 'remote') and cfg['control_mode'] != 'cartesian_pose':
        raise ValueError('original SDK motion uses Cartesian poses; raw counts require espnow_serial firmware')
    if robot['backend'] in ('serial', 'espnow_serial') and (not isinstance(robot.get('port'), str) or not robot['port']):
        raise ValueError('explicit robot.port required')
    if robot['backend'] == 'remote' and not str(robot.get('base_url', '')).startswith(('http://', 'https://')):
        raise ValueError('remote robot requires HTTP(S) base_url')
    number(robot.get('timeout_s', 1), 'robot.timeout_s')
    if robot['backend'] == 'mock':
        vector(robot['initial_state'], 'robot.initial_state')
    model = cfg['model']
    if type(model.get('contract_confirmed')) is not bool:
        raise ValueError('model.contract_confirmed must be boolean')
    if model.get('backend') not in ('websocket', 'mock'):
        raise ValueError('model.backend must be websocket or mock')
    integer(model.get('port', 8000), 'model.port')
    number(model['timeout_s'], 'model.timeout_s')
    integer(model.get('max_message_bytes', 67108864), 'max_message_bytes', 1024, 268435456)
    contract = cfg['contract']
    paths = [path(contract['state_path'], 'state_path'), path(contract['prompt_path'], 'prompt_path')]
    path(contract['action_path'], 'action_path')
    indices = contract['state_indices']
    if not isinstance(indices, list) or len(indices) != 6 or any(type(x) is not int for x in indices) or sorted(indices) != list(range(6)):
        raise ValueError('state_indices must be a permutation of 0..5')
    dim = integer(contract['action_dim'], 'action_dim', 6, 256)
    indices = contract['action_indices']
    if not isinstance(indices, list) or len(indices) != 6 or any(type(x) is not int or not 0 <= x < dim for x in indices) or len(set(indices)) != 6:
        raise ValueError('action_indices must select six distinct indices within action_dim')
    for key in ('state_scale', 'state_offset', 'action_scale', 'action_offset'):
        values = vector(contract[key], key)
        if key.endswith('scale') and np.any(values == 0):
            raise ValueError(f'{key} cannot contain zero')
    if contract['action_mode'] not in ('absolute', 'delta'):
        raise ValueError('action_mode must be absolute or delta')
    if contract.get('delta_reference', 'observation') not in ('observation', 'previous_target'):
        raise ValueError('delta_reference must be observation or previous_target')
    cameras = cfg['cameras']
    if not isinstance(cameras, list) or not cameras:
        raise ValueError('at least one camera is required')
    names, devices = set(), set()
    for camera in cameras:
        name = camera['name']
        if not isinstance(name, str) or not name or name in names:
            raise ValueError('camera names must be unique nonempty strings')
        names.add(name)
        paths.append(path(camera['observation_path'], 'camera.observation_path'))
        if camera['backend'] not in ('mock', 'realsense', 'opencv', 'act_remote', 'paired_remote'):
            raise ValueError('unknown camera.backend')
        for key in ('width', 'height'):
            integer(camera[key], f'camera.{key}', 1, 4096)
        integer(camera['fps'], 'camera.fps', 1, 90)
        if camera.get('layout', 'HWC') not in ('HWC', 'CHW'):
            raise ValueError('camera.layout must be HWC or CHW')
        resize = camera.get('resize')
        if resize is not None:
            if not isinstance(resize, list) or len(resize) != 2:
                raise ValueError('camera.resize must be [height, width] or null')
            for dim in resize:
                integer(dim, 'camera.resize', 1, 4096)
        if camera['backend'] in ('realsense', 'act_remote', 'paired_remote') and (not isinstance(camera.get('serial'), str) or not camera['serial']):
            raise ValueError('explicit RealSense serial required')
        if camera['backend'] == 'act_remote':
            number(camera['timeout_s'], 'camera.timeout_s')
            if not str(camera.get('base_url', '')).startswith('http://'):
                raise ValueError('act_remote requires loopback HTTP base_url through existing SSH tunnel')
        if camera['backend'] == 'opencv':
            integer(camera.get('drain_frames', 5), 'camera.drain_frames', 1, 30)
        if camera['backend'] == 'opencv' and type(camera.get('device')) not in (str, int):
            raise ValueError('OpenCV device path or index required')
        identity = (camera['backend'], camera.get('serial') if camera['backend'] in ('realsense', 'act_remote', 'paired_remote') else camera.get('device'))
        if camera['backend'] != 'mock' and identity in devices:
            raise ValueError('two cameras cannot own the same device')
        devices.add(identity)
    if robot['backend'] == 'factory_remote':
        if len(cameras) != 1 or cameras[0]['backend'] != 'paired_remote':
            raise ValueError('factory observation backend requires exactly one paired_remote camera')
    elif robot['backend'] == 'factory_deploy':
        if any(c['backend'] != 'paired_remote' for c in cameras):
            raise ValueError('factory deploy backend requires paired_remote cameras')
        if len(cameras)>1 and (set(names)!={'front','wrist'}
                or any((c['width'],c['height'],c['fps'])!=(640,480,cameras[0]['fps']) for c in cameras)):
            raise ValueError('dual deployment requires front/wrist paired 640x480 cameras at the same fps')
    elif any(camera['backend'] == 'paired_remote' for camera in cameras):
        raise ValueError('paired_remote requires factory_remote or factory_deploy robot backend')
    for i, a in enumerate(paths):
        for b in paths[i + 1:]:
            if a[:len(b)] == b or b[:len(a)] == a:
                raise ValueError('observation dictionary paths overlap')
    control = cfg['control']
    number(control['fps'], 'control.fps', high=50)
    integer(control['duration_ms'], 'duration_ms', 20, 2000)
    integer(control['execute_horizon'], 'execute_horizon', 1, 256)
    for key in ('max_observation_age_s', 'max_inference_s', 'max_pair_skew_s'):
        number(control[key], key)
    binary = control.get('binary_gripper')
    if binary is not None:
        if not isinstance(binary, dict):
            raise ValueError('control.binary_gripper must be an object or null')
        if (cfg['control_mode'] != 'servo_counts' or contract['action_mode'] != 'absolute'
                or control.get('execution_mode') != 'action_chunk'
                or robot['backend'] != 'factory_deploy'):
            raise ValueError('binary gripper requires factory_deploy absolute servo_counts action_chunk')
        opened = integer(binary.get('open_count'), 'binary_gripper.open_count', 0, 4096)
        closed = integer(binary.get('closed_count'), 'binary_gripper.closed_count', 0, 4096)
        if type(binary.get('wait_for_close',False)) is not bool:
            raise ValueError('binary_gripper.wait_for_close must be boolean')
        mode = binary.get('input_mode','servo_counts')
        if type(binary.get('input_mode_confirmed',False)) is not bool:
            raise ValueError('binary_gripper.input_mode_confirmed must be boolean')
        if binary.get('input_mode_confirmed') and mode!='binary_score':
            raise ValueError('binary_gripper.input_mode_confirmed requires binary_score')
        threshold = binary.get('threshold') if mode=='binary_score' else binary.get('threshold_counts')
        if mode not in ('servo_counts','binary_score'):
            raise ValueError('binary_gripper.input_mode must be servo_counts or binary_score')
        if (type(threshold) not in (int, float) or not math.isfinite(threshold)
                or not ((0<threshold<1) if mode=='binary_score' else (opened<threshold<closed))):
            raise ValueError('binary_gripper requires a finite threshold: 0..1 for binary_score or open_count < threshold_counts < closed_count')
    if robot['backend'] == 'espnow_serial':
        lease = integer(robot.get('lease_ms', 600), 'lease_ms', 100, 2000) / 1000
        if 1 / control['fps'] + control['max_inference_s'] + control['max_pair_skew_s'] >= lease:
            raise ValueError('ESP-NOW lease must exceed cycle period + inference budget + pair skew')
    safety = cfg['safety']
    if type(safety.get('validated_on_hardware')) is not bool:
        raise ValueError('safety.validated_on_hardware must be boolean')
    number(safety['max_feedback_age_s'], 'max_feedback_age_s')
    keys = ('lower', 'upper', 'max_step', 'max_tracking_error')
    supplied = [safety.get(key) is not None for key in keys]
    if any(supplied) and not all(supplied):
        raise ValueError('supply all four safety vectors or leave all null for shadow')
    if all(supplied):
        low, high, step, tracking = [vector(safety[key], key) for key in keys]
        if np.any(low >= high) or np.any(step <= 0) or np.any(tracking <= 0):
            raise ValueError('invalid safety bounds, step or tracking limits')
        if cfg['control_mode'] == 'servo_counts' and (np.any(low < 0) or np.any(high > 4096) or any(np.any(value != np.rint(value)) for value in (low, high, step))):
            raise ValueError('raw-count bounds/steps must be integers in firmware range 0..4096')
    return cfg


def require_execution(cfg):
    if cfg['robot']['backend'] == 'factory_remote':
        raise ValueError('factory_remote is an observation-only service; it cannot execute robot motion')
    real = cfg['robot']['backend'] != 'mock'
    if real and (cfg['model']['backend'] != 'websocket' or any(c['backend'] == 'mock' for c in cfg['cameras'])):
        raise ValueError('real execution requires a remote policy and real cameras')
    if cfg['robot']['backend'] == 'factory_deploy':
        if cfg['model']['contract_confirmed'] is not True:
            raise ValueError('confirm the checkpoint contract before --execute')
        # Bounds and commissioning are authoritative on the attached device;
        # deploy.run fetches/checks them before arm() or any command request.
        return
    if real and (cfg['model']['contract_confirmed'] is not True or cfg['safety']['validated_on_hardware'] is not True):
        raise ValueError('confirm the checkpoint contract and hardware limits before --execute')
    if any(cfg['safety'].get(key) is None for key in ('lower', 'upper', 'max_step', 'max_tracking_error')):
        raise ValueError('execution requires calibrated safety vectors')
