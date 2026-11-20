"""Reuse existing NexArm SDK and ACT hardware guards without loading torch."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import importlib
import math
import os
from pathlib import Path
import sys
import time
from uuid import uuid4
import numpy as np
from .config import vector

def act_modules(cfg):
    root = Path(__file__).resolve().parents[3]
    source = Path(cfg.get('integrations', {}).get('act_src', root / 'local_control' / 'src')).expanduser().resolve()
    if not (source / 'nexarm_act' / 'hardware.py').is_file():
        raise RuntimeError(f'existing ACT hardware module not found: {source}; preserve sibling ACT or set integrations.act_src')
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    hardware = importlib.import_module('nexarm_act.hardware')
    if Path(hardware.__file__).resolve() != source / 'nexarm_act' / 'hardware.py':
        raise RuntimeError('another nexarm_act is loaded; use a fresh process')
    return hardware

def build_arm(cfg):
    hw = act_modules(cfg)
    backend = cfg['robot']['backend']
    if backend == 'mock':
        return hw.MockArm(cfg['robot']['initial_state'])
    if backend == 'factory_remote':
        return PairedRemoteSource(cfg, hw)
    if backend == 'factory_deploy':
        return DeployObservationSource(cfg, hw)
    if backend == 'espnow_serial':
        from nexarm_act.espnow import EspNowArmAdapter
        return EspNowArmAdapter(cfg)
    sdk_dir = cfg.get('integrations', {}).get('sdk_dir', Path(__file__).resolve().parents[3] / 'local_control/sdk')
    return hw.NexArmAdapter(cfg, sdk_dir=sdk_dir)

def build_io(cfg):
    arm = build_arm(cfg)
    return arm, arm if getattr(arm, 'paired_observations', False) else CameraRig(cfg)


def deploy_client_config(cfg):
    """Use ACT's camera identity, pairing and packet decoder for all views."""
    robot,camera=cfg['robot'],cfg['cameras'][0]
    front=next((c for c in cfg['cameras'] if c['name']=='front'),camera)
    result=dict(base_url=robot['base_url'],token_file=robot['token_file'],
        fps=front['fps'],camera_serial=front['serial'],camera_mount=front['mount'],
        timeout_s=robot['timeout_s'],max_round_trip_s=robot['max_round_trip_s'],
        max_pair_skew_s=robot['max_pair_skew_s'],
        persistent_observations=robot.get('persistent_observations',False))
    if len(cfg['cameras'])>1:
        result['cameras']={c['name']:{'serial':c['serial'],'mount':c['mount']} for c in cfg['cameras']}
    return result


def deployment_frames(cfg,images):
    """Map ACT observation.images.* to named pi frames without duplicating views."""
    from types import SimpleNamespace
    if isinstance(images,dict):
        expected={c['name'] for c in cfg['cameras']}
        if set(images)!=expected:
            raise ValueError('deployment image keys differ from configured cameras')
        return {c['name']:SimpleNamespace(image=images[c['name']])
                for c in cfg['cameras']}
    if len(cfg['cameras'])!=1:
        raise ValueError('dual deployment requires separate front and wrist images')
    return {cfg['cameras'][0]['name']:SimpleNamespace(image=images)}


class DeployObservationSource:
    """Read current ACT deployment packets without requesting motion ownership."""
    is_mock = False
    paired_observations = True
    simulation_only = False

    def __init__(self, cfg, hw):
        from nexarm_act.run_factory_act import DeployClient
        camera, robot = cfg['cameras'][0], cfg['robot']
        self.hw, self.name, self.cfg = hw, camera['name'], cfg
        self.client = DeployClient(deploy_client_config(cfg))
        self.max_pair_skew_s = robot['max_pair_skew_s']
        self.sample = None
        self.connected = False
        self.health = None

    def connect(self):
        self.health = self.client.connect()
        self.connected = True
        return self

    def start(self):
        return self

    def read(self):
        if not self.connected:
            raise RuntimeError('deployment observation source is not connected')
        requested = time.monotonic()
        image, state, meta, elapsed = self.client.observe()
        stamps = [meta.get(key) for key in ('camera_receive_monotonic_s',
                  'state_request_monotonic_s', 'state_receive_monotonic_s')]
        if (any(type(v) not in (int, float) or not math.isfinite(v) for v in stamps)
                or stamps[1] > stamps[2]
                or abs(stamps[0] - stamps[2]) > self.max_pair_skew_s):
            raise RuntimeError('deployment camera/feedback timestamps exceed pairing limit')
        self.sample = (state.copy(), meta)
        frames=deployment_frames(self.cfg,image)
        return {name:self.hw.CameraFrame(frame.image,requested,
                    frame_number=(meta.get('cameras',{}).get(name,{})
                        .get('frame_number',meta['camera_frame_number'])),
                    device_timestamp_domain='remote_laptop')
                for name,frame in frames.items()}

    def read_feedback(self):
        if not self.connected or self.sample is None:
            raise RuntimeError('read deployment camera packet before accessing count feedback')
        state = self.sample[0].copy()
        return state, tuple(int(v) for v in state)

    def close(self):
        self.client.close()
        self.connected, self.sample = False, None


class PairedRemoteSource:
    """Reuse ACT's authenticated, read-only paired RGB/count observations.

    Cached feedback belongs to the SAME camera packet. This backend exposes
    no motion endpoint and performs no Cartesian/count conversion.
    """
    is_mock = False
    paired_observations = True
    def __init__(self, cfg, hw):
        from nexarm_act.remote_factory import RemoteFactoryObserver
        self.hw, self.name = hw, cfg['cameras'][0]['name']
        self.config = {'robot': dict(cfg['robot']), 'camera': dict(cfg['cameras'][0]),
                       'fps': cfg['cameras'][0]['fps'], 'max_pair_skew_s': cfg['robot']['max_pair_skew_s']}
        self.config['robot'].pop('acquisition', None)
        self.observer = RemoteFactoryObserver(self.config)
        self.connected, self.sample = False, None
    @property
    def simulation_only(self):
        return self.observer.simulation_only
    def connect(self):
        self.observer.connect()
        self.connected = True
        return self
    def start(self):
        return self
    def read(self):
        sample = self.observer.read_sample(self.config)
        self.sample = sample
        timing = sample.timing
        stamp = timing['server_request_monotonic_s']
        return {self.name: self.hw.CameraFrame(sample.image, stamp,
            frame_number=timing['camera_frame_number'], device_timestamp_domain='remote_laptop')}
    def read_feedback(self):
        if not self.connected or self.sample is None:
            raise RuntimeError('read paired camera observation before accessing count feedback')
        state = self.sample.state.copy()
        return state, tuple(int(value) for value in state)
    def close(self):
        self.observer.close()
        self.connected, self.sample = False, None

def build_executor(cfg, arm, execute):
    if cfg['safety']['lower'] is None:
        return None
    hw = act_modules(cfg)
    if cfg['control_mode'] == 'servo_counts':
        from nexarm_act.espnow import CountsSafeExecutor
        return CountsSafeExecutor(arm, cfg, enable_motion=execute)
    return hw.SafeExecutor(arm, cfg, enable_motion=execute)

class OpenCVCamera:
    """Linux V4L2 camera; discard a bounded queue before receiving RGB."""
    def __init__(self, cfg, hw):
        self.cfg, self.hw, self.capture = cfg, hw, None
        identity = str(Path(cfg['device']).resolve()) if isinstance(cfg['device'], str) else str(cfg['device'])
        self.lock = hw.AdvisoryLock('opencv:' + identity)
    def start(self):
        import cv2
        self.cv2 = cv2
        self.lock.acquire()
        try:
            self.capture = cv2.VideoCapture(self.cfg['device'], cv2.CAP_V4L2)
            if not self.capture.isOpened():
                raise RuntimeError('cannot open configured V4L2 camera')
            for prop, key in ((cv2.CAP_PROP_FRAME_WIDTH, 'width'), (cv2.CAP_PROP_FRAME_HEIGHT, 'height'), (cv2.CAP_PROP_FPS, 'fps')):
                self.capture.set(prop, self.cfg[key])
            self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.read()
        except BaseException:
            self.close()
            raise
        return self
    def read(self):
        for _ in range(self.cfg.get('drain_frames', 5)):
            if not self.capture.grab():
                raise RuntimeError('V4L2 camera failed to grab a fresh frame')
        ok, bgr = self.capture.retrieve()
        received = time.monotonic()
        if not ok or bgr is None:
            raise RuntimeError('V4L2 camera failed to retrieve RGB')
        if bgr.shape != (self.cfg['height'], self.cfg['width'], 3):
            raise RuntimeError('V4L2 camera returned unexpected dimensions')
        return self.hw.CameraFrame(self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB), received)
    def close(self):
        try:
            if self.capture is not None:
                self.capture.release()
        finally:
            self.capture = None
            self.lock.release()

class CameraRig:
    def __init__(self, cfg):
        hw = act_modules(cfg)
        self.cameras, self.pool = {}, None
        for camera in cfg['cameras']:
            if camera['backend'] == 'mock':
                device = hw.MockCamera(camera['width'], camera['height'], camera['fps'])
            elif camera['backend'] == 'realsense':
                device = hw.RealSenseCamera(camera)
            elif camera['backend'] == 'act_remote':
                device = ActRemoteCamera(camera, hw)
            else:
                device = OpenCVCamera(camera, hw)
            self.cameras[camera['name']] = device
    def start(self):
        self.pool = ThreadPoolExecutor(max_workers=len(self.cameras), thread_name_prefix='pi05-camera')
        try:
            for camera in self.cameras.values():
                camera.start()
        except BaseException:
            self.close()
            raise
        return self
    def read(self):
        futures = {name: self.pool.submit(camera.read) for name, camera in self.cameras.items()}
        return {name: future.result() for name, future in futures.items()}
    @property
    def simulation_only(self):
        return any(getattr(camera, 'simulation_only', False) for camera in self.cameras.values())
    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None
        errors = []
        for camera in self.cameras.values():
            try:
                camera.close()
            except Exception as exc:
                errors.append(str(exc))
        if errors:
            raise RuntimeError('camera cleanup failed: ' + '; '.join(errors))

class ActRemoteCamera:
    """Read fresh RGB from the existing ACT laptop service over an SSH tunnel.

    The local request start conservatively bounds age; laptop monotonic
    timestamps are only compared to each other, never to the server clock.
    """
    def __init__(self, cfg, hw):
        from nexarm_act import remote_wire
        self.wire, self.cfg, self.hw = remote_wire, cfg, hw
        self.url = remote_wire.base_url(cfg['base_url'])
        self.lock = hw.AdvisoryLock('pi05-remote-camera:' + self.url)
        self.token, self.epoch, self.sequence, self.frame_number = None, None, -1, -1
        self.simulation_only = False
    def start(self):
        self.token = self.wire.valid_token(os.environ.get(self.cfg.get('token_env', 'NEXARM_TOKEN'), ''))
        self.lock.acquire()
        try:
            health = self.wire.request(self.url, self.token, '/v1/act/health', timeout=self.cfg['timeout_s'])
            if (health.get('protocol') != self.wire.PROTOCOL or health.get('hardware_connected') is not True
                    or health.get('camera_serial') != self.cfg['serial']
                    or health.get('image_shape') != [self.cfg['height'], self.cfg['width'], 3]
                    or health.get('persistent_rgb') is not True or health.get('paired_feedback') is not True
                    or type(health.get('simulation_only')) is not bool
                    or not isinstance(health.get('service_epoch'), str)):
                raise RuntimeError('ACT camera service does not match configuration')
            self.epoch, self.simulation_only = health['service_epoch'], health['simulation_only']
        except BaseException:
            self.close()
            raise
        return self
    def read(self):
        rid, before = uuid4().hex, time.monotonic()
        packet = self.wire.request(self.url, self.token, '/v1/act/observation', timeout=self.cfg['timeout_s'],
                                   body={'request_id': rid}, binary=True)
        rgb, meta = self.wire.decode_packet(packet, (self.cfg['height'], self.cfg['width'], 3))
        if (meta.get('protocol') != self.wire.PROTOCOL or meta.get('request_id') != rid
                or meta.get('service_epoch') != self.epoch or meta.get('camera_serial') != self.cfg['serial']
                or meta.get('simulation_only') is not self.simulation_only or meta.get('motion_commands_sent') != 0
                or meta.get('clock_domain') != 'laptop_monotonic' or meta.get('hardware_synchronized') is not False):
            raise RuntimeError('ACT camera response identity/clock mismatch')
        seq, frame = meta.get('sequence'), meta.get('camera_frame_number')
        stamps = [meta.get(key) for key in ('camera_receive_monotonic_s', 'state_request_monotonic_s', 'state_receive_monotonic_s')]
        if (type(seq) is not int or type(frame) is not int or seq <= self.sequence or frame <= self.frame_number
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in stamps)
                or not stamps[0] <= stamps[1] <= stamps[2]):
            raise RuntimeError('ACT camera response is stale, duplicated or has invalid timestamps')
        self.wire.feedback_counts(meta.get('raw_feedback'))
        self.sequence, self.frame_number = seq, frame
        return self.hw.CameraFrame(rgb, before, frame_number=frame, device_timestamp_domain='remote_laptop')
    def close(self):
        self.token = None
        self.lock.release()

@dataclass(frozen=True)
class Observation:
    state: np.ndarray
    frames: dict
    oldest_monotonic_s: float
    state_monotonic_s: float
    raw_servo_counts: object = None

def observe(cfg, arm, cameras, clock=time.monotonic):
    frames = cameras.read()
    requested = clock()
    state, counts = arm.read_feedback()
    received = clock()
    stamps = [frame.capture_monotonic_s for frame in frames.values()] + [requested, received]
    if any(not np.isfinite(stamp) or stamp > received for stamp in stamps):
        raise RuntimeError('invalid/future acquisition timestamp')
    if max(stamps) - min(stamps) > cfg['control']['max_pair_skew_s']:
        raise RuntimeError('camera/state acquisition skew exceeds max_pair_skew_s')
    if received - requested > cfg['safety']['max_feedback_age_s']:
        raise RuntimeError('feedback request exceeded freshness bound')
    return Observation(vector(state, 'feedback'), frames, min(stamps), requested, counts)
