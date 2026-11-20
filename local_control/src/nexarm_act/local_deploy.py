"""Laptop-only authenticated ACT endpoint, using existing factory firmware."""
from __future__ import annotations

import argparse
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import signal
import socket
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from .factory_control import FactoryController, FactorySerial, PROTOCOL, encode_observation
from .factory_reset import InitialPoseReturn, load_initial_pose
from .policy_step import PolicyStepExecutor
from .policy_chunk import PolicyChunkExecutor
from .factory_commission import reset_io_qualified
from .hardware import HardwareError, RealSenseCamera
from .remote_capture import DualCamera, AuroraDualCamera, CaptureFailure
from .remote_wire import token_file
from .video_wire import encode_video_frame

SERVICE_REVISION = "factory-deploy-dual-camera-v29-aurora-recovery"


class DeploySource:
    """Camera thread holds only the latest frame; never a recording backlog."""
    def __init__(self, controller, camera, resetter=None, policy_stepper=None,policy_chunker=None):
        self.controller, self.camera = controller, camera
        self.resetter = resetter
        self.policy_stepper=policy_stepper
        self.policy_chunker=policy_chunker
        self.frame = None
        self.error = None
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.worker = None
        self.sequence = 0
        self.observe_lock = threading.Lock()
        self.last_pairing = None
        self.paired_feedback = None
        self.camera_error_detail = None
        self.camera_pair_misses = 0
        self.last_camera_event = None

    def start(self):
        self.camera.start()
        self.worker = threading.Thread(target=self._produce, daemon=True)
        self.worker.start()

    def _produce(self):
        consecutive_misses=0
        fresh=False
        try:
            while not self.stop.is_set():
                paired_feedback=None
                try:
                    if getattr(self.camera,'pairing_clock',None)=='laptop_monotonic_receive':
                        if getattr(self.controller,'reset_active',False):
                            # Reset/action executors already read feedback for
                            # each target. Video capture must not compete for
                            # their serial slot while those operations run.
                            item=self.camera.read() if fresh else self.camera.read_next()
                        else:
                            def query_feedback():
                                # An operation may start after the check above.
                                # Skip this unused observation rather than wait
                                # for a busy motion lock and kill the camera.
                                if not self.controller.lock.acquire(timeout=.005):
                                    raise CaptureFailure('feedback_slot_busy')
                                try:
                                    if getattr(self.controller,'reset_active',False):
                                        raise CaptureFailure('feedback_slot_busy')
                                    result=self.controller.read()
                                    return result[2],result[3],result
                                finally:self.controller.lock.release()
                            if fresh:
                                item,query_result=self.camera.read_with_feedback(query_feedback,first=True)
                            else:
                                item,query_result=self.camera.read_with_feedback(query_feedback)
                            paired_feedback=query_result[2]
                    else:
                        item = self.camera.read_next()
                except CaptureFailure as exc:
                    if exc.code=='feedback_slot_busy':
                        fresh=True
                        continue
                    if exc.code!='dual_camera_pair_skew':raise
                    consecutive_misses+=1
                    self.camera_pair_misses+=1
                    event={'event':'camera_pair_missed','code':exc.code,
                           'consecutive_misses':consecutive_misses,'total_misses':self.camera_pair_misses}
                    self.controller.log(event)
                    self.last_camera_event=event
                    # Deployment can discard an unpaired observation, unlike
                    # fixed-rate training capture. Never reuse its old images
                    # or replay a motion request; stop current operations first.
                    self._cancel_for_camera_gap('camera pairing gap')
                    fresh=True
                    if consecutive_misses>=5:raise HardwareError('camera pairing failed for five consecutive samples') from exc
                    continue
                with self.condition:
                    self.frame=item
                    self.paired_feedback=paired_feedback
                    self.error=None
                    self.condition.notify_all()
                consecutive_misses=0;fresh=False
        except Exception as exc:
            traceback.print_exc()
            code=getattr(exc,'code',None) or type(exc).__name__
            event={'event':'camera_worker_failed','error_type':type(exc).__name__,
                   'code':code,'detail':str(exc),'traceback':traceback.format_exc()}
            self.controller.log(event)
            with self.condition:
                self.error=code
                self.camera_error_detail=event
                self.condition.notify_all()
            self._cancel_for_camera_gap('camera failure',clear_frame=False)

    def _cancel_for_camera_gap(self,reason,*,clear_frame=True):
        if clear_frame:
            with self.condition:
                self.frame=None;self.paired_feedback=None
                self.condition.notify_all()
        active=bool(getattr(self.controller,'reset_active',False))
        for executor in (self.policy_chunker,self.policy_stepper,self.resetter):
            if executor is None:continue
            operation=getattr(executor,'operation',None)
            active=active or bool(operation and operation.get('status')=='running')
            executor.cancel(reason=reason)
        if active:self.controller.reset_required=True
        self.controller.disarm(reason)
        # A gap invalidates every pre-gap action proposal, even after a new
        # camera pair becomes available. New execution requires a fresh read.
        with self.controller.lock:self.controller.snapshots.clear()

    def health(self):
        c = self.controller
        serial_connected = bool(getattr(c.transport, 'connected', True))
        cameras=getattr(self.camera,"cameras",None)
        return {"ok": True, "protocol": PROTOCOL, "service_epoch": c.epoch,
                "service_revision": SERVICE_REVISION,
                "hardware_connected": self.frame is not None and self.error is None and serial_connected,
                "serial_connected": serial_connected,
                "camera_error":self.error,"camera_error_detail":self.camera_error_detail,
                "camera_worker_alive":bool(self.worker and self.worker.is_alive()),
                "camera_pair_misses":self.camera_pair_misses,"last_camera_event":self.last_camera_event,
                "camera": c.config["camera"], "fps": c.config["fps"],
                "camera_pairing_clock":getattr(self.camera,'pairing_clock','realsense_global_time'),
                "cameras":None if not cameras else {name:{**c.config["cameras"][name],
                    "height":camera.height,"width":camera.width}
                    for name,camera in cameras.items()},
                "safety": c.config["safety"], "calibration_id": c.config.get("calibration_id"),
                "reset_io_qualified":reset_io_qualified(c.config),
                "commissioning_skipped":c.skip_commissioning,
                "local_motion_enabled": c.allow_motion, "leader_off_declared": c.leader_off,
                "armed": c.lease is not None and c.clock() < c.expires,
                "motion_batches_sent": c.motion_batches_sent, "fault": c.fault,
                "reset_required": c.reset_required, "last_tracking_stop": c.last_tracking_stop,
                "last_pairing": self.last_pairing,
                "execution_video": {"supported": True, "fps": c.config['fps'],
                                    "transport": "jpeg-q85",
                                    "endpoint": "/v1/deploy/video-frame", "serial_queries": False},
                "initial_pose": self.resetter.info() if self.resetter is not None else None,
                "reset_status": self.resetter.status() if self.resetter is not None else None,
                "pi_step":self.policy_stepper.info() if self.policy_stepper is not None else None,
                "pi_step_status":self.policy_stepper.status() if self.policy_stepper is not None else None,
                "action_chunk":self.policy_chunker.info() if self.policy_chunker is not None else None,
                "action_chunk_status":self.policy_chunker.status() if self.policy_chunker is not None else None,
                "pi_chunk":self.policy_chunker.info() if self.policy_chunker is not None else None,
                "pi_chunk_status":self.policy_chunker.status() if self.policy_chunker is not None else None,
                "clock_domain": "laptop_monotonic", "simulation_only": False}

    def observe(self, request_id, after_frame=-1):
        with self.observe_lock:
            return self._observe(request_id, after_frame)

    def video_frame(self, request_id, after_frame=-1):
        """Tap existing camera pairs without querying serial or minting control tokens."""
        deadline = time.monotonic() + .8
        with self.condition:
            while True:
                if self.error or self.stop.is_set():
                    raise HardwareError('camera worker unavailable')
                frames = self.frame if isinstance(self.frame, dict) else {"front": self.frame}
                front = frames.get('front')
                if front is not None and front.frame_number > after_frame:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise HardwareError('no fresh video frame')
                self.condition.wait(remaining)
            frames = dict(frames)
        cameras = getattr(self.camera, 'cameras', {})
        if time.monotonic() - front.capture_monotonic_s > .8:
            raise HardwareError('no fresh video frame')
        metadata = {
            'protocol': PROTOCOL, 'service_epoch': self.controller.epoch,
            'request_id': request_id, 'clock_domain': 'laptop_monotonic',
            'capture_monotonic_s': front.capture_monotonic_s,
            'camera_frame_number': front.frame_number,
            'cameras': {name: {
                'serial': getattr(cameras.get(name), 'serial', self.controller.config['camera'].get('serial')),
                'frame_number': frame.frame_number,
                'receive_monotonic_s': frame.capture_monotonic_s,
                'device_timestamp_ms': frame.device_timestamp_ms,
                'timestamp_domain': frame.device_timestamp_domain,
            } for name, frame in frames.items()},
        }
        return encode_video_frame({name: frame.image for name, frame in frames.items()}, metadata)

    def _observe(self, request_id, after_frame):
        if getattr(self.camera,'pairing_clock',None)=='laptop_monotonic_receive':
            return self._observe_paired(request_id,after_frame)
        end = time.monotonic() + .6
        with self.condition:
            # At 5FPS an arbitrary query can see a ~200ms-old frame. Wait for
            # the NEXT image first, then query feedback immediately; do not
            # broaden the existing image/feedback skew limit to a full period.
            required_frame = after_frame
            current_number=lambda value:(value["front"].frame_number if isinstance(value,dict) else value.frame_number)
            if self.controller.config['fps']==5 and self.frame is not None:
                required_frame=max(required_frame,current_number(self.frame))
            while self.frame is None or current_number(self.frame) <= required_frame:
                if self.error or self.stop.is_set() or time.monotonic() > end:
                    raise HardwareError("no fresh live camera frame")
                self.condition.wait(max(.001, end - time.monotonic()))
            if self.error:
                raise HardwareError("camera worker failed")
            image = self.frame
        counts, raw, requested, received = self.controller.read()
        # A serial query can span a camera period. If the preceding frame is
        # too old, briefly await a newer one and apply the SAME absolute skew
        # bound to its actual receipt timestamp. No fabricated/retimed frames.
        limit = self.controller.config["safety"]["max_pair_skew_s"]
        wait_start = time.monotonic()
        wait_deadline = wait_start + limit
        with self.condition:
            while True:
                if self.error or self.stop.is_set():
                    raise HardwareError("camera worker failed or service stopping")
                latest = self.frame
                image_frames=image if isinstance(image,dict) else {"front":image}
                stamps=[f.capture_monotonic_s for f in image_frames.values()]
                if latest is not None and current_number(latest)>current_number(image):
                    latest_frames=latest if isinstance(latest,dict) else {"front":latest}
                    latest_stamps=[f.capture_monotonic_s for f in latest_frames.values()]
                    latest_span=max([*latest_stamps,received])-min([*latest_stamps,received])
                    if latest_span < max([*stamps,received])-min([*stamps,received]):
                        image,image_frames,stamps=latest,latest_frames,latest_stamps
                stamps=[f.capture_monotonic_s for f in image_frames.values()]
                skew=max([*stamps,received])-min([*stamps,received])
                if skew <= limit or time.monotonic() >= wait_deadline:
                    break
                self.condition.wait(max(.001, wait_deadline - time.monotonic()))
        self.last_pairing = {"skew_ms": skew * 1000, "limit_ms": limit * 1000,
                             "feedback_query_ms": (received - requested) * 1000,
                             "camera_frame_number": current_number(image),
                             "wait_ms": (time.monotonic() - wait_start) * 1000,
                             "accepted": skew <= limit}
        if skew > limit:
            raise HardwareError(f"image/feedback pairing exceeds local limit: skew={skew*1000:.1f}ms "
                                f"limit={limit*1000:.1f}ms feedback_query={(received-requested)*1000:.1f}ms "
                                f"frame={current_number(image)}")
        return self._encode_observed(request_id,image_frames,counts,raw,requested,received,skew,
                                     time.monotonic()-wait_start)

    def _observe_paired(self,request_id,after_frame):
        # Query feedback immediately on the Aurora tick, before waiting for a
        # matching D455 image. Serve the atomic pair, not a later serial read.
        deadline=time.monotonic()+.8
        with self.condition:
            while True:
                if self.error or self.stop.is_set():raise HardwareError('camera worker failed or service stopping')
                if (isinstance(self.frame,dict) and self.paired_feedback is not None
                        and self.frame['front'].frame_number>after_frame):
                    frames=dict(self.frame);counts,raw,requested,received=self.paired_feedback
                    if time.monotonic()-received<=1/self.controller.config['fps']+.03:break
                remaining=deadline-time.monotonic()
                if remaining<=0:raise HardwareError('no fresh paired Aurora camera/feedback sample')
                self.condition.wait(remaining)
        stamps=[f.capture_monotonic_s for f in frames.values()]
        skew=max([*stamps,received])-min([*stamps,received])
        limit=self.controller.config['safety']['max_pair_skew_s']
        self.last_pairing={'skew_ms':skew*1000,'limit_ms':limit*1000,
            'feedback_query_ms':(received-requested)*1000,'camera_frame_number':frames['front'].frame_number,
            'accepted':skew<=limit,'strategy':'feedback_queried_at_aurora_tick'}
        if skew>limit:raise HardwareError('image/feedback pairing exceeds local limit')
        return self._encode_observed(request_id,frames,counts,raw,requested,received,skew,0.)

    def _encode_observed(self,request_id,image_frames,counts,raw,requested,received,skew,wait_s):
        self.sequence += 1
        front=image_frames['front']
        token = self.controller.remember(self.sequence, front.capture_monotonic_s, received, counts)
        cameras=getattr(self.camera,'cameras',{})
        camera_meta={name:{'serial':getattr(cameras.get(name),'serial',self.controller.config['camera'].get('serial')),
            'frame_number':f.frame_number,'receive_monotonic_s':f.capture_monotonic_s,
            'device_timestamp_ms':f.device_timestamp_ms,'timestamp_domain':f.device_timestamp_domain}
            for name,f in image_frames.items()}
        meta={'protocol':PROTOCOL,'service_epoch':self.controller.epoch,'request_id':request_id,
            'sequence':self.sequence,'observation_token':token,'state_counts':counts.astype(int).tolist(),
            'raw_feedback':raw,'camera_frame_number':front.frame_number,
            'camera_receive_monotonic_s':front.capture_monotonic_s,
            'state_request_monotonic_s':requested,'state_receive_monotonic_s':received,
            'cameras':camera_meta,'camera_pairing_clock':getattr(self.camera,'pairing_clock','realsense_global_time'),
            'pairing_strategy':('feedback_queried_at_aurora_tick' if getattr(self.camera,'pairing_clock',None)=='laptop_monotonic_receive'
                                else 'nearest_received_frame_with_bounded_wait'),
            'pairing_wait_s':wait_s,'pairing_skew_s':skew,'service_revision':SERVICE_REVISION,
            'clock_domain':'laptop_monotonic','hardware_synchronized':False}
        rgb={name:f.image for name,f in image_frames.items()}
        return encode_observation(rgb if len(rgb)>1 else rgb['front'],meta)

    def close(self):
        if self.policy_chunker is not None:
            self.policy_chunker.close()
        if self.policy_stepper is not None:
            self.policy_stepper.close()
        if self.resetter is not None:
            self.resetter.close()
        self.controller.disarm("local service stopping")
        self.stop.set()
        if self.worker:
            self.worker.join(timeout=2)
        self.camera.close()
        self.controller.close()


def make_server(source, token, host="127.0.0.1", port=8767):
    if host != "127.0.0.1":
        raise ValueError("Deploy service must bind to loopback")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *_):
            pass

        def reply(self, status, body, content_type="application/json"):
            payload = body if isinstance(body, bytes) else json.dumps(body, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            if status >= 400:
                self.close_connection = True
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)

        def auth(self):
            if not hmac.compare_digest(self.headers.get("Authorization", "").encode(), ("Bearer " + token).encode()):
                self.reply(401, {"ok": False, "error": "unauthorized"})
                return False
            return True

        def do_GET(self):
            if self.auth():
                if self.path == "/v1/deploy/health":
                    self.reply(200, source.health())
                else:
                    self.reply(404, {"ok": False, "error": "unknown endpoint"})

        def do_POST(self):
            if not self.auth():
                return
            # Original route retained for existing pi0.5 clients.
            if self.path.startswith("/v1/deploy/pi-chunk/"):
                self.path=self.path.replace("/v1/deploy/pi-chunk/","/v1/deploy/action-chunk/",1)
            try:
                schemas = {"/v1/deploy/observe": {"request_id", "after_frame"},
                           "/v1/deploy/video-frame": {"request_id", "after_frame"},
                           "/v1/deploy/arm": {"request_id"}, "/v1/deploy/disarm": {"request_id"},
                           "/v1/deploy/reset/start": {"request_id","service_epoch","pose_id","pose_sha256"},
                           "/v1/deploy/reset/heartbeat": {"request_id","service_epoch","operation_id"},
                           "/v1/deploy/reset/cancel": {"request_id","service_epoch","operation_id"},
                           "/v1/deploy/pi-step/start": {"request_id","service_epoch","observation_token","action"},
                           "/v1/deploy/pi-step/heartbeat": {"request_id","service_epoch","operation_id"},
                           "/v1/deploy/pi-step/cancel": {"request_id","service_epoch","operation_id"},
                           "/v1/deploy/action-chunk/start": {"request_id","service_epoch","observation_token","actions"},
                           "/v1/deploy/action-chunk/heartbeat": {"request_id","service_epoch","operation_id"},
                           "/v1/deploy/action-chunk/cancel": {"request_id","service_epoch","operation_id"},
                           "/v1/deploy/command": {"request_id", "service_epoch", "lease", "observation_token", "action"}}
                if self.path not in schemas:
                    self.reply(404, {"ok": False, "error": "unknown endpoint"})
                    return
                size = int(self.headers.get("Content-Length", -1))
                if not 0 < size <= 8192:
                    raise ValueError("request too large")
                body = json.loads(self.rfile.read(size))
                optional = ({'gripper_feedback_pacing', 'binary_gripper', 'binary_gripper_close_wait'}
                            if self.path=='/v1/deploy/action-chunk/start' else set())
                if (not isinstance(body, dict) or schemas[self.path]-set(body)
                        or set(body)-(schemas[self.path]|optional)):
                    raise ValueError("invalid request fields")
                rid = body["request_id"]
                if not isinstance(rid, str) or len(rid) != 32 or any(c not in "0123456789abcdef" for c in rid):
                    raise ValueError("invalid request id")
                if self.path in ("/v1/deploy/observe", "/v1/deploy/video-frame"):
                    if type(body["after_frame"]) is not int or body["after_frame"] < -1:
                        raise ValueError("invalid frame cursor")
                    method = source.video_frame if self.path.endswith('/video-frame') else source.observe
                    self.reply(200, method(rid, body["after_frame"]), "application/zip")
                elif self.path == "/v1/deploy/arm":
                    self.reply(200, source.controller.arm())
                elif self.path == "/v1/deploy/disarm":
                    if source.policy_chunker is not None:
                        source.policy_chunker.cancel(reason="operator disarm")
                    if source.policy_stepper is not None:
                        source.policy_stepper.cancel(reason="operator disarm")
                    if source.resetter is not None:
                        source.resetter.cancel(reason="operator disarm")
                    self.reply(200, source.controller.disarm())
                elif self.path.startswith('/v1/deploy/action-chunk/'):
                    if source.policy_chunker is None:
                        raise ValueError('action chunk worker not configured')
                    if (source.error or source.stop.is_set()) and not self.path.endswith('/cancel'):
                        raise HardwareError('camera worker unavailable')
                    method={'/v1/deploy/action-chunk/start':source.policy_chunker.start,
                        '/v1/deploy/action-chunk/heartbeat':source.policy_chunker.heartbeat,
                        '/v1/deploy/action-chunk/cancel':source.policy_chunker.cancel}[self.path]
                    self.reply(200,method(body))
                elif self.path.startswith('/v1/deploy/pi-step/'):
                    if source.policy_stepper is None:
                        raise ValueError('pi slow-step worker not configured')
                    if (source.error or source.stop.is_set()) and not self.path.endswith('/cancel'):
                        raise HardwareError('camera worker unavailable')
                    method={'/v1/deploy/pi-step/start':source.policy_stepper.start,
                        '/v1/deploy/pi-step/heartbeat':source.policy_stepper.heartbeat,
                        '/v1/deploy/pi-step/cancel':source.policy_stepper.cancel}[self.path]
                    self.reply(200,method(body))
                elif self.path.startswith("/v1/deploy/reset/"):
                    if source.resetter is None:
                        raise ValueError("initial-pose return not configured")
                    method = {"/v1/deploy/reset/start":source.resetter.start,
                              "/v1/deploy/reset/heartbeat":source.resetter.heartbeat,
                              "/v1/deploy/reset/cancel":source.resetter.cancel}[self.path]
                    self.reply(200,method(body))
                else:
                    self.reply(200, source.controller.command(body))
            except (ValueError, KeyError, TypeError) as exc:
                source.controller.log({"event": "request_rejected", "path": self.path, "error": str(exc)})
                if self.path != '/v1/deploy/video-frame':
                    source.controller.disarm("invalid request")
                self.reply(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                source.controller.log({"event": "request_failed", "path": self.path, "error": str(exc)})
                if self.path != '/v1/deploy/video-frame':
                    source.controller.disarm("request failure")
                self.reply(409, {"ok": False, "error": str(exc)})

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        def get_request(self):
            sock, addr = super().get_request()
            sock.settimeout(2)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return sock, addr
    return Server((host, port), Handler)


def make_deploy_camera(config):
    if not config.get('cameras'):
        return RealSenseCamera({'camera':config['camera']})
    streams={}
    for name,settings in config['cameras'].items():
        if settings.get('model')=='Aurora930':
            from .aurora_camera import AuroraCamera
            streams[name]=AuroraCamera({**settings,'fps':settings.get('native_fps',10)})
        else:
            streams[name]=RealSenseCamera({'camera':{**settings,'fps':settings.get('native_fps',30)}})
    if config['cameras']['wrist'].get('model')=='Aurora930':
        return AuroraDualCamera(streams,max_skew_s=config['safety']['max_pair_skew_s'])
    return DualCamera(streams)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/deploy.factory.local.json")
    parser.add_argument("--token-file", required=True)
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--enable-motion", action="store_true")
    parser.add_argument("--leader-off", action="store_true")
    parser.add_argument('--enable-pi-step',action='store_true',
                        help='开启低速 pi 试运行：每次预测只执行首动作，再重新观测')
    parser.add_argument('--enable-action-chunk','--enable-pi-chunk',dest='enable_action_chunk',action='store_true',help='执行通用动作块；ACT 可启用夹爪反馈调度')
    parser.add_argument("--skip-commissioning", action="store_true",
                        help="本次启动跳过人工验收记录要求；保留限位、步长、反馈与时序保护")
    parser.add_argument("--audit", required=True)
    parser.add_argument('--require-initial-reset',action='store_true',
                        help='维护重启后保留显式复位要求，复位成功前禁止模型动作')
    args = parser.parse_args(argv)
    if args.skip_commissioning and not (args.enable_motion and args.leader_off):
        parser.error("--skip-commissioning 需同时传 --enable-motion --leader-off")
    if args.enable_pi_step and not (args.enable_motion and args.leader_off):
        parser.error('--enable-pi-step requires --enable-motion --leader-off')
    if args.enable_action_chunk and not (args.enable_motion and args.leader_off):
        parser.error('--enable-action-chunk requires --enable-motion --leader-off')
    config = json.loads(Path(args.config).read_text())
    token = token_file(args.token_file)
    transport = FactorySerial(config["robot"])
    controller = FactoryController(config, transport, allow_motion=args.enable_motion,
                                   leader_off=args.leader_off, audit_path=args.audit,
                                   skip_commissioning=args.skip_commissioning)
    if args.require_initial_reset:
        controller.reset_required=True
        controller.log({'event':'startup_reset_required','reason':'maintenance restart; explicit initial pose reset required'})
    pose_path = Path(args.config).resolve().parent / config.get("initial_pose_file","initial_pose.episode0.json")
    pose,digest = load_initial_pose(pose_path)
    resetter = InitialPoseReturn(controller,pose,digest)
    stepper=PolicyStepExecutor(controller,pose,digest,enabled=args.enable_pi_step)
    chunker=None
    chunk_settings=config.get('action_control') or config.get('pi_control')
    if chunk_settings:
        chunker=PolicyChunkExecutor(controller,chunk_settings,enabled=args.enable_action_chunk)
    if args.enable_action_chunk and chunker is None:parser.error('missing local action_control configuration')
    camera=make_deploy_camera(config)
    source = DeploySource(controller, camera,resetter,stepper,chunker)
    server = None
    def terminate(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    try:
        transport.connect()
        controller.read()
        source.start()
        server = make_server(source, token, port=args.port)
        print("ACT 本地部署服务就绪：默认未授权；服务器只预测，选择执行才申请授权。", flush=True)
        if args.skip_commissioning:
            print("本次跳过人工验收记录要求；不代表硬件验收通过。运行时限位、步长和超时保护保持开启。",flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        return 0
    finally:
        if server:
            server.server_close()
        source.close()


if __name__ == "__main__":
    raise SystemExit(main())
