"""Laptop service: persistent RGB and paired factory feedback, no motion API.

Uses the existing RoboShoes launcher, arm bridge, credentials and SSH ports.
The old on-demand RGB-D snapshot service is not used for continuous recording.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
import signal
import shutil
from pathlib import Path
import tempfile
import traceback
import threading
import time
from uuid import uuid4

from .hardware import HardwareError, RealSenseCamera
from .local_setup import camera_inventory
from .remote_wire import PROTOCOL, MAX_BATCH_FRAMES, base_url, encode_packet, encode_batch, feedback_counts, request, valid_token

SERVICE_REVISION="factory-dual-aurora-5hz-v5-startup-recovery"


class CaptureFailure(HardwareError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


class DualCamera:
    """D455 30 FPS master subsampled to 5Hz with a matching wrist frame.

    Receipt timestamps bound software pairing; this is not exposure triggering.
    Wrist native 30 FPS is subsampled, never duplicated or interpolated.
    """
    def __init__(self, cameras, *, max_skew_s=.03):
        if set(cameras) != {"front", "wrist"}:
            raise ValueError("front and wrist cameras required")
        self.cameras=cameras;self.primary=cameras["front"]
        if any(c.fps!=30 for c in cameras.values()):
            raise ValueError("dual camera native streams must both run at 30 FPS")
        self.serial=self.primary.serial;self.fps=5
        self.height=self.primary.height;self.width=self.primary.width
        self.max_skew_s=max_skew_s;self.condition=threading.Condition()
        self.frames=deque(maxlen=16);self.error=None;self.thread=None
        self.stopped=threading.Event();self.last_wrist=-1
        self.feedback_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="act-feedback")
        self._feedback_pool_closed=False

    def start(self):
        if self.thread is not None:return self
        try:
            if getattr(self,'_feedback_pool_closed',False):
                self.feedback_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='act-feedback')
                self._feedback_pool_closed=False
            self.error=None
            with self.condition:self.frames.clear()
            for camera in self.cameras.values():camera.start()
            self.stopped.clear()
            self.thread=threading.Thread(target=self._wrist,daemon=True);self.thread.start()
            return self
        except BaseException:
            self.close();raise

    def _wrist(self):
        try:
            while not self.stopped.is_set():
                frame=self.cameras["wrist"].read_next()
                with self.condition:
                    self.frames.append(frame);self.condition.notify_all()
        except Exception as exc:
            with self.condition:self.error=exc;self.condition.notify_all()

    def _pair(self, primary, feedback_future=None):
        if primary.device_timestamp_domain != "timestamp_domain.global_time":
            raise CaptureFailure("dual_camera_global_time_required")
        deadline=time.monotonic()+self.max_skew_s
        with self.condition:
            while True:
                if self.error:raise HardwareError("wrist camera reader failed") from self.error
                received = None
                if feedback_future is not None and feedback_future.done():
                    received = feedback_future.result()[1]
                available=[f for f in self.frames if f.frame_number>self.last_wrist
                    and f.device_timestamp_domain==primary.device_timestamp_domain
                    and abs(f.capture_monotonic_s-primary.capture_monotonic_s)<=self.max_skew_s]
                if feedback_future is not None:
                    # A frame closest to front alone may be too early for a
                    # slow serial reply. Select only after that reply, using
                    # all three timestamps, without reusing an old image.
                    available = [] if received is None else [f for f in available
                        if max(primary.capture_monotonic_s,f.capture_monotonic_s,received)
                        - min(primary.capture_monotonic_s,f.capture_monotonic_s,received)<=self.max_skew_s]
                if available:
                    nearest=min(available,key=lambda f:abs(f.device_timestamp_ms-primary.device_timestamp_ms))
                    skew=abs(nearest.device_timestamp_ms-primary.device_timestamp_ms)/1000
                    bracketed=available[-1].device_timestamp_ms>=primary.device_timestamp_ms
                    half_period=1/(2*self.cameras["wrist"].fps)+.001
                    if skew<=self.max_skew_s and (bracketed or skew<=half_period):
                        self.last_wrist=nearest.frame_number
                        return {"front":primary,"wrist":nearest}
                remaining=deadline-time.monotonic()
                if remaining<=0:raise CaptureFailure("dual_camera_pair_skew")
                self.condition.wait(min(remaining,.001) if feedback_future is not None and received is None else remaining)

    def _primary(self,first):
        if first:return self.primary.read()
        for _ in range(self.primary.fps//self.fps):frame=self.primary.read_next()
        return frame

    def read(self):return self._pair(self._primary(True))
    def read_next(self):return self._pair(self._primary(False))

    def read_with_feedback(self,query,*,first=False):
        primary=self._primary(first)
        # Query immediately at the master tick, while the wrist reader keeps
        # running. Waiting for a matching wrist frame must not delay serial.
        future=self.feedback_pool.submit(query)
        try:frames=self._pair(primary,feedback_future=future)
        except BaseException:
            future.result()  # Finish the read-only query before releasing serial.
            raise
        return frames,future.result()

    def close(self):
        self.stopped.set()
        if self.thread is not None:self.thread.join(timeout=3)
        if self.thread is not None and self.thread.is_alive():
            raise HardwareError("wrist camera worker did not stop")
        for camera in self.cameras.values():camera.close()
        self.feedback_pool.shutdown(wait=True)
        self._feedback_pool_closed=True
        self.thread=None


class AuroraDualCamera(DualCamera):
    """Aurora 10FPS master -> 5Hz; nearest new D455 frame and one feedback."""
    def __init__(self,cameras,*,max_skew_s=.03):
        # Reuse the existing pairing lifecycle without changing deployment's
        # RealSense-only DualCamera behavior.
        if set(cameras)!={'front','wrist'} or cameras['front'].fps!=30 or cameras['wrist'].fps!=10:
            raise ValueError('Aurora capture requires D455 30FPS and Aurora930 10FPS')
        self.cameras=cameras;self.primary=cameras['wrist'];self.serial=cameras['front'].serial
        self.fps=5;self.width=640;self.height=480;self.max_skew_s=max_skew_s
        self.condition=threading.Condition();self.frames=deque(maxlen=90)
        self.error=None;self.thread=None;self.stopped=threading.Event();self.last_front=-1
        self.feedback_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='act-feedback')
        self.pairing_clock='laptop_monotonic_receive';self.sampling_master='wrist'

    def _wrist(self):
        # The generic lifecycle starts this worker; D455 is the buffered view.
        try:
            while not self.stopped.is_set():
                frame=self.cameras['front'].read_next()
                with self.condition:self.frames.append(frame);self.condition.notify_all()
        except Exception as exc:
            with self.condition:self.error=exc;self.condition.notify_all()

    def _pair(self,primary,feedback_future=None):
        deadline=time.monotonic()+self.max_skew_s
        with self.condition:
            while True:
                if self.error:raise HardwareError('D455 camera reader failed') from self.error
                received=None if feedback_future is None or not feedback_future.done() else feedback_future.result()[1]
                available=[f for f in self.frames if f.frame_number>self.last_front
                    and abs(f.capture_monotonic_s-primary.capture_monotonic_s)<=self.max_skew_s]
                if feedback_future is not None:
                    available=[] if received is None else [f for f in available if
                        max(f.capture_monotonic_s,primary.capture_monotonic_s,received)
                        -min(f.capture_monotonic_s,primary.capture_monotonic_s,received)<=self.max_skew_s]
                if available:
                    nearest=min(available,key=lambda f:abs(f.capture_monotonic_s-primary.capture_monotonic_s))
                    self.last_front=nearest.frame_number
                    return {'front':nearest,'wrist':primary}
                remaining=deadline-time.monotonic()
                if remaining<=0:raise CaptureFailure('dual_camera_pair_skew')
                self.condition.wait(min(remaining,.001))


class CaptureSource:
    simulation_only = False
    def __init__(self, camera, arm_url, arm_token, *, inventory=camera_inventory):
        self.camera = camera
        self.arm_url, self.arm_token = base_url(arm_url), valid_token(arm_token)
        self.inventory = inventory
        self.lock = threading.Lock()
        self.epoch = uuid4().hex
        self.sequence = 0
        self.condition = threading.Condition()
        self.queue = deque()
        self.worker = None
        self.stop_event = threading.Event()
        self.stream_id = None
        self.error = None
        self.spool = None
        self.feedback_ready = False

    def _prepare(self):
        try:
            self.camera.start()
        except Exception as exc:
            raise CaptureFailure('camera_start_failed') from exc
        # The existing arm bridge opens serial lazily and waits 150ms once.
        # Complete that read-only startup before selecting paired camera frames.
        if getattr(self.camera,"cameras",None) and not self.feedback_ready:
            response=request(self.arm_url,self.arm_token,"/v1/feedback",timeout=2.)
            feedback_counts(response.get("feedback") if response.get("ok") is True else None)
            self.feedback_ready=True

    def health(self):
        devices = self.inventory().get("devices", [])
        if isinstance(self.camera,AuroraDualCamera):
            from .aurora_camera import aurora_inventory
            devices += aurora_inventory()["devices"]
        cameras=getattr(self.camera,"cameras",None)
        connected = all(any(d.get("serial_number") == c.serial for d in devices)
                        for c in (cameras.values() if cameras else [self.camera]))
        return {"ok": True, "protocol": PROTOCOL, "source": "live_realsense",
                "hardware_connected": connected, "devices": devices,
                "cameras": None if not cameras else {name:{"serial":c.serial,
                    "image_shape":[c.height,c.width,3],"native_fps":c.fps}
                    for name,c in cameras.items()},
                "camera_pairing_max_skew_s":getattr(self.camera,"max_skew_s",None),
                "pairing_clock":getattr(self.camera,"pairing_clock","realsense_global_time"),
                "sampling_master":getattr(self.camera,"sampling_master","front"),
                "service_epoch": self.epoch, "camera_serial": self.camera.serial,
                "service_revision":SERVICE_REVISION,
                "image_shape": [self.camera.height, self.camera.width, 3],
                "camera_fps": self.camera.fps, "continuous_batches": True,
                "disk_spool": True, "pause_and_drain": True,
                "persistent_rgb": True, "paired_feedback": True,
                "simulation_only": self.simulation_only, "motion_commands_sent": 0}

    def capture(self, request_id):
        with self.lock:
            if self.worker is not None and self.worker.is_alive():
                raise HardwareError("continuous acquisition already active")
            self.worker = None
            self._clear_spool()
            self._prepare()  # Idempotent; warmup only for the first request.
            image, metadata = self._acquire(first=True)
            return encode_packet(image, {**metadata, "request_id": request_id})

    def _query_feedback(self):
        requested=time.monotonic()
        response=request(self.arm_url,self.arm_token,"/v1/feedback",timeout=2.)
        return requested,time.monotonic(),response

    def _acquire(self,*,first):
        if hasattr(self.camera,"read_with_feedback"):
            frames,feedback=self.camera.read_with_feedback(self._query_feedback,first=first)
            return self._observe(frames,feedback_result=feedback)
        frame=self.camera.read() if first else self.camera.read_next()
        return self._observe(frame)

    def _observe(self, frame, *, feedback_result=None):
        frames=frame if isinstance(frame,dict) else None
        if frames:frame=frames[getattr(self.camera,"sampling_master","front")]
        requested,received,response=feedback_result or self._query_feedback()
        feedback = response.get("feedback") if isinstance(response, dict) and response.get("ok") is True else None
        counts = feedback_counts(feedback)
        self.sequence += 1
        metadata = {
            "protocol": PROTOCOL,
            "service_epoch": self.epoch, "sequence": self.sequence,
            "camera_serial": self.camera.serial, "state_counts": counts,
            "raw_feedback": feedback,
            "camera_receive_monotonic_s": frame.capture_monotonic_s,
            "camera_device_timestamp_ms": frame.device_timestamp_ms,
            "camera_timestamp_domain": frame.device_timestamp_domain,
            "camera_frame_number": frame.frame_number,
            "state_request_monotonic_s": requested,
            "state_receive_monotonic_s": received,
            "clock_domain": "laptop_monotonic",
            "hardware_synchronized": False, "simulation_only": self.simulation_only,
            "motion_commands_sent": 0,
        }
        if frames:
            metadata["sampling_master"]=getattr(self.camera,"sampling_master","front")
            metadata["pairing_clock"]=getattr(self.camera,"pairing_clock","realsense_global_time")
            metadata["cameras"]={name:{"serial":self.camera.cameras[name].serial,
                "receive_monotonic_s":f.capture_monotonic_s,
                "device_timestamp_ms":f.device_timestamp_ms,
                "timestamp_domain":f.device_timestamp_domain,
                "frame_number":f.frame_number} for name,f in frames.items()}
            stamps=[f.capture_monotonic_s for f in frames.values()]
            metadata["camera_pair_skew_s"]=max(stamps)-min(stamps)
            metadata["camera_device_pair_skew_s"]=(None if getattr(self.camera,"pairing_clock",None)=="laptop_monotonic_receive" else abs(
                frames["front"].device_timestamp_ms-frames["wrist"].device_timestamp_ms)/1000)
            total_skew=max([*stamps,received])-min([*stamps,received])
            metadata["image_feedback_span_s"]=total_skew
            if total_skew>self.camera.max_skew_s:
                print(json.dumps({"event":"dual_camera_feedback_skew",
                    "sequence":self.sequence,"query_ms":(received-requested)*1000,
                    "camera_receive_skew_ms":(max(stamps)-min(stamps))*1000,
                    "device_pair_skew_ms":None if metadata["camera_device_pair_skew_s"] is None else metadata["camera_device_pair_skew_s"]*1000,
                    "image_feedback_span_ms":total_skew*1000}),flush=True)
                raise CaptureFailure("dual_camera_feedback_skew")
        return ({name:f.image for name,f in frames.items()} if frames else frame.image), metadata


    def begin(self):
        with self.lock:
            if self.worker is not None and self.worker.is_alive():
                raise HardwareError("another continuous acquisition is active")
            self.stop_event.clear()
            self.stream_id, self.error = uuid4().hex, None
            self.queue.clear()
            self._clear_spool()
            spool_root = Path(os.environ.get("NEXARM_ACT_SPOOL_DIR",
                              str(Path.home() / ".cache/nexarm-act/spool"))).expanduser()
            spool_root.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.spool = tempfile.TemporaryDirectory(prefix="episode-", dir=spool_root)
            self.worker = threading.Thread(target=self._produce, daemon=True)
            self.worker.start()
            return {"ok": True, "stream_id": self.stream_id, "service_epoch": self.epoch,
                    "camera_fps": self.camera.fps, "motion_commands_sent": 0}

    def _produce(self):
        try:
            self._prepare()
            first = True
            first_sequence = self.sequence + 1
            started = time.monotonic()
            while not self.stop_event.is_set():
                image, metadata = self._acquire(first=first)
                first = False
                if self.stop_event.is_set():
                    break
                metadata["stream_id"] = self.stream_id
                path = Path(self.spool.name) / f"{metadata['sequence']:012d}.rgb"
                import numpy as np
                stored=np.stack([image[n] for n in ("front","wrist")]) if isinstance(image,dict) else image
                if shutil.disk_usage(self.spool.name).free < stored.nbytes + 64 * 1024 * 1024:
                    raise CaptureFailure("capture_spool_disk_full")
                path.write_bytes(stored.tobytes())
                with self.condition:
                    self.queue.append((path, metadata))
                    self.condition.notify_all()
                # Independent fallback if a disconnected server never sends
                # pause: device acquisition never exceeds ten minutes.
                if (metadata["sequence"] - first_sequence + 1 >= 600 * self.camera.fps
                        or time.monotonic() - started >= 600):
                    self.stop_event.set()
        except Exception as exc:
            traceback.print_exc()
            with self.condition:
                self.error = exc.code if isinstance(exc, CaptureFailure) else "capture_read_failed"
                self.condition.notify_all()
        finally:
            self.stop_event.set()
            with self.condition:
                self.condition.notify_all()

    def batch(self, request_id, stream_id, count):
        if stream_id != self.stream_id or self.worker is None:
            raise HardwareError("unknown acquisition stream")
        deadline = time.monotonic() + 4
        with self.condition:
            while len(self.queue) < count and not self.error and not self.stop_event.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise HardwareError("continuous acquisition timeout")
                self.condition.wait(remaining)
            if not self.queue:
                if self.error:
                    raise CaptureFailure(self.error)
                raise CaptureFailure("capture_stream_drained")
            entries = [self.queue.popleft() for _ in range(min(count, len(self.queue)))]
        import numpy as np
        samples=[]
        for path,metadata in entries:
            shape=(self.camera.height,self.camera.width,3)
            stored=np.frombuffer(path.read_bytes(),dtype=np.uint8)
            if metadata.get("cameras"):
                stored=stored.reshape((2,*shape));image={name:stored[i] for i,name in enumerate(("front","wrist"))}
            else:image=stored.reshape(shape)
            samples.append((image,metadata))
        packet = encode_batch(samples, request_id)
        for path, _ in entries:
            path.unlink()
        return packet

    def pause(self, stream_id):
        with self.lock:
            if stream_id != self.stream_id:
                raise HardwareError("unknown acquisition stream")
            self.stop_event.set()
            with self.condition:
                self.condition.notify_all()
            if self.worker is not None:
                self.worker.join(timeout=5)
                if self.worker.is_alive():
                    raise HardwareError("acquisition worker did not finish")
            with self.condition:
                return {"ok": True, "pending_frames": len(self.queue), "capture_error": self.error,
                        "motion_commands_sent": 0}

    def _clear_spool(self):
        if self.spool is not None:
            self.spool.cleanup()
            self.spool = None

    def end(self, stream_id):
        with self.lock:
            if stream_id != self.stream_id:
                raise HardwareError("unknown acquisition stream")
            self.stop_event.set()
            with self.condition:
                self.condition.notify_all()
            if self.worker is not None:
                self.worker.join(timeout=5)
                if self.worker.is_alive():
                    raise HardwareError("acquisition worker did not finish")
            self.worker = None
            self.queue.clear()
            self._clear_spool()
            self.stream_id = None
            return {"ok": True, "motion_commands_sent": 0}

    def close(self):
        if self.worker is not None:
            self.end(self.stream_id)
        with self.lock:
            self.camera.close()


def make_server(source, token, host="127.0.0.1", port=8766):
    if not ipaddress.ip_address(host).is_loopback:
        raise ValueError("观察服务只监听 loopback")
    token = valid_token(token)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass  # Never log credentials or request bodies.

        def reply(self, status, body, content_type="application/json"):
            if not isinstance(body, bytes):
                body = json.dumps(body, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def authenticated(self):
            supplied = self.headers.get("Authorization", "")
            if not hmac.compare_digest(supplied.encode(), ("Bearer " + token).encode()):
                self.reply(401, {"ok": False, "error": "unauthorized"})
                return False
            return True

        def do_GET(self):
            if not self.authenticated():
                return
            if self.path not in ("/v1/camera/health", "/v1/act/health"):
                self.reply(404, {"ok": False, "error": "unknown read-only endpoint"})
                return
            try:
                self.reply(200, source.health())
            except Exception:
                self.reply(503, {"ok": False, "error": "camera inventory unavailable"})

        def do_POST(self):
            if not self.authenticated():
                return
            if self.path not in ("/v1/act/observation", "/v1/act/start", "/v1/act/stop", "/v1/act/pause", "/v1/act/batch"):
                self.reply(404, {"ok": False, "error": "unknown read-only endpoint"})
                return
            try:
                size = int(self.headers.get("Content-Length", "-1"))
                if not 1 <= size <= 1024:
                    raise ValueError
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError
                rid = body.get("request_id")
                required = {"request_id"}
                if self.path in ("/v1/act/stop", "/v1/act/pause", "/v1/act/batch"):
                    required.add("stream_id")
                if self.path == "/v1/act/batch":
                    required.add("count")
                    if type(body.get("count")) is not int or not 1 <= body["count"] <= MAX_BATCH_FRAMES:
                        raise ValueError
                if "stream_id" in required and (not isinstance(body.get("stream_id"), str) or len(body["stream_id"]) != 32):
                    raise ValueError
                if set(body) != required or not isinstance(rid, str) or len(rid) != 32 or any(c not in "0123456789abcdef" for c in rid):
                    raise ValueError
            except (ValueError, TypeError):
                self.reply(400, {"ok": False, "error": "request_id required"})
                return
            try:
                if self.path == "/v1/act/start":
                    self.reply(200, source.begin())
                elif self.path == "/v1/act/stop":
                    self.reply(200, source.end(body["stream_id"]))
                elif self.path == "/v1/act/pause":
                    self.reply(200, source.pause(body["stream_id"]))
                elif self.path == "/v1/act/batch":
                    self.reply(200, source.batch(rid, body["stream_id"], body["count"]), "application/zip")
                else:
                    self.reply(200, source.capture(rid), "application/zip")
            except Exception as exc:
                # Exceptions may originate in HTTP clients; do not echo their
                # text, which could contain request headers or URLs.
                traceback.print_exc()  # Local private log; never echo headers/tokens over HTTP.
                self.reply(503, {"ok": False, "error": exc.code if isinstance(exc, CaptureFailure) else type(exc).__name__})

    class Server(ThreadingHTTPServer):
        daemon_threads = False
        def get_request(self):
            connection, address = super().get_request()
            connection.settimeout(15)
            return connection, address

    return Server((host, port), Handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--wrist-serial", default=os.environ.get("WRIST_CAMERA_SERIAL"))
    parser.add_argument("--wrist-fps",type=int,default=int(os.environ.get("WRIST_CAMERA_FPS","30")))
    parser.add_argument("--wrist-backend",default=os.environ.get("WRIST_CAMERA_BACKEND","realsense"),choices=("realsense","aurora"))
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--arm-url", required=True)
    args = parser.parse_args(argv)
    camera = RealSenseCamera({"camera": {"serial": args.serial, "width": args.width,
                              "height": args.height, "fps": args.fps}})
    if args.wrist_serial:
        if args.wrist_serial==args.serial or args.fps!=5:
            parser.error("dual capture requires distinct serials and a 5 FPS front master")
        camera=RealSenseCamera({"serial":args.serial,"width":args.width,"height":args.height,"fps":30})
        if args.wrist_backend=='aurora':
            from .aurora_camera import AuroraCamera
            wrist=AuroraCamera({'serial':args.wrist_serial,'fps':args.wrist_fps})
            camera=AuroraDualCamera({'front':camera,'wrist':wrist})
        else:
            wrist=RealSenseCamera({"serial":args.wrist_serial,"width":args.width,
                "height":args.height,"fps":args.wrist_fps})
            camera=DualCamera({"front":camera,"wrist":wrist})
    source = CaptureSource(camera, args.arm_url, os.environ.get("NEXARM_TOKEN"))
    server = make_server(source, os.environ.get("ROBOSHOES_CAMERA_TOKEN"), args.host, args.port)
    def terminate(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    print("ACT 持续相机/反馈观察服务已启动；不提供运动接口。", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        return 0
    finally:
        server.server_close()
        source.close()


if __name__ == "__main__":
    raise SystemExit(main())
