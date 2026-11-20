"""Server observer for laptop-paired RGB/feedback; never opens a USB device."""
from __future__ import annotations

import math
from collections import deque
import time
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from .hardware import AdvisoryLock, HardwareError
from .remote_wire import PROTOCOL, base_url, decode_packet, decode_batch, feedback_counts, request, token_file


def validate_remote(config):
    robot, camera = config["robot"], config["camera"]
    base_url(robot.get("base_url"))
    if not isinstance(robot.get("token_file"), str) or not robot["token_file"]:
        raise ValueError("factory_remote requires token_file")
    if camera.get("backend") != "paired_remote" or not isinstance(camera.get("serial"), str):
        raise ValueError("factory_remote requires paired_remote camera and serial")
    for name in ("width", "height"):
        if type(camera.get(name)) is not int or not 1 <= camera[name] <= 1920:
            raise ValueError("remote camera dimensions invalid")
    if type(camera.get("fps")) is not int or not 1 <= camera["fps"] <= 90:
        raise ValueError("remote camera fps invalid")
    if robot.get("acquisition") not in (None, "continuous"):
        raise ValueError("unknown remote acquisition mode")
    if robot.get("acquisition") == "continuous" and camera["fps"] != config["fps"]:
        raise ValueError("continuous recording requires camera fps == recording fps")
    value = robot.get("max_round_trip_s")
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("robot.max_round_trip_s must be finite and positive")
    transfer=robot.get("max_batch_transfer_s",value)
    if (type(transfer) not in (int,float) or not math.isfinite(transfer)
            or transfer<=0 or transfer>30):
        raise ValueError("max_batch_transfer_s must be in (0,30]")
    cameras=config.get("cameras")
    if cameras is not None:
        if set(cameras)!={"front","wrist"} or cameras["front"]!=camera:
            raise ValueError("dual camera config requires matching front and wrist")
        if cameras["front"]["serial"]==cameras["wrist"].get("serial"):
            raise ValueError("dual camera serials must differ")
        if cameras['wrist'].get('model')=='Aurora930' and (
                config.get('sampling_master')!='wrist' or config.get('camera_pairing_clock')!='laptop_monotonic_receive'):
            raise ValueError('Aurora capture requires wrist master and laptop_monotonic_receive pairing')
        for name,cfg in cameras.items():
            if (cfg.get("backend")!="paired_remote" or not isinstance(cfg.get("serial"),str)
                    or not cfg["serial"] or cfg.get("fps")!=5 or cfg.get("native_fps")!=(10 if cfg.get("model")=="Aurora930" else 30) or config["fps"]!=5
                    or (cfg.get("height"),cfg.get("width"))!=(camera["height"],camera["width"])):
                raise ValueError("dual cameras require distinct serials, equal shapes and 5Hz storage")


class RemoteFactoryObserver:
    paired_remote = True

    def __init__(self, config):
        validate_remote(config)
        self.config = config
        self.url = base_url(config["robot"]["base_url"])
        self.lock = AdvisoryLock("factory-remote:" + self.url)
        self.token = None
        self.last_response = None
        self.health = None
        self._sequence, self._frame, self._received = -1, -1, -1
        self.simulation_only = False
        self.device_paced = config["robot"].get("acquisition") == "continuous"
        self.stream_id = None
        self.pending = deque()
        self._stream_previous = None
        self._camera_previous = {}
        self.shapes=({name:(c["height"],c["width"],3) for name,c in config["cameras"].items()}
                     if config.get("cameras") else (config["camera"]["height"],config["camera"]["width"],3))

    def connect(self):
        self.lock.acquire()
        try:
            self.token = token_file(self.config["robot"]["token_file"])
            value = request(self.url, self.token, "/v1/act/health", timeout=self.config["robot"]["timeout_s"])
            camera = self.config["camera"]
            if (not isinstance(value, dict) or value.get("protocol") != PROTOCOL
                    or value.get("hardware_connected") is not True
                    or value.get("persistent_rgb") is not True or value.get("paired_feedback") is not True
                    or value.get("camera_serial") != camera["serial"]
                    or value.get("image_shape") != [camera["height"], camera["width"], 3]
                    or not isinstance(value.get("service_epoch"), str)
                    or type(value.get("simulation_only")) is not bool):
                raise HardwareError("本地链路不是匹配的 ACT 持续采集服务；请更新并启动 ACT link 包")
            if config_clock := self.config.get('camera_pairing_clock'):
                if value.get('pairing_clock')!=config_clock or value.get('sampling_master')!=self.config.get('sampling_master','front'):
                    raise HardwareError('本地采样主相机或时钟配对方式与配置不符；请更新本地采集脚本')
            self.health = value
            if self.config.get("cameras"):
                actual=value.get("cameras") or {}
                if set(actual)!=set(self.config["cameras"]) or any(
                    actual[name].get("serial")!=cfg["serial"]
                    or actual[name].get("image_shape")!=list(self.shapes[name])
                    or actual[name].get("native_fps")!=cfg["native_fps"]
                    for name,cfg in self.config["cameras"].items()):
                    raise HardwareError("本地双相机角色、序列号、分辨率或原生帧率与配置不符")
            elif value.get("cameras"):
                raise HardwareError("双相机服务需要双相机采集配置，禁止悄悄丢弃视角")
            if self.device_paced and (value.get("continuous_batches") is not True or value.get("camera_fps") != camera["fps"]):
                raise HardwareError(f"本地相机帧率与配置 {camera['fps']} FPS 不匹配；请更新本地 link 包并重启连接脚本")
            if self.device_paced and (value.get("disk_spool") is not True or value.get("pause_and_drain") is not True):
                raise HardwareError("请更新本地 link v3：需要磁盘缓冲和暂停后收取功能")
            self.simulation_only = value["simulation_only"]
            return self
        except BaseException:
            self.close()
            raise

    def start(self):
        return self  # Laptop stream is started lazily by the first paired read.

    def begin_episode(self):
        if not self.device_paced:
            return
        if self.stream_id is not None:
            raise HardwareError("continuous stream already active")
        value = request(self.url, self.token, "/v1/act/start", timeout=self.config["robot"]["timeout_s"],
                        body={"request_id": uuid4().hex})
        if (value.get("ok") is not True or value.get("service_epoch") != self.health["service_epoch"]
                or not isinstance(value.get("stream_id"), str) or len(value["stream_id"]) != 32
                or value.get("camera_fps") != self.config["camera"]["fps"]):
            raise HardwareError("连续采集启动响应不符")
        self.stream_id = value["stream_id"]
        self._stream_previous = None
        self._camera_previous = {}
        self.pending.clear()

    def end_episode(self):
        stream_id, self.stream_id = self.stream_id, None
        self.pending.clear()
        self._stream_previous = None
        if stream_id is not None:
            request(self.url, self.token, "/v1/act/stop", timeout=self.config["robot"]["timeout_s"],
                    body={"request_id": uuid4().hex, "stream_id": stream_id})

    def pause_episode(self):
        if self.stream_id is None:
            return 0
        value = request(self.url, self.token, "/v1/act/pause", timeout=self.config["robot"]["timeout_s"],
                        body={"request_id": uuid4().hex, "stream_id": self.stream_id})
        if value.get("ok") is not True or type(value.get("pending_frames")) is not int or value["pending_frames"] < 0:
            raise HardwareError("本地暂停响应无效")
        if value.get("capture_error") is not None:
            raise HardwareError("本地采样失败：" + str(value["capture_error"]))
        return len(self.pending) + value["pending_frames"]

    def read_sample(self, config, *, bootstrap=False):
        from .passive import Sample
        if self.health is None:
            raise HardwareError("remote observer not connected")
        camera = config["camera"]
        if self.stream_id is not None:
            if not self.pending:
                rid, before = uuid4().hex, time.monotonic()
                payload = request(self.url, self.token, "/v1/act/batch",
                    timeout=max(config["robot"]["timeout_s"],config["robot"].get("max_batch_transfer_s",0)), body={"request_id": rid,
                    "stream_id": self.stream_id, "count": min(6, max(1, config['fps'] // 5))}, binary=True, batch=True)
                received = time.monotonic()
                camera = config["camera"]
                items = decode_batch(payload, self.shapes)
                after = time.monotonic()
                budget=config["robot"].get("max_batch_transfer_s",config["robot"]["max_round_trip_s"])
                if after - before > budget:
                    raise HardwareError(f"连续采集传输/解码超时：{after-before:.2f}s > {budget:g}s；本集停止（采样时序独立校验）")
                self.pending.extend((image, meta, rid, before, received, after) for image, meta in items)
            image, meta, rid, before, received, after = self.pending.popleft()
        else:
            rid, before = uuid4().hex, time.monotonic()
            payload = request(self.url, self.token, "/v1/act/observation",
                              timeout=config["robot"]["timeout_s"], body={"request_id": rid}, binary=True)
            received = time.monotonic()
            camera = config["camera"]
            image, meta = decode_packet(payload, self.shapes)
            after = time.monotonic()
        if self.stream_id is None and not bootstrap and after - before > config["robot"]["max_round_trip_s"]:
            raise HardwareError("传输/解码耗时超过限制；本集停止，不补帧")
        if (meta.get("protocol") != PROTOCOL or meta.get("request_id") != rid
                or meta.get("service_epoch") != self.health["service_epoch"]
                or meta.get("camera_serial") != camera["serial"]
                or meta.get("clock_domain") != "laptop_monotonic"
                or meta.get("hardware_synchronized") is not False
                or meta.get("simulation_only") is not self.simulation_only
                or meta.get("motion_commands_sent") != 0):
            raise HardwareError("观察包身份、时间域或来源不符；不能混用两台电脑时钟")
        for name in ("camera_receive_monotonic_s", "state_request_monotonic_s", "state_receive_monotonic_s", "camera_device_timestamp_ms"):
            value = meta.get(name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise HardwareError("观察包时间戳无效")
        sequence, number = meta.get("sequence"), meta.get("camera_frame_number")
        capture, requested, local_received = (meta[name] for name in (
            "camera_receive_monotonic_s", "state_request_monotonic_s", "state_receive_monotonic_s"))
        if (type(sequence) is not int or sequence <= self._sequence
                or type(number) is not int or number <= self._frame or local_received <= self._received):
            raise HardwareError("观察包重复、时间倒退或本地服务重启")
        if not capture <= requested <= local_received or local_received - capture > config["max_pair_skew_s"]:
            raise HardwareError("本地相机与反馈配对时间差过大")
        if not isinstance(meta.get("camera_timestamp_domain"), str) or not meta["camera_timestamp_domain"]:
            raise HardwareError("缺少相机设备时间域")
        cameras=config.get("cameras")
        if cameras:
            details=meta.get("cameras")
            if not isinstance(details,dict) or set(details)!=set(cameras):
                raise HardwareError("双相机元数据缺失")
            stamps=[]
            for name,cfg in cameras.items():
                d=details[name]
                if (d.get("serial")!=cfg["serial"] or type(d.get("frame_number")) is not int
                        or not isinstance(d.get("timestamp_domain"),str) or not d["timestamp_domain"]):
                    raise HardwareError("双相机身份或帧编号无效")
                for key in ("receive_monotonic_s","device_timestamp_ms"):
                    v=d.get(key)
                    if type(v) not in (int,float) or not math.isfinite(v) or v<0:
                        raise HardwareError("双相机时间戳无效")
                stamp=d["receive_monotonic_s"];stamps.append(stamp)
                if abs(local_received-stamp)>config["max_pair_skew_s"]:
                    raise HardwareError("双相机与同一关节反馈配对时间差超限")
                previous=self._camera_previous.get(name)
                if previous:
                    if (d["frame_number"]<=previous["frame_number"]
                            or stamp<=previous["receive_monotonic_s"]
                            or d["device_timestamp_ms"]<=previous["device_timestamp_ms"]
                            or d["timestamp_domain"]!=previous["timestamp_domain"]):
                        raise HardwareError("双相机出现复用帧、时间倒退或时间域改变")
                    master_name=config.get("sampling_master","front")
                    if self.stream_id and name==master_name:
                        dt=(d["device_timestamp_ms"]-previous["device_timestamp_ms"])/1000
                        tolerance=config["max_period_error_s"]+1/cfg["native_fps"]
                        if abs(dt-1/config["fps"])>tolerance:
                            raise HardwareError(
                                f"主相机采样间隔超限：{name}；"
                                f"frame={previous['frame_number']}->{d['frame_number']}；"
                                f"dt={dt*1000:.2f}ms；"
                                f"目标={1000/config['fps']:.2f}±{tolerance*1000:.2f}ms；"
                                "本集停止，不补帧"
                            )
            if max([*stamps,local_received])-min([*stamps,local_received])>config["max_pair_skew_s"]:
                raise HardwareError("双相机帧间时间差超限")
        if self.stream_id is not None:
            if meta.get("stream_id") != self.stream_id:
                raise HardwareError("采集流 ID 不符")
            previous = self._stream_previous
            if previous is not None:
                period = 1 / config["fps"]
                tolerance = config["max_period_error_s"]
                camera_interval = (meta["camera_device_timestamp_ms"] - previous[2]) / 1000
                feedback_interval = local_received - previous[3]
                request_interval = requested - previous[5]
                reasons = []
                if sequence != previous[0] + 1:
                    reasons.append("采样序号不连续")
                master_cfg=(cameras or {}).get(config.get("sampling_master","front"),camera)
                expected_frame_step=master_cfg.get("native_fps",camera["fps"])//config["fps"]
                if number != previous[1] + expected_frame_step:
                    reasons.append("相机帧号不连续")
                if meta["camera_timestamp_domain"] != previous[4]:
                    reasons.append("相机时间域改变")
                if abs(camera_interval - period) > tolerance:
                    reasons.append("相机设备帧间隔超限")
                # Dual-view capture launches one serial query at each front
                # camera tick. Reply latency varies inside the independently
                # enforced 30ms image/feedback window; it is not sample pacing.
                if cameras and abs(request_interval - period) > tolerance:
                    reasons.append("本地反馈请求间隔超限")
                reply_tolerance=tolerance+config["max_pair_skew_s"] if cameras else tolerance
                if abs(feedback_interval - period) > reply_tolerance:
                    reasons.append("本地反馈接收间隔超限")
                if reasons:
                    details = (f"原因={','.join(reasons)}；"
                               f"sequence={previous[0]}->{sequence}；"
                               f"camera_frame={previous[1]}->{number}；"
                               f"camera_dt={camera_interval * 1000:.2f} ms；"
                               f"feedback_dt={feedback_interval * 1000:.2f} ms；"
                               f"request_dt={request_interval * 1000:.2f} ms；"
                               f"目标={period * 1000:.2f}±{tolerance * 1000:.2f} ms；"
                               f"本次反馈查询={(local_received - requested) * 1000:.2f} ms；"
                               f"本次图像/反馈接收差={(local_received - capture) * 1000:.2f} ms")
                    raise HardwareError("本地采样间隔异常或相机丢帧；" + details + "；本集停止，不补帧")
            self._stream_previous = (sequence, number, meta["camera_device_timestamp_ms"], local_received, meta["camera_timestamp_domain"], requested)
        counts = feedback_counts(meta.get("raw_feedback"))
        if meta.get("state_counts") != counts:
            raise HardwareError("观察包 count 不一致")
        self._sequence, self._frame, self._received = sequence, number, local_received
        self.last_response = SimpleNamespace(as_dict=lambda: meta["raw_feedback"])
        if cameras:self._camera_previous={name:dict(d) for name,d in details.items()}
        timing = {name: meta[name] for name in (
            "camera_receive_monotonic_s", "camera_device_timestamp_ms", "camera_timestamp_domain",
            "camera_frame_number", "state_request_monotonic_s", "state_receive_monotonic_s")}
        timing.update({"loop_start_s": before, "loop_clock_domain": "server_monotonic",
                       "observation_clock_domain": "laptop_monotonic", "service_epoch": meta["service_epoch"],
                       "observation_sequence": sequence, "capture_monotonic_ns": round(capture * 1e9),
                       "state_query_duration_s": local_received - requested, "hardware_synchronized": False,
                       "server_request_monotonic_s": before, "server_receive_monotonic_s": received,
                       "transport_round_trip_s": received - before, "receive_and_decode_s": after - before})
        if self.stream_id is not None:
            timing["acquisition_stream_id"] = self.stream_id
            timing["sampling_clock"] = "laptop_camera_frames"
        if cameras:
            timing["cameras"]=details
            timing["camera_pair_skew_s"]=max(stamps)-min(stamps)
            timing["image_feedback_span_s"]=max([*stamps,local_received])-min([*stamps,local_received])
            if config.get('camera_pairing_clock')=='laptop_monotonic_receive':
                if (meta.get('pairing_clock')!='laptop_monotonic_receive' or meta.get('sampling_master')!='wrist'
                        or details['wrist']['timestamp_domain']!='aurora_device_clock'
                        or details['front']['timestamp_domain']!='timestamp_domain.global_time'):
                    raise HardwareError('Aurora/D455 时间来源不符')
                master=details['wrist']
                if (number!=master['frame_number'] or capture!=master['receive_monotonic_s']
                        or meta['camera_device_timestamp_ms']!=master['device_timestamp_ms']
                        or meta['camera_timestamp_domain']!=master['timestamp_domain']):
                    raise HardwareError('Aurora主采样元数据与腕部帧不一致')
                timing['camera_device_pair_skew_s']=None
                timing['pairing_clock']='laptop_monotonic_receive'
                timing['sampling_master']='wrist'
            else:
                device_skew=abs(details["front"]["device_timestamp_ms"]-details["wrist"]["device_timestamp_ms"])/1000
                if (details["front"]["timestamp_domain"]!="timestamp_domain.global_time"
                        or details["front"]["timestamp_domain"]!=details["wrist"]["timestamp_domain"]
                        or device_skew>config["max_pair_skew_s"]):
                    raise HardwareError("双相机设备时间域不同或设备时间戳差超限")
                timing["camera_device_pair_skew_s"]=device_skew
            image={"observation.images."+name:rgb for name,rgb in image.items()}
        return Sample(np.asarray(counts, dtype=np.float32), image, timing)

    def read(self):
        sample = self.read_sample(self.config, bootstrap=self._sequence == -1)
        return sample.state, sample.timing["state_request_monotonic_s"], sample.timing["state_receive_monotonic_s"]

    def close(self):
        try:
            self.end_episode()
        finally:
            self.health, self.token = None, None
            self.lock.release()
        # Stop only the observation worker. No robot stop/reset is sent;
        # laptop launcher owns the camera pipeline until its terminal exits.
