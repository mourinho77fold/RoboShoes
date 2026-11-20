"""Interactive ACT deployment: server inference, guarded factory writes locally."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
from pathlib import Path
import socket
import time
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np

from .factory_control import PROTOCOL, decode_observation
from .factory_reset import load_initial_pose
from .hardware import HardwareError, SafetyError
from .remote_wire import base_url, feedback_counts, request, token_file


class ObservationConnection:
    """Reuse a loopback HTTP connection for observations only; never replay."""
    def __init__(self, url, token, timeout):
        parsed = urlsplit(base_url(url))
        self.connection = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=timeout)
        self.token = token
        self.last_timing = {}

    def observe(self, body):
        connection = self.connection
        before = time.monotonic()
        try:
            if connection.sock is None:
                connection.connect()
                connection.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            connection.request("POST", "/v1/deploy/observe", body=json.dumps(body,allow_nan=False).encode(),
                               headers={"Authorization":"Bearer " + self.token, "Content-Type":"application/json"})
            response = connection.getresponse()
            headers_at = time.monotonic()
            if response.status != 200:
                payload = response.read(4096)
                try:
                    error = json.loads(payload).get("error", "local observation rejected")
                except (ValueError, AttributeError):
                    error = "local observation rejected"
                if (not isinstance(error,str) or len(error)>240 or not error.isascii()
                        or not error.startswith(("image/feedback", "camera", "feedback", "no fresh", "local", "invalid"))):
                    error = "local observation rejected"
                raise HardwareError(f"{error} (HTTP {response.status})")
            if (response.getheader("Content-Type") != "application/zip"
                    or response.getheader("Transfer-Encoding") is not None):
                raise HardwareError("观察接口状态或 Content-Type 不符")
            size = response.getheader("Content-Length", "")
            if not size.isdigit() or not 0 < int(size) <= 2_000_000:
                raise HardwareError("观察包长度不符")
            payload = response.read(int(size))
            if len(payload) != int(size):
                raise HardwareError("观察包不完整")
            self.last_timing = {"response_headers_s":headers_at-before,
                                "response_body_s":time.monotonic()-headers_at,
                                "response_bytes":len(payload)}
            return payload
        except BaseException as exc:
            self.close()
            if isinstance(exc,(OSError,http.client.HTTPException)):
                raise HardwareError("观察连接中断；本次请求不自动重试："+type(exc).__name__) from None
            raise

    def close(self):
        self.connection.close()


class DeployClient:
    def __init__(self, config):
        self.config = config
        self.url = base_url(config["base_url"])
        self.token = token_file(config["token_file"])
        self.health = None
        self.frame, self.sequence = -1, -1
        self.camera_frames = {}
        self.lease = None
        self.arm_pending = False
        self.reset_pending = False
        self.last_reset_result = None
        self.last_observation_timing = {}
        self.observation_connection = (ObservationConnection(self.url,self.token,config["timeout_s"])
                                       if config.get("persistent_observations",True) else None)

    def connect(self):
        value = request(self.url, self.token, "/v1/deploy/health", timeout=self.config["timeout_s"])
        if value.get('protocol') == PROTOCOL and value.get('serial_connected') is False:
            raise HardwareError('机械臂串口已断开或重新枚举；重启本地设备服务以重新打开串口。本次未发送新目标。')
        if value.get("protocol") == PROTOCOL and value.get("fault"):
            reset=value.get('reset_status') or {}
            chunk=value.get('action_chunk_status') or value.get('pi_chunk_status') or {}
            detail=str(value['fault']).replace('pi chunk','action chunk')
            partial=f"；上次动作块写入={chunk.get('actions_sent',0)}/{chunk.get('actions_total',0)}" if chunk.get('actions_total') else ''
            raise HardwareError("本地部署服务故障已锁存："+detail+partial+
                                f"；版本={value.get('service_revision','unknown')}，已发送目标组数={value.get('motion_batches_sent',0)}"+
                                f"，上次回位={reset.get('status','unknown')}。检查现场后在本地连接终端 Ctrl+C 并重启；本次未发送新目标。")
        if value.get('protocol')==PROTOCOL and value.get('hardware_connected') is not True:
            details=value.get('camera_error_detail') or {}
            kind=value.get('camera_error') or details.get('error_type') or 'no fresh camera frame'
            raise HardwareError('本地相机未就绪：'+str(kind)+
                f"；版本={value.get('service_revision','unknown')}；详细原因见本地 service.log。当前不会回位或执行。")
        if (value.get("ok") is not True or value.get("protocol") != PROTOCOL
                or value.get("hardware_connected") is not True
                or value.get("clock_domain") != "laptop_monotonic"
                or value.get("simulation_only") is not False or value.get("fault")):
            raise HardwareError("部署服务未就绪或已故障；不能使用采集服务替代")
        camera = value["camera"]
        if value["fps"] != self.config["fps"] or (camera["height"],camera["width"])!=(480,640):
            raise HardwareError("部署相机/频率与模型配置不符")
        expected=self.config.get("cameras")
        actual=value.get("cameras")
        if expected:
            if not isinstance(actual,dict) or set(actual)!=set(expected) or any(
                actual[name].get("serial")!=cfg["serial"] or actual[name].get("mount")!=cfg["mount"]
                or actual[name].get("width")!=640 or actual[name].get("height")!=480
                for name,cfg in expected.items()):
                raise HardwareError("部署双相机身份/安装位与模型配置不符")
            if camera["serial"]!=expected["front"]["serial"]:
                raise HardwareError("部署主视角序列号与模型配置不符")
        elif (camera["serial"]!=self.config["camera_serial"] or camera["mount"]!=self.config["camera_mount"]):
            raise HardwareError("部署相机身份/安装位与模型配置不符")
        if self.config.get('camera_pairing_clock') and value.get('camera_pairing_clock')!=self.config['camera_pairing_clock']:
            raise HardwareError('部署相机时钟配对方式与配置不符；请更新本地Aurora部署包')
        self.health = value
        return value

    def observe(self, *, enforce_timing=True):
        if not enforce_timing and (self.lease is not None or self.arm_pending or self.reset_pending):
            raise SafetyError("不能在已授权运动时使用宽时序的只读诊断")
        rid = uuid4().hex
        before = time.monotonic()
        body = {"request_id": rid, "after_frame": self.frame}
        if self.observation_connection is not None:
            packet = self.observation_connection.observe(body)
        else:
            packet = request(self.url, self.token, "/v1/deploy/observe", timeout=self.config["timeout_s"],
                             body=body, binary=True)
        received = time.monotonic()
        camera_keys=(["observation.images."+name for name in self.config["cameras"]]
                     if self.config.get("cameras") else None)
        image, meta = decode_observation(packet,camera_keys)
        elapsed = time.monotonic() - before
        self.last_observation_timing = {
            "request_s": received - before, "decode_s": elapsed - (received - before),
            "round_trip_budget_exceeded": elapsed > self.config["max_round_trip_s"]}
        if self.observation_connection is not None:
            self.last_observation_timing.update(self.observation_connection.last_timing)
        if enforce_timing and elapsed > self.config["max_round_trip_s"]:
            raise HardwareError(f"观察往返/解码 {elapsed * 1000:.1f} ms 超出预算")
        if (meta.get("protocol") != PROTOCOL or meta.get("service_epoch") != self.health["service_epoch"]
                or meta.get("request_id") != rid or meta.get("clock_domain") != "laptop_monotonic"
                or type(meta.get("sequence")) is not int or meta["sequence"] <= self.sequence
                or type(meta.get("camera_frame_number")) is not int or meta["camera_frame_number"] <= self.frame):
            raise HardwareError("观察包身份、序号或相机帧无效")
        counts = feedback_counts(meta["raw_feedback"])
        if meta["state_counts"] != counts:
            raise HardwareError("观察包计数与原始反馈不一致")
        if camera_keys:
            details=meta.get("cameras")
            if not isinstance(details,dict) or set(details)!=set(self.config["cameras"]):
                raise HardwareError("部署观察缺少双相机时间信息")
            state_receive=meta.get("state_receive_monotonic_s")
            if (isinstance(state_receive,bool) or not isinstance(state_receive,(int,float))
                    or not math.isfinite(state_receive)):
                raise HardwareError("部署关节反馈时间戳无效")
            stamps=[]
            for name,cfg in self.config["cameras"].items():
                item=details[name]
                frame_number=item.get("frame_number")
                device_timestamp=item.get("device_timestamp_ms")
                receive_time=item.get("receive_monotonic_s")
                if (item.get("serial")!=cfg["serial"] or type(frame_number) is not int
                        or frame_number<=self.camera_frames.get(name,0)
                        or item.get("timestamp_domain")!=("aurora_device_clock" if cfg.get('model')=='Aurora930' else "timestamp_domain.global_time")
                        or isinstance(device_timestamp,bool) or not isinstance(device_timestamp,(int,float))
                        or not math.isfinite(device_timestamp)
                        or isinstance(receive_time,bool) or not isinstance(receive_time,(int,float))
                        or not math.isfinite(receive_time)):
                    raise HardwareError("部署双相机时间戳无效")
                stamps.append(receive_time)
                if abs(receive_time-state_receive)>self.config.get("max_pair_skew_s",.03):
                    raise HardwareError("image/feedback pairing exceeds configured limit")
            device_stamps=[details[name]["device_timestamp_ms"] for name in self.config["cameras"]]
            if (type(meta["camera_frame_number"]) is not int
                    or meta["camera_frame_number"]!=details["front"]["frame_number"]):
                raise HardwareError("部署主视角帧序号不匹配")
            if self.config.get('camera_pairing_clock')=='laptop_monotonic_receive':
                if meta.get('camera_pairing_clock')!='laptop_monotonic_receive':
                    raise HardwareError('Aurora部署包时钟域不匹配')
            elif max(device_stamps)-min(device_stamps)>self.config.get("max_pair_skew_s",.03)*1000:
                raise HardwareError("dual camera device timestamps exceed configured pairing limit")
            if max([*stamps,state_receive])-min([*stamps,state_receive])>self.config.get("max_pair_skew_s",.03):
                raise HardwareError("dual-camera/feedback span exceeds configured limit")
        self.frame, self.sequence = meta["camera_frame_number"], meta["sequence"]
        if camera_keys:
            self.camera_frames={name:details[name]["frame_number"] for name in self.config["cameras"]}
        return image, np.asarray(counts, dtype=np.float32), meta, elapsed

    def arm(self):
        self.arm_pending = True
        value = request(self.url, self.token, "/v1/deploy/arm", timeout=self.config["timeout_s"], body={"request_id": uuid4().hex})
        if value.get("ok") is not True or value.get("service_epoch") != self.health["service_epoch"]:
            raise HardwareError("授权响应不匹配")
        self.lease = value["lease"]
        self.arm_pending = False

    def send(self, action, meta):
        rid = uuid4().hex
        value = request(self.url, self.token, "/v1/deploy/command", timeout=self.config["timeout_s"],
                        body={"request_id": rid, "service_epoch": self.health["service_epoch"],
                              "lease": self.lease, "observation_token": meta["observation_token"],
                              "action": np.asarray(action).tolist()})
        if (value.get("ok") is not True or value.get("request_id") != rid
                or value.get("service_epoch") != self.health["service_epoch"]
                or value.get("sent_counts") != np.rint(action).astype(int).tolist()
                or value.get("wire_written") is not True):
            raise HardwareError("发送结果不匹配；不重试运动")
        return value

    def disarm(self):
        had_lease = self.lease is not None or self.arm_pending or self.reset_pending
        self.lease, self.arm_pending, self.reset_pending = None, False, False
        if had_lease:
            return request(self.url, self.token, "/v1/deploy/disarm", timeout=self.config["timeout_s"],
                           body={"request_id": uuid4().hex})

    def close(self):
        if self.observation_connection is not None:
            self.observation_connection.close()

    def reset_start(self, pose, digest, operation_id):
        if self.lease is not None or self.arm_pending or self.reset_pending:
            raise SafetyError("已有运动授权；先停止当前操作")
        local = self.health.get("initial_pose") or {}
        if (local.get("pose_sha256") != digest or local.get("pose_id") != pose["pose_id"]
                or local.get("target_counts") != pose["target_counts"]):
            raise SafetyError("本地初始位配置与服务器不一致；先更新本地部署包并重启")
        missing = []
        if self.health.get("local_motion_enabled") is not True:
            missing.append("本地连接未传 --enable-motion")
        if self.health.get("leader_off_declared") is not True:
            missing.append("本地连接未传 --leader-off")
        if (self.health.get("reset_io_qualified") is not True
                and self.health.get("commissioning_skipped") is not True):
            if not self.health.get("calibration_id"):
                missing.append("本地 calibration_id 为空")
            if self.health.get("safety",{}).get("validated_on_hardware") is not True:
                missing.append("本地 safety.validated_on_hardware 不是 true")
        if missing:
            raise SafetyError("回位未启动：" + "；".join(missing) +
                              "。可先在本地运行 tools/commission_factory.sh 完成低速回位I/O检查；不要仅为消除报错改标记。")
        self.reset_pending = True
        result = request(self.url,self.token,"/v1/deploy/reset/start",timeout=self.config["timeout_s"],
                         body={"request_id":operation_id,"service_epoch":self.health["service_epoch"],
                               "pose_id":pose["pose_id"],"pose_sha256":digest})
        return self._reset_result(result,operation_id)

    def reset_poll(self, operation_id):
        result = request(self.url,self.token,"/v1/deploy/reset/heartbeat",timeout=self.config["timeout_s"],
                         body={"request_id":uuid4().hex,"service_epoch":self.health["service_epoch"],
                               "operation_id":operation_id})
        return self._reset_result(result,operation_id)

    def _reset_result(self,result,operation_id):
        if (result.get("ok") is not True or result.get("service_epoch")!=self.health["service_epoch"]
                or result.get("operation_id")!=operation_id):
            raise HardwareError("初始位回位响应不匹配；不自动重试")
        self.last_reset_result = result
        return result

    def reset_cancel(self, operation_id):
        cancel_error = None
        try:
            return request(self.url,self.token,"/v1/deploy/reset/cancel",timeout=self.config["timeout_s"],
                           body={"request_id":uuid4().hex,"service_epoch":self.health["service_epoch"],
                                 "operation_id":operation_id})
        except Exception as exc:
            cancel_error = exc
        finally:
            # Also handles a lost /start response: disarm revokes any lease.
            revoked = self.disarm()
            if not isinstance(revoked,dict) or revoked.get("ok") is not True or revoked.get("armed",False) is not False:
                raise HardwareError("回位撤权响应无效，不能确认已停止发送")
        # A rejected start may not have created an operation. Successful disarm
        # is authoritative revocation even if operation-specific cancel failed.
        return {"ok":True,"cancel_confirmed":False,"disarm_confirmed":True,
                "cancel_error":type(cancel_error).__name__ + ": " + str(cancel_error)}


def return_to_initial_pose(client, pose, digest, keys, log):
    operation_id = uuid4().hex
    print(f"回到 episode {pose['source']['episode_index']} 第一帧，目标 count：",pose["target_counts"],
          "；包含夹爪，Enter/空格暂停。",flush=True)
    log.write(json.dumps({"event":"initial_pose_request","operation_id":operation_id,
                          "pose_sha256":digest,"target_counts":pose["target_counts"]}) + "\n")
    log.flush()
    if any(k in ("\n","\r"," ","q","Q","\x1b") for k in keys.poll()):
        return False
    before = time.monotonic()
    primary_error = None
    try:
        result = client.reset_start(pose,digest,operation_id)
        last_print = 0.
        while result["status"] == "running":
            if any(k in ("\n","\r"," ","q","Q","\x1b") for k in keys.poll()):
                print("\n已暂停回位，不进入模型执行。",flush=True)
                return False
            if time.monotonic()-before > pose["reset"]["timeout_s"]+2:
                raise SafetyError("回初始位等待超时；停止后续目标")
            result = client.reset_poll(operation_id)
            log.write(json.dumps({"event":"initial_pose_progress",**result}) + "\n")
            if time.monotonic()-last_print >= 1:
                print(f"回位 {result['elapsed_s']:.1f}s；实测 {result['state_counts']}；误差 {result['error_counts']}",flush=True)
                last_print = time.monotonic()
            time.sleep(.15)
        if result["status"] != "succeeded" or result.get("pose_reached") is not True:
            raise SafetyError("回初始位未完成，禁止模型执行："+str(result.get("reason")))
        print("初始位已由连续位置反馈确认；准备后续检查。",flush=True)
        return True
    except BaseException as exc:
        primary_error = exc
        log.write(json.dumps({"event":"initial_pose_error","operation_id":operation_id,
                              "error":type(exc).__name__+": "+str(exc)},ensure_ascii=False)+"\n")
        raise
    finally:
        if client.reset_pending:
            try:
                cleanup = client.reset_cancel(operation_id)
                if isinstance(cleanup,dict) and cleanup.get("cancel_confirmed") is False:
                    log.write(json.dumps({"event":"initial_pose_cancel_fallback",**cleanup},ensure_ascii=False)+"\n")
            except Exception as cleanup_error:
                detail = "回位清理/撤权未确认："+type(cleanup_error).__name__+": "+str(cleanup_error)
                log.write(json.dumps({"event":"initial_pose_cleanup_error","error":detail},ensure_ascii=False)+"\n")
                if primary_error is None:
                    raise HardwareError(detail) from cleanup_error
                print(detail+"；本地心跳过期后停止新目标，请现场检查。",flush=True)


def prepare_policy_test(client,policy,config,pose,digest,keys,log):
    """Every policy test must freshly return, then pass the original preflight."""
    if not return_to_initial_pose(client,pose,digest,keys,log):
        return False
    fps=config.get('fps',30)
    print(f"\n回位完成，进行30帧只读时序检查（目标 {fps}Hz）；此阶段不发送运动。")
    check = shadow_measure(client,policy,config,30,log)
    if not check["timing_ready"]:
        raise SafetyError(f"时序未达到{fps}Hz，禁止策略执行：" + json.dumps(check))
    if keys.poll():
        print("已取消执行。")
        return False
    return True


def propose(policy, image, state, config):
    before = time.monotonic()
    images=policy_images(image)
    chunk = np.asarray(policy.propose({**images,"observation.state": state}))
    elapsed = time.monotonic() - before
    count=getattr(policy,'policy_config',{}).get('chunk_size',config.get('prediction_frames',30))
    if chunk.shape != (count, 6) or not np.isfinite(chunk).all():
        raise HardwareError(f"模型输出应为有限的 [{count},6] 舵机计数")
    return chunk[0], elapsed


def policy_images(image):
    if not isinstance(image,dict):
        return {"observation.images.front":image}
    return {key if key.startswith("observation.images.") else "observation.images."+key:value
            for key,value in image.items()}


def summarize(rows, config):
    if not rows:
        return {"samples": 0, "motion_commands_sent": 0, "target_hz": config["fps"],
                "timing_ready": False, "note": "没有取得有效测量帧；不能执行"}
    cycle = np.array([r["cycle_s"] for r in rows])
    inference = np.array([r["inference_s"] for r in rows])
    observation = np.array([r["observation_s"] for r in rows])
    interval = np.diff([r["server_start_s"] for r in rows])
    ready = bool(len(rows) >= 30 and max(cycle) <= 1 / config["fps"]
                 and max(inference) <= config["max_inference_s"]
                 and max(observation) <= config.get("max_round_trip_s", .08)
                 and (not len(interval) or max(interval) <= config["max_cycle_s"]))
    result = {"samples": len(rows), "motion_commands_sent": 0,
            "cycle_p50_ms": float(np.median(cycle) * 1000),
            "cycle_p95_ms": float(np.percentile(cycle, 95) * 1000),
            "cycle_max_ms": float(cycle.max() * 1000),
            "inference_p95_ms": float(np.percentile(inference, 95) * 1000),
            "observation_round_trip_p95_ms": float(np.percentile([r["observation_s"] for r in rows], 95) * 1000),
            "observation_round_trip_max_ms": float(observation.max() * 1000),
            "observation_budget_ms": config.get("max_round_trip_s", .08) * 1000,
            "observation_budget_exceeded_samples": int(np.sum(observation > config.get("max_round_trip_s", .08))),
            "observed_loop_hz": float(1 / interval.mean()) if len(interval) else None,
            "target_hz": config["fps"], "timing_ready": ready,
            "note": "只读链路验收，不包含实际运动写入；不等于实机抓取验收"}
    for field in ("request_s", "decode_s", "response_headers_s", "response_body_s", "local_feedback_s", "local_camera_feedback_skew_s"):
        values = [r[field] for r in rows if field in r]
        if values:
            result[field.removesuffix("_s") + "_p95_ms"] = float(np.percentile(values,95) * 1000)
    return result


def shadow_measure(client, policy, config, samples, log):
    rows = []
    policy.reset()
    def observe_readonly():
        # Only server round-trip budget is diagnostic here. Network timeout,
        # packet identity, local feedback/pairing and all movement guards stay on.
        return client.observe(enforce_timing=False)
    def fail(exc, phase):
        result = summarize(rows, config)
        result.update(timing_ready=False, measurement_complete=False,
                      requested_samples=samples, error_phase=phase,
                      error=type(exc).__name__ + ": " + str(exc))
        result["local_service_revision"] = (getattr(client,"health",None) or {}).get("service_revision", "unknown")
        log.write(json.dumps({"event": "diagnostic_error", **result},ensure_ascii=False) + "\n")
        return result
    for _ in range(3):
        try:
            image, state, _, observation_s = observe_readonly()
            _, inference_s = propose(policy, image, state, config)
            log.write(json.dumps({"event":"warmup", "observation_s":observation_s,
                                  "inference_s":inference_s,"sent_action":None}) + "\n")
        except HardwareError as exc:
            return fail(exc, "warmup")
    for index in range(samples):
        start = time.monotonic()
        try:
            image, state, meta, observation_s = observe_readonly()
            action, inference_s = propose(policy, image, state, config)
        except HardwareError as exc:
            return fail(exc, "measurement")
        row = {"mode": "shadow", "step": index, "server_start_s": start,
               "state": state.tolist(), "proposal": action.tolist(), "observation_s": observation_s,
               "inference_s": inference_s, "cycle_s": time.monotonic() - start,
               "local_observation": meta, "sent_action": None}
        row.update(getattr(client,"last_observation_timing",{}))
        if all(name in meta for name in ("state_request_monotonic_s", "state_receive_monotonic_s", "camera_receive_monotonic_s")):
            row["local_feedback_s"] = meta["state_receive_monotonic_s"] - meta["state_request_monotonic_s"]
            row["local_camera_feedback_skew_s"] = abs(meta["state_receive_monotonic_s"] - meta["camera_receive_monotonic_s"])
        limits = client.health.get("safety", {})
        if all(name in limits for name in ("lower", "upper", "max_step")):
            delta = np.abs(np.rint(action) - state)
            binary = getattr(policy, 'metadata', {}).get('control_mode') == 'servo_counts_binary_gripper'
            axes = slice(0,5) if binary else slice(None)
            row["first_step_count_delta"] = delta.tolist()
            row["proposal_within_bounds"] = bool(np.all(action[axes] >= np.asarray(limits["lower"])[axes])
                and np.all(action[axes] <= np.asarray(limits["upper"])[axes]))
            row["proposal_within_feedback_step"] = bool(np.all(delta[axes] <= np.asarray(limits["max_step"])[axes]))
            if binary:
                row['gripper_closed_label'] = int(action[5])
                row['first_step_count_delta'] = delta[:5].tolist()
        log.write(json.dumps(row, allow_nan=False) + "\n")
        rows.append(row)
        time.sleep(max(0, 1 / config["fps"] - (time.monotonic() - start)))
    result = summarize(rows, config)
    result.update(measurement_complete=True, requested_samples=samples)
    result["local_service_revision"] = (getattr(client,"health",None) or {}).get("service_revision", "unknown")
    if "proposal_within_bounds" in rows[0]:
        result["proposal_within_bounds_fraction"] = float(np.mean([r["proposal_within_bounds"] for r in rows]))
        result["proposal_within_feedback_step_fraction"] = float(np.mean([r["proposal_within_feedback_step"] for r in rows]))
        result["proposal_step_p95_counts"] = np.percentile([r["first_step_count_delta"] for r in rows],95,axis=0).tolist()
    return result


def execute_trial(client, policy, config, keys, log, seconds):
    """Reobserve and use action[0] each step; never replay stale chunks."""
    if getattr(policy, 'metadata', {}).get('control_mode') == 'servo_counts_binary_gripper':
        raise ValueError('Binary gripper model must use bash run_act.sh --execute; raw-count command route is incompatible')
    policy.reset()
    count = 0
    previous = None
    try:
        client.arm()
        begin = time.monotonic()
        while time.monotonic() - begin < seconds:
            start = time.monotonic()
            if any(k in ("\n", "\r", " ", "q", "Q", "\x1b") for k in keys.poll()):
                break
            if previous is not None and start - previous > config["max_cycle_s"]:
                raise SafetyError("执行周期超时；停止发送后续命令")
            previous = start
            image, state, meta, observation_s = client.observe()
            action, inference_s = propose(policy, image, state, config)
            if inference_s > config["max_inference_s"] or time.monotonic() - start > config["max_cycle_s"]:
                raise SafetyError("推理/观察超时；未发送本步命令")
            if any(k in ("\n", "\r", " ", "q", "Q", "\x1b") for k in keys.poll()):
                break
            row = {"mode": "execute", "step": count, "server_start_s": start,
                   "state": state.tolist(), "requested_action": action.tolist(),
                   "inference_s": inference_s, "observation_s": observation_s,
                   "local_observation": meta, "send_outcome": "unknown"}
            log.write(json.dumps({**row, "stage": "send_attempt"}, allow_nan=False) + "\n")
            log.flush()
            result = client.send(action, meta)
            elapsed = time.monotonic() - start
            log.write(json.dumps({**row, "stage": "wire_written", "send_outcome": "wire_written",
                                  "result": result, "cycle_s": elapsed}, allow_nan=False) + "\n")
            count += 1
            if elapsed > config["max_cycle_s"]:
                raise SafetyError("含运动传输的周期超时；停止后续动作")
            time.sleep(max(0, 1 / config["fps"] - (time.monotonic() - start)))
        return count
    finally:
        client.disarm()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("doctor_or_run", choices=["doctor", "run", "reset"])
    parser.add_argument("--config", default="configs/deploy.factory.server.json")
    parser.add_argument("--device")
    parser.add_argument("--checkpoint")
    parser.add_argument("--samples", type=int, default=60)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--enable-motion", action="store_true")
    parser.add_argument("--reset", action="store_true",help="doctor 前先回初始位，需要 --enable-motion；默认 doctor 仍只读")
    parser.add_argument("--log")
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text())
    if args.device:
        config["device"] = args.device
    if args.checkpoint:
        config["checkpoint"] = args.checkpoint
    if args.seconds is not None:
        config["trial_seconds"] = args.seconds
    for name in ("max_inference_s", "max_round_trip_s", "max_cycle_s", "timeout_s", "trial_seconds"):
        value = config[name]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(name + " must be finite and positive")
    if config["fps"] not in (5,30) or args.samples < 1 or config["trial_seconds"] > 30:
        raise ValueError("expected configured 5/30 Hz, positive samples, trial <=30s")
    if (args.doctor_or_run == "reset" or args.reset) and not args.enable_motion:
        raise SafetyError("回初始位会移动机械臂，必须传 --enable-motion")
    if args.reset and args.doctor_or_run != "doctor":
        raise ValueError("--reset 只适用于 doctor；每次 E 测试已自动回位")
    pose_path = Path(args.config).resolve().parent / config["initial_pose_file"]
    pose,pose_digest = load_initial_pose(pose_path)
    policy = None
    if args.doctor_or_run != "reset":
        policy = load_policy(config)
        if args.doctor_or_run == 'run' and policy.metadata['control_mode'] == 'servo_counts_binary_gripper':
            raise ValueError('二值夹爪模型请用 bash run_act.sh --execute --reset --chunks 1')
    client = DeployClient(config)
    try:
        client.connect()
    except HardwareError as exc:
        client.close()
        print("连接未就绪：",exc,flush=True)
        return 2
    path = Path(args.log or ("outputs/deploy/" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:6] + ".jsonl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", buffering=1) as log:
        log.write(json.dumps({"event": "session", "checkpoint": str(Path(config["checkpoint"]).resolve()),
                              "checkpoint_sha256": hashlib.sha256((Path(config["checkpoint"]) / "policy.pt").read_bytes()).hexdigest() if policy is not None else None,
                              "service_epoch": client.health["service_epoch"], "fps": config['fps'],
                              "commissioning_skipped":client.health.get("commissioning_skipped",False),
                              "initial_pose_sha256":pose_digest}) + "\n")
        try:
            from .terminal import TerminalKeys
            if args.doctor_or_run == "reset" or args.reset:
                with TerminalKeys() as keys:
                    if not return_to_initial_pose(client,pose,pose_digest,keys,log):
                        return 2
                if args.doctor_or_run == "reset":
                    return 0
            if args.doctor_or_run == "doctor":
                result = shadow_measure(client, policy, config, args.samples, log)
                result["reset_before_measurement"] = args.reset
                if args.reset:
                    batches = client.last_reset_result["motion_batches_sent"]
                    result["reset_motion_batches_sent"] = batches
                    result["motion_commands_sent"] = batches
                    result["note"] = "回位阶段包含运动；后续测速只读。不是实机抓取验收。"
                print(json.dumps(result, ensure_ascii=False, indent=2))
                path.with_suffix(".summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
                print("诊断日志：", path)
                return 0 if result["timing_ready"] else 2
            print(f"P：只读预测；R：只读{config['fps']}Hz诊断；H：仅回初始位；E：先回初始位再短时测试；Enter/空格暂停；Q退出。")
            print("H/E需要显式运动授权；主臂必须关机，回位包含夹爪且没有避障。")
            with TerminalKeys() as keys:
                while True:
                    for key in keys.poll():
                        if key.lower() == "q":
                            return 0
                        try:
                            if key.lower() == "p":
                                image, state, _, observation_s = client.observe(enforce_timing=False)
                                action, elapsed = propose(policy, image, state, config)
                                print("\n实测：", state.astype(int).tolist(), "预测：", np.rint(action).astype(int).tolist(),
                                      f"观测 {observation_s*1000:.1f}ms；推理 {elapsed*1000:.1f}ms（只读，不代表时序通过）")
                            elif key.lower() == "r":
                                print("\n只读诊断60帧；链路慢时超过2秒，不发送运动。")
                                print(json.dumps(shadow_measure(client, policy, config, 60, log), ensure_ascii=False, indent=2))
                            elif key.lower() in ("h","e"):
                                if not args.enable_motion:
                                    raise SafetyError("本次未传 --enable-motion；只允许预测")
                                if key.lower() == "h":
                                    return_to_initial_pose(client,pose,pose_digest,keys,log)
                                    continue
                                if not prepare_policy_test(client,policy,config,pose,pose_digest,keys,log):
                                    continue
                                print(f"开始执行，最多{config['trial_seconds']:g}秒；Enter/空格暂停。")
                                n = execute_trial(client, policy, config, keys, log, config["trial_seconds"])
                                print(f"\n已暂停，发送{n}组目标；下次 E 会先重新回初始位。")
                        except Exception as exc:
                            log.write(json.dumps({"event": "error", "error": type(exc).__name__ + ": " + str(exc)}) + "\n")
                            print("\n已停止：", exc, "\n未自动重试运动；本地详细原因见本地审计日志。")
                    time.sleep(.02)
        except HardwareError as exc:
            log.write(json.dumps({"event":"session_error","error":str(exc)},ensure_ascii=False)+"\n")
            print("已停止：",exc,"\n诊断日志：",path,flush=True)
            return 2
        finally:
            try:
                client.disarm()
            finally:
                client.close()


def load_policy(config):
    print('加载 ACT 依赖与权重：'+str(config['checkpoint'])+'；设备='+str(config['device']), flush=True)
    from .policy import ACTInference
    import threading
    loading=threading.Event()
    started=time.monotonic()
    def import_progress():
        while not loading.wait(30):
            print(f'ACT 加载：仍在导入 PyTorch（已等待 {time.monotonic()-started:.0f}s）；'
                  '此阶段尚未连接机械臂。',flush=True)
    progress_thread=threading.Thread(target=import_progress,name='act-import-progress',daemon=True)
    print('ACT 加载：导入 PyTorch 动态库；首次读取或磁盘繁忙时可能较慢。',flush=True)
    progress_thread.start()
    try:
        import torch
    finally:
        loading.set()
        progress_thread.join(timeout=1)
    print(f'ACT 加载：PyTorch 导入完成，耗时 {time.monotonic()-started:.1f}s。',flush=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    policy = ACTInference(config["checkpoint"], device=config["device"], expected_fps=config['fps'],
                          expected_image_shape=(480, 640, 3),
                          expected_control_mode=config.get('expected_control_mode', 'servo_counts'),
                          progress=lambda message: print('ACT 加载：'+message, flush=True))
    configured=["observation.images."+name for name in config.get("cameras",{})] or ["observation.images.front"]
    if policy.metadata["camera_keys"]!=configured:
        raise ValueError(f"checkpoint views {policy.metadata['camera_keys']} differ from deployment {configured}")
    recorded = policy.metadata.get("provenance", {}).get("camera", {})
    if config.get("cameras"):
        recorded_cameras=policy.metadata.get("provenance",{}).get("cameras",{})
        if any(recorded_cameras.get(name,{}).get("serial")!=cfg["serial"]
               or recorded_cameras.get(name,{}).get("mount")!=cfg["mount"]
               for name,cfg in config["cameras"].items()):
            raise ValueError("checkpoint dual-camera identity/mount differs from deployment")
    elif recorded.get("serial") != config["camera_serial"] or recorded.get("mount") != config["camera_mount"]:
        raise ValueError("checkpoint camera identity/mount differs from deployment")
    print('ACT 权重就绪；实际设备='+str(policy.device)+'；视角='+str(configured), flush=True)
    return policy


if __name__ == "__main__":
    raise SystemExit(main())
