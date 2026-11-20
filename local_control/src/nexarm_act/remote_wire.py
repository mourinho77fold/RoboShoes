"""Bounded loopback HTTP and lossless RGB/count observation packets."""
from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
import ipaddress
import json
from pathlib import Path
import stat
import struct
from urllib.parse import urlsplit
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
import zipfile

import numpy as np
from PIL import Image

from .hardware import HardwareError

PROTOCOL = "nexarm-factory-observation-v1"
MAX_PACKET = 8 * 1024 * 1024
MAX_BATCH = 32 * 1024 * 1024
MAX_BATCH_FRAMES = 12


def feedback_counts(feedback):
    if not isinstance(feedback, dict) or feedback.get("command") != 11 or feedback.get("servo_units") != "raw_counts":
        raise HardwareError("需要 command 11 的原始反馈；旧位姿接口不能替代六路 count")
    counts = feedback.get("servo_positions")
    if not isinstance(counts, list) or len(counts) != 6 or any(type(v) is not int or not 0 <= v <= 4096 for v in counts):
        raise HardwareError("反馈缺少有效的六路原始 count")
    try:
        raw = bytes.fromhex(feedback["raw_args_hex"])
        if len(raw) < 24 or list(struct.unpack_from("<6h", raw, 12)) != counts:
            raise ValueError
    except (KeyError, ValueError, TypeError):
        raise HardwareError("count 与原始反馈包不一致") from None
    return counts


def base_url(value):
    try:
        parsed = urlsplit(value)
        host = parsed.hostname
        loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
        valid = (parsed.scheme == "http" and loopback and parsed.port != 0
                 and not parsed.username and not parsed.password
                 and parsed.path in ("", "/") and not parsed.query and not parsed.fragment)
    except (ValueError, TypeError):
        valid = False
    if not valid:
        raise HardwareError("需要 SSH 隧道的 loopback HTTP 根地址")
    return value.rstrip("/")


def valid_token(token):
    if not isinstance(token, str) or not token or not token.isascii() or any(ord(c) < 33 or c.isspace() for c in token):
        raise HardwareError("需要非空 ASCII bearer token")
    return token


def token_file(path):
    path = Path(path).expanduser()
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > 4096 or info.st_mode & 0o077:
        raise HardwareError("token 须为私有普通文件（权限 600，不超过 4096 字节）")
    return valid_token(path.read_text(encoding="ascii").strip())


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise HardwareError("观察接口禁止 HTTP 重定向")


def request(url, token, path, *, timeout=5.0, body=None, binary=False, batch=False):
    """No retries, redirects or proxies. Callers select fixed read-only routes."""
    url, token = base_url(url), valid_token(token)
    data = None if body is None else json.dumps(body, allow_nan=False).encode()
    req = Request(url + path, data=data, headers={"Authorization": "Bearer " + token,
                  "Content-Type": "application/json"})
    try:
        with build_opener(ProxyHandler({}), NoRedirect()).open(req, timeout=timeout) as response:
            expected = "application/zip" if binary else "application/json"
            limit = (MAX_BATCH if batch else MAX_PACKET) if binary else 65536
            if response.status != 200 or response.headers.get_content_type() != expected:
                raise HardwareError("观察接口状态或 Content-Type 不符")
            payload = response.read(limit + 1)
            if len(payload) > limit:
                raise HardwareError("观察接口响应过大")
    except HTTPError as exc:
        safe_errors = {
            "camera_start_failed": "本地相机启动/帧率验收失败；具体原因见本地 camera.log",
            "RuntimeError": "本地相机采集运行失败；具体原因见本地 camera.log",
            "capture_spool_disk_full": "本地临时缓存磁盘空间不足",
            "capture_read_failed": "本地相机或机械臂反馈读取失败",
            "capture_stream_drained": "本地采样已停止且缓存已取完",
            "dual_camera_pair_skew": "两相机无法在30ms内匹配新帧",
            "dual_camera_feedback_skew": "两相机图像与同一关节反馈时间差超过30ms",
            "dual_camera_global_time_required": "双相机需要RealSense global_time时间戳",
        }
        try:
            error = json.loads(exc.read(4096)).get("error")
        except (OSError, ValueError, AttributeError):
            error = None
        finally:
            exc.close()
        if path.startswith("/v1/deploy/") and isinstance(error, str):
            # Only the purpose-built deployment service emits this field.
            # Do not echo arbitrary HTTP exceptions/headers or credential text.
            allowed = ("target", "tracking", "local", "inactive", "service", "observation", "deadline",
                       "feedback", "serial", "camera", "image/feedback", "already", "invalid", "raw-count", "pi ", "action ", "ACT ")
            if len(error) <= 240 and error.isascii() and error.startswith(allowed):
                safe_errors[error] = error
        detail = safe_errors.get(error, "本地观察服务返回错误") if isinstance(error, str) else "本地观察服务返回错误"
        if (path.startswith('/v1/deploy/') and isinstance(error, str)
                and error in ("(5, 'Input/output error')", "[Errno 5] Input/output error")):
            detail = '机械臂串口 I/O 错误（errno 5）；USB 可能已断开或重新枚举，需重启本地设备服务以重新打开串口'
        raise HardwareError(f"{detail}：{path} (HTTP {exc.code})") from None
    except OSError as exc:
        raise HardwareError(f"观察接口请求失败：{path} ({type(exc).__name__})") from None
    if binary:
        return payload
    try:
        return json.loads(payload)
    except (ValueError, UnicodeError):
        raise HardwareError("观察接口 JSON 无效") from None


def encode_packet(image, metadata):
    images = image if isinstance(image, dict) else {"rgb": image}
    if not images or any(name not in ("rgb", "front", "wrist") for name in images):
        raise HardwareError("invalid observation camera names")
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, rgb in images.items():
            png = io.BytesIO()
            Image.fromarray(rgb).save(png, format="PNG", compress_level=1)
            archive.writestr(name + ".png", png.getvalue())
        archive.writestr("metadata.json", json.dumps(metadata, allow_nan=False))
    value = output.getvalue()
    if len(value) > MAX_PACKET:
        raise HardwareError("观察包超过大小限制")
    return value


def decode_packet(payload, shape):
    shapes = shape if isinstance(shape, dict) else {"rgb": shape}
    try:
        if len(payload) > MAX_PACKET:
            raise ValueError
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            entries = archive.infolist()
            expected = {name + ".png" for name in shapes} | {"metadata.json"}
            if len(entries) != len(expected) or {e.filename for e in entries} != expected:
                raise ValueError
            if any(e.file_size > MAX_PACKET or e.flag_bits & 1 for e in entries):
                raise ValueError
            if archive.getinfo("metadata.json").file_size > 65536:
                raise ValueError
            meta = json.loads(archive.read("metadata.json"))
            images = {}
            for name, dimensions in shapes.items():
                with Image.open(io.BytesIO(archive.read(name + ".png"))) as image:
                    if image.format != "PNG" or image.mode != "RGB" or image.size != (dimensions[1], dimensions[0]):
                        raise ValueError
                    rgb = np.asarray(image).copy()
                if rgb.dtype != np.uint8 or rgb.shape != tuple(dimensions):
                    raise ValueError
                images[name] = rgb
        if not isinstance(meta, dict):
            raise ValueError
    except (ValueError, KeyError, OSError, zipfile.BadZipFile, RuntimeError):
        raise HardwareError("RGB/反馈观察包无效或超限") from None
    return (images if isinstance(shape, dict) else images["rgb"]), meta


def encode_batch(samples, request_id):
    """Batch lossless packets; network/encoding never paces device acquisition."""
    if not 1 <= len(samples) <= MAX_BATCH_FRAMES:
        raise HardwareError("invalid observation batch length")
    output = io.BytesIO()
    def encode(sample):
        image, metadata = sample
        return encode_packet(image, {**metadata, "request_id": request_id})
    with ThreadPoolExecutor(max_workers=4) as pool:
        packets = list(pool.map(encode, samples))
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for index, packet in enumerate(packets):
            archive.writestr(f"{index:02d}.zip", packet)
    payload = output.getvalue()
    if len(payload) > MAX_BATCH:
        raise HardwareError("observation batch too large")
    return payload


def decode_batch(payload, shape):
    try:
        if len(payload) > MAX_BATCH:
            raise ValueError
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            entries = archive.infolist()
            if not 1 <= len(entries) <= MAX_BATCH_FRAMES:
                raise ValueError
            expected = [f"{i:02d}.zip" for i in range(len(entries))]
            if [e.filename for e in entries] != expected or any(e.file_size > MAX_PACKET or e.flag_bits & 1 for e in entries):
                raise ValueError
            return [decode_packet(archive.read(name), shape) for name in expected]
    except (ValueError, OSError, zipfile.BadZipFile, RuntimeError):
        raise HardwareError("RGB/反馈批次无效或超限") from None
