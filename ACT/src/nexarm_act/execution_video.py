"""Server-side continuous camera recording, independent of robot control requests."""
from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import threading
import time
from uuid import uuid4

import numpy as np

from .factory_control import PROTOCOL
from .remote_wire import request
from .video_wire import decode_video_frame


class PairedVideoWriter:
    """One H.264 MP4 per view; shared variable-rate PTS retain real time gaps."""

    def __init__(self, directory, names, fps, *, context=None):
        import av

        self.av = av
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.names, self.fps = tuple(names), fps
        self.context = context or {}
        self.outputs = {}
        self.count = 0
        self.origin = self.last_stamp = None
        self.last_pts = -1
        self.gaps = 0
        self.closed = False
        self.summary = None
        self.time_base = Fraction(1, 90000)
        self.frames = (self.directory / 'frames.jsonl').open('x', buffering=1)
        try:
            for name in self.names:
                output = av.open(str(self.directory / f'{name}.mp4'), mode='w')
                self.outputs[name] = (output, None)
                stream = output.add_stream('libx264', rate=fps)
                stream.width, stream.height, stream.pix_fmt = 640, 480, 'yuv420p'
                stream.time_base = self.time_base
                stream.codec_context.time_base = self.time_base
                stream.codec_context.thread_count = 1
                stream.options = {'crf': '20', 'preset': 'ultrafast', 'tune': 'zerolatency'}
                self.outputs[name] = (output, stream)
        except BaseException:
            self.close(status='failed', error='video encoder initialization failed')
            raise

    def write(self, images, metadata):
        if set(images) != set(self.names):
            raise ValueError('video camera set differs from deployment configuration')
        stamp = metadata['capture_monotonic_s']
        if (isinstance(stamp, bool) or not isinstance(stamp, (int, float)) or not math.isfinite(stamp)
                or self.last_stamp is not None and stamp <= self.last_stamp):
            raise ValueError('video capture timestamps must strictly increase')
        for image in images.values():
            if image.dtype != np.uint8 or image.shape != (480, 640, 3):
                raise ValueError('video requires RGB uint8 [480,640,3]')
        origin = stamp if self.origin is None else self.origin
        pts = round((stamp - origin) / self.time_base)
        if pts <= self.last_pts:
            raise ValueError('video timestamps are too close to encode')
        gap = 0 if self.last_stamp is None else stamp - self.last_stamp
        for name, (output, stream) in self.outputs.items():
            frame = self.av.VideoFrame.from_ndarray(images[name], format='rgb24')
            frame.pts, frame.time_base = pts, self.time_base
            for packet in stream.encode(frame):
                output.mux(packet)
        self.frames.write(json.dumps({
            'index': self.count, 'video_time_s': float(pts * self.time_base),
            'gap_s': gap, 'gap_exceeds_period': gap > 1.5 / self.fps,
            'server_receive_monotonic_s': time.monotonic(), **metadata,
        }, allow_nan=False) + '\n')
        self.origin, self.last_stamp, self.last_pts = origin, stamp, pts
        self.gaps += int(gap > 1.5 / self.fps)
        self.count += 1

    def close(self, *, status='completed', error=None):
        if self.closed:
            return self.summary
        self.closed = True
        errors = []
        for output, stream in self.outputs.values():
            try:
                if stream is not None:
                    for packet in stream.encode():
                        output.mux(packet)
            except Exception as exc:
                errors.append(str(exc))
            finally:
                try:
                    output.close()
                except Exception as exc:
                    errors.append(str(exc))
        self.frames.close()
        self.summary = {
            'status': 'failed' if error or errors else 'completed',
            'execution_status': status,
            'error': error or ('; '.join(errors) if errors else None),
            'directory': str(self.directory), 'frames_per_view': self.count,
            'gaps_exceeding_period': self.gaps,
            'target_fps': self.fps, 'variable_frame_rate': True,
            'time_base': str(self.time_base),
            'capture_start_monotonic_s': self.origin, 'capture_end_monotonic_s': self.last_stamp,
            'capture_span_s': 0 if self.count < 2 else self.last_stamp - self.origin,
            'videos': {name: str(self.directory / f'{name}.mp4') for name in self.names},
            'timing': str(self.directory / 'frames.jsonl'),
            **self.context,
            'note': 'Paired camera samples only; no joint feedback queries. Gaps retain original timestamps; no synthetic frames.',
        }
        (self.directory / 'recording.json').write_text(json.dumps(self.summary, indent=2) + '\n')
        return self.summary


class ExecutionVideo:
    def __init__(self, config, health, directory, *, execution_log=None):
        capability = health.get('execution_video', {})
        if not capability.get('supported') or capability.get('transport') != 'jpeg-q85':
            raise RuntimeError('请更新本地双视角部署包至 v8；录像需要 jpeg-q85 传输，旧原始RGB录像可能阻塞心跳')
        self.config, self.health = config, health
        self.names = list(config.get('cameras') or {'front': {}})
        self.writer = PairedVideoWriter(directory, self.names, config['fps'], context={
            'execution_log': str(execution_log) if execution_log else None,
            'checkpoint': config.get('checkpoint'),
        })
        self.stop_event = threading.Event()
        self.ready = threading.Event()
        self.thread = None
        self.error = None
        self.last_frames = {name: -1 for name in self.names}

    def start(self, url, token):
        def capture():
            try:
                while not self.stop_event.is_set():
                    rid = uuid4().hex
                    payload = request(url, token, '/v1/deploy/video-frame', timeout=2, binary=True,
                                      body={'request_id': rid, 'after_frame': self.last_frames['front']})
                    images, meta = decode_video_frame(payload, self.names)
                    if (meta.get('request_id') != rid or meta.get('protocol') != PROTOCOL
                            or meta.get('service_epoch') != self.health['service_epoch']
                            or meta.get('clock_domain') != 'laptop_monotonic'
                            or set(meta.get('cameras', {})) != set(self.names)):
                        raise ValueError('video frame session identity mismatch')
                    for name in self.names:
                        item = meta['cameras'][name]
                        if (type(item.get('frame_number')) is not int
                                or item['frame_number'] <= self.last_frames[name]
                                or self.config.get('cameras') and item.get('serial') != self.config['cameras'][name]['serial']):
                            raise ValueError('video frame cursor or camera identity mismatch')
                    self.writer.write(images, meta)
                    self.last_frames = {name: meta['cameras'][name]['frame_number'] for name in self.names}
                    self.ready.set()
            except Exception as exc:
                self.error = type(exc).__name__ + ': ' + str(exc)
                self.ready.set()

        self.thread = threading.Thread(target=capture, name='act-execution-video', daemon=True)
        self.thread.start()
        if not self.ready.wait(5) or self.error:
            result = self.close(status='failed')
            raise RuntimeError('执行录像无法启动：' + str(result['error'] or 'first video frame timed out'))

    def close(self, *, status='completed'):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
        return self.writer.close(status=status, error=self.error)
