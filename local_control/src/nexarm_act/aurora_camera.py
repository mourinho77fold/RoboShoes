"""Serial-pinned Aurora930 RGB stream via the supplier SDK; no UVC fallback."""
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time

import numpy as np
from .hardware import AdvisoryLock, CameraFrame, HardwareError


def aurora_inventory():
    devices=[]
    for p in Path('/sys/bus/usb/devices').iterdir():
        try:
            if (p/'idVendor').read_text().strip()!='3251' or (p/'idProduct').read_text().strip()!='1930':continue
            node='/dev/bus/usb/%03d/%03d' % (int((p/'busnum').read_text()),int((p/'devnum').read_text()))
            devices.append({'name':'Aurora930','serial_number':(p/'serial').read_text().strip(),
                'usb_node':node,'read_write_access':os.access(node,os.R_OK|os.W_OK)})
        except (FileNotFoundError,PermissionError):continue
    return {'devices':devices}


def decode_nv12(payload,width=640,height=400):
    import cv2
    if len(payload)!=width*height*3//2:raise HardwareError('Aurora NV12 payload size mismatch')
    rgb=cv2.cvtColor(np.frombuffer(payload,np.uint8).reshape(height*3//2,width),cv2.COLOR_YUV2RGB_NV12)
    # Preserve all pixels and aspect ratio; never crop the gripper from the image.
    output=np.zeros((480,640,3),np.uint8);output[40:440]=rgb
    return output


class AuroraCamera:
    def __init__(self,config):
        self.serial=config['serial'];self.width=640;self.height=480
        self.fps=int(config.get('fps',10));self.native_width=640;self.native_height=400
        self.timestamp_domain='aurora_device_clock'
        self.helper=Path(config.get('helper') or os.environ.get('AURORA_RGB_HELPER',Path(__file__).resolve().parents[2]/'native/aurora_rgb_stream'))
        self._lock=AdvisoryLock('aurora:'+self.serial)
        self._process=None;self._thread=None;self._pipe=None;self._log=None
        self._condition=threading.Condition();self._frames=deque(maxlen=90)
        self._error=None;self._last=-1

    def start(self):
        if self._process is not None:return self
        matches=[d for d in aurora_inventory()['devices'] if d['serial_number']==self.serial]
        if len(matches)!=1:raise HardwareError('Required Aurora930 serial not connected: '+self.serial)
        if not matches[0]['read_write_access']:
            raise HardwareError('Aurora USB permission missing; run locally: sudo setfacl -m u:'+os.environ.get('USER','liuyutong')+':rw '+matches[0]['usb_node'])
        if not self.helper.is_file():raise HardwareError('Aurora RGB helper missing; run bash tools/setup_aurora.sh')
        import cv2
        cv2.setNumThreads(1)  # Small NV12 frames; avoid a large competing CPU worker pool.
        self._lock.acquire()
        self._error=None;self._last=-1;self._frames.clear()
        read_fd,write_fd=os.pipe()
        try:
            self._log=tempfile.TemporaryFile(mode='w+b')
            self._process=subprocess.Popen([str(self.helper),self.serial,str(write_fd)],pass_fds=(write_fd,),stdout=self._log,stderr=self._log)
            os.close(write_fd);write_fd=None
            self._pipe=os.fdopen(read_fd,'rb');read_fd=None
            self._thread=threading.Thread(target=self._reader,daemon=True,name='aurora-rgb');self._thread.start()
            self.read()
            self._validate_cadence()
            return self
        except BaseException:
            self.close();raise
        finally:
            if write_fd is not None:os.close(write_fd)
            if read_fd is not None:os.close(read_fd)

    def _validate_cadence(self):
        # The SDK exposes no RGB FPS setter. Measure rather than treating a
        # configured number as proof of the actual hardware rate.
        frames=[self.read_next() for _ in range(12)]
        periods=np.diff([f.device_timestamp_ms for f in frames])/1000
        if (not np.all(periods>0) or abs(float(np.median(periods))-1/self.fps)>.015
                or abs(float(np.mean(periods))-1/self.fps)>.015 or np.max(periods)>.15):
            raise HardwareError('Aurora RGB native cadence differs from required 10FPS: '+str(periods.tolist()))
        self.measured_native_fps=float(1/np.mean(periods))

    def _reader(self):
        try:
            previous=-1
            while True:
                line=self._pipe.readline(2048)
                if not line:raise HardwareError('Aurora SDK stream exited')
                meta=json.loads(line)
                if (meta['serial']!=self.serial or meta['format']!='NV12' or meta['bytes']!=384000
                        or meta['width']!=640 or meta['height']!=400):raise HardwareError('Aurora stream identity/layout mismatch')
                parts=[];remaining=meta['bytes']
                while remaining:
                    block=self._pipe.read(remaining)
                    if not block:raise HardwareError('Aurora truncated RGB payload')
                    parts.append(block);remaining-=len(block)
                if meta['index']<=previous:raise HardwareError('Aurora frame counter repeated or reset')
                previous=meta['index']
                frame=CameraFrame(decode_nv12(b''.join(parts)),meta['received_s'],float(meta['timestamp_ms']),self.timestamp_domain,meta['index'])
                with self._condition:self._frames.append(frame);self._condition.notify_all()
        except Exception as exc:
            with self._condition:self._error=exc;self._condition.notify_all()

    def _next(self,latest=False):
        deadline=time.monotonic()+8
        with self._condition:
            while True:
                if self._error:
                    detail=''
                    if self._log:
                        self._log.seek(0);detail=self._log.read()[-1500:].decode(errors='replace')
                    raise HardwareError(str(self._error)+'; '+detail) from self._error
                frames=[f for f in self._frames if f.frame_number>self._last]
                if frames:
                    frame=frames[-1] if latest else frames[0];self._last=frame.frame_number
                    if time.monotonic()-frame.capture_monotonic_s>.15:continue
                    return frame
                remaining=deadline-time.monotonic()
                if remaining<=0:raise HardwareError('Aurora frame wait timed out')
                self._condition.wait(remaining)

    def read(self):
        # After idle, discard the queued baseline and wait for a new exposure.
        with self._condition:
            if self._frames:self._last=max(self._last,self._frames[-1].frame_number)
        return self._next(latest=True)
    def read_next(self):return self._next()

    def close(self):
        if self._process is not None:
            self._process.terminate()
            try:self._process.wait(timeout=3)
            except subprocess.TimeoutExpired:self._process.kill();self._process.wait(timeout=3)
        if self._thread is not None:self._thread.join(timeout=3)
        if self._pipe:self._pipe.close()
        if self._log:self._log.close()
        self._process=None;self._thread=None;self._pipe=None;self._log=None
        self._lock.release()
