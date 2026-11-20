"""Local, operator-driven +/-8-count checks; qualifies slow reset I/O only."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time
from uuid import uuid4

import numpy as np

from .factory_control import FactorySerial, position_frames, validated_limits
from .hardware import HardwareError, SafetyError
from .remote_wire import feedback_counts

STEP = 8
SPEED = 50
ACCELERATION = 5


def binding(config):
    value = {"port":str(Path(config["robot"]["port"]).expanduser().resolve()),
             "lower":config["safety"]["lower"],"upper":config["safety"]["upper"],
             "max_step":config["safety"]["max_step"],
             "max_tracking_error":config["safety"]["max_tracking_error"],
             "max_velocity_counts_s":config["safety"]["max_velocity_counts_s"],
             "max_feedback_s":config["safety"]["max_feedback_s"],"control_mode":config["control_mode"]}
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def reset_io_qualified(config):
    """A successful local check does not authorize the ACT policy settings."""
    record = config.get("reset_io_validation",{})
    if (not isinstance(record,dict) or record.get("scope") != "initial_pose_only"
            or record.get("binding_sha256") != binding(config)):
        return False
    try:
        data = Path(record["report_path"]).read_bytes()
        report = json.loads(data)
        return (hashlib.sha256(data).hexdigest() == record["report_sha256"]
                and report.get("scope") == "initial_pose_only"
                and report.get("complete") is True and report.get("operator_confirmed") is True
                and report.get("binding_sha256") == binding(config)
                and report.get("speed_field") == SPEED and report.get("acceleration_field") == ACCELERATION
                and {tuple(item) for item in report.get("passed_axis_directions",[])}
                    == {(axis,direction) for axis in range(1,7) for direction in (-1,1)})
    except (OSError,ValueError,TypeError,KeyError):
        return False


class CommissionSession:
    def __init__(self,config,transport,*,enabled=False,leader_off=False,clock=time.monotonic,sleep=time.sleep):
        self.config,self.transport,self.clock,self.sleep = config,transport,clock,sleep
        self.limits = validated_limits(config)
        self.enabled,self.leader_off = enabled,leader_off
        self.baseline = None
        self.passed = set()
        self.results = []
        self.fault = None

    def read(self):
        start = self.clock()
        state = np.asarray(feedback_counts(self.transport.feedback()),dtype=float)
        if self.clock()-start > self.config["safety"]["max_feedback_s"]:
            raise HardwareError("feedback exceeded commissioning deadline")
        if np.any(state<self.limits["lower"]) or np.any(state>self.limits["upper"]):
            raise SafetyError("measured state outside operator-approved limits")
        return state

    def jog(self,axis,direction,log):
        if not self.enabled or not self.leader_off:
            raise SafetyError("commissioning requires --enable-motion --leader-off")
        if self.fault:
            raise SafetyError("commissioning fault latched; inspect device and restart")
        if type(axis) is not int or not 1<=axis<=6 or direction not in (-1,1):
            raise ValueError("axis must be 1..6, direction +/-1")
        if self.limits["max_step"][axis-1]<STEP:
            raise SafetyError("configured max_step is smaller than commissioning step")
        if (self.config['robot']['speed_field']<SPEED or self.config['robot']['acceleration_field']<ACCELERATION
                or self.limits['max_velocity_counts_s'][axis-1]<SPEED):
            raise SafetyError("commissioning defaults exceed existing configured speed limits")
        current = self.read()
        if self.baseline is None:
            self.baseline = current.copy()
        target = current.copy();target[axis-1] += STEP*direction
        if np.any(target<self.limits["lower"]) or np.any(target>self.limits["upper"]):
            raise SafetyError("commissioning target outside configured limits")
        if np.any(np.abs(target-self.baseline)>32):
            raise SafetyError("commissioning session limited to +/-32 counts around its starting pose")
        payload = position_frames(target,SPEED,ACCELERATION)[(axis-1)*14:axis*14]
        def audit(event,**values):
            log.write(json.dumps({"event":event,"local_monotonic_s":self.clock(),**values},allow_nan=False)+"\n")
            log.flush()
        try:
            # Refresh the measured starting point after durable audit I/O too.
            audit("commission_send_attempt",axis=axis,direction=direction,before=current.tolist(),target=target.tolist())
            try:
                fd = log.fileno()
            except (io.UnsupportedOperation, AttributeError):
                fd = None
            if fd is not None:
                os.fsync(fd)
            fresh=self.read()
            if np.any(np.abs(fresh-current)>2):
                raise SafetyError("state changed before commissioning write; no movement sent")
            self.transport.write(payload,deadline=self.clock()+self.config["safety"]["max_feedback_s"])
            audit("commission_wire_written",axis=axis,controller_acknowledged=False)
            deadline = self.clock()+2
            stable=0
            while self.clock()<deadline:
                self.sleep(.05)
                actual=self.read()
                delta=actual-current
                if np.any(np.abs(delta[np.arange(6)!=axis-1])>5):
                    raise SafetyError("another joint changed during single-axis check")
                if abs(delta[axis-1])>STEP+4 or delta[axis-1]*direction < -2:
                    raise SafetyError("unexpected joint direction or overshoot")
                stable=stable+1 if abs(actual[axis-1]-target[axis-1])<=2 and delta[axis-1]*direction>=STEP-2 else 0
                if stable>=3:
                    result={"axis":axis,"direction":direction,"before":current.tolist(),"target":target.tolist(),
                            "after":actual.tolist(),"delta":delta.tolist(),"passed":True}
                    self.passed.add((axis,direction));self.results.append(result)
                    audit("commission_feedback_passed",**result)
                    return result
            raise SafetyError("joint did not settle within 2 seconds; no automatic retry")
        except BaseException as exc:
            self.fault=type(exc).__name__+": "+str(exc)
            audit("commission_failed",error=self.fault)
            raise

    def save(self,path,config_path,original,operator):
        if self.fault or self.passed!={(axis,direction) for axis in range(1,7) for direction in (-1,1)}:
            raise SafetyError("all six axes require both directions without faults before finish")
        config_path=Path(config_path)
        if config_path.read_bytes()!=original:
            raise SafetyError("site configuration changed during check; refusing to overwrite")
        report={"schema_version":1,"scope":"initial_pose_only","complete":True,"operator_confirmed":True,
                "operator":operator,"checked_at":time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                "binding_sha256":binding(self.config),"speed_field":SPEED,"acceleration_field":ACCELERATION,
                "passed_axis_directions":sorted(self.passed),"results":self.results,
                "limitations":["single-pose small-excursion I/O check","no collision validation","not ACT qualification","no automated physical-stop validation"]}
        path=Path(path).resolve()
        with path.open('x') as stream:
            stream.write(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
            stream.flush();os.fsync(stream.fileno())
        updated=dict(self.config)
        updated['reset_io_validation']={"scope":"initial_pose_only","binding_sha256":binding(self.config),
                                      "report_path":str(path),"report_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
        backup=config_path.with_name(config_path.name+'.bak-'+uuid4().hex[:12])
        with backup.open('xb') as stream:stream.write(original)
        temporary=config_path.with_name(config_path.name+'.tmp-'+uuid4().hex[:12])
        with temporary.open('x') as stream:
            stream.write(json.dumps(updated,ensure_ascii=False,indent=2)+"\n")
            stream.flush();os.fsync(stream.fileno())
        temporary.replace(config_path)
        return report,backup


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/deploy.factory.local.json')
    parser.add_argument('--enable-motion',action='store_true')
    parser.add_argument('--leader-off',action='store_true')
    parser.add_argument('--operator',required=True)
    args=parser.parse_args(argv)
    if not args.enable_motion or not args.leader_off:
        raise SafetyError('小步验收必须显式传 --enable-motion --leader-off')
    path=Path(args.config).resolve();original=path.read_bytes();config=json.loads(original)
    output=path.parent.parent/'outputs/commissioning';output.mkdir(parents=True,exist_ok=True)
    name=time.strftime('%Y%m%d-%H%M%S')+'-'+uuid4().hex[:8]
    serial=FactorySerial(config['robot'])
    try:
        serial.connect()
        session=CommissionSession(config,serial,enabled=True,leader_off=True)
        print('仅测试原厂串口接口：每条命令只动指定关节8 count，速度50；不会自动回位。')
        print('先清空路径、取下夹持物，关闭主臂并确认已知物理停止方式。USB启动顺序沿用现场已验证方式。')
        print('输入 state 查看；1+ / 1- 测第1轴正/反方向，依次到6轴；q退出。每次先观察再继续。')
        print('完成全部12项后，输入 finish 表示逐轴观察无异常、知道物理停止方式，保存“仅低速回位I/O”记录。')
        print('当前：',session.read().astype(int).tolist(),flush=True)
        with (output/(name+'.jsonl')).open('x',buffering=1) as log:
            while True:
                command=input('验收> ').strip().lower()
                if command in ('q','quit'):return 0
                if command=='state':print(session.read().astype(int).tolist());continue
                if command=='finish':
                    _,backup=session.save(output/(name+'.json'),path,original,args.operator)
                    print('已保存仅低速回位的I/O验收记录；ACT授权状态未改变。配置备份：',backup)
                    return 0
                match=re.fullmatch(r'([1-6])([+-])',command)
                if not match:print('请输入 state、1+ 到6-、finish或q。');continue
                result=session.jog(int(match[1]),1 if match[2]=='+' else -1,log)
                print('反馈通过；变化量：',result['delta'],'；已完成：',sorted(session.passed),flush=True)
    except (KeyboardInterrupt,EOFError):
        print('\n已退出；不发后续目标，最后目标可能继续。未自动写验收通过。')
        return 2
    except (HardwareError,ValueError,OSError) as exc:
        print('验收停止：',exc,'；未自动重试，未写验收通过。',flush=True)
        return 2
    finally:
        serial.close()


if __name__=='__main__':raise SystemExit(main())
