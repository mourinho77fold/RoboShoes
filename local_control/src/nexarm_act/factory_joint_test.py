"""Single-joint factory serial diagnostics; never changes robot modes or calibration."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import time
from uuid import uuid4

import numpy as np

from .factory_commission import CommissionSession
from .factory_control import FactorySerial, position_frames
from .hardware import HardwareError, SafetyError

DEFAULT_STEP = 100
MAX_STEP = 512
DEFAULT_MAX_EXCURSION = 1024
SPEED = 50
ACCELERATION = 5


def validate_step(step):
    if type(step) is not int or not 1 <= step <= MAX_STEP:
        raise ValueError(f'step must be an integer in 1..{MAX_STEP} counts')
    return step


class JointTester:
    def __init__(self, config, transport, log, *, enable_motion=False, leader_off=False,
                 step=DEFAULT_STEP, max_excursion=DEFAULT_MAX_EXCURSION,
                 clock=time.monotonic, sleep=time.sleep):
        validate_step(step)
        if type(max_excursion) is not int or not 1 <= max_excursion <= 4096:
            raise ValueError('max_excursion must be an integer in 1..4096 counts')
        self.session=CommissionSession(config,transport,enabled=enable_motion,leader_off=leader_off,
                                       clock=clock,sleep=sleep)
        self.transport,self.log,self.clock,self.sleep=transport,log,clock,sleep
        self.step,self.baseline,self.fault=step,None,None
        self.max_excursion=max_excursion
        self.results=[]
        self.write_attempts=0
        self.wire_written=0

    def event(self,event,*,durable=False,**values):
        self.log.write(json.dumps({'event':event,'monotonic_s':self.clock(),**values},allow_nan=False)+'\n')
        self.log.flush()
        if durable:os.fsync(self.log.fileno())

    def read(self):
        return self.session.read()

    def set_step(self,step):
        validate_step(step)
        self.event('joint_test_step_changed',durable=True,previous_step_counts=self.step,step_counts=step)
        self.step=step

    def test(self,axis,direction=1):
        if not self.session.enabled or not self.session.leader_off:
            raise SafetyError('motion requires --enable-motion --leader-off')
        if self.fault:raise SafetyError('fault latched; inspect and restart diagnostic')
        if type(axis) is not int or not 1<=axis<=6 or direction not in (-1,1):
            raise ValueError('axis 1..6, direction +/-1 required')
        limits=self.session.limits;robot=self.session.config['robot']
        # This manually selected diagnostic amplitude is independent of the
        # ACT controller's per-cycle max_step; never change its configuration.
        if (limits['max_velocity_counts_s'][axis-1]<SPEED
                or robot['speed_field']<SPEED or robot['acceleration_field']<ACCELERATION):
            raise SafetyError('diagnostic speed exceeds existing settings')
        before=self.read()
        if self.baseline is None:self.baseline=before.copy()
        target=before.copy();target[axis-1]+=self.step*direction
        if np.any(target<limits['lower']) or np.any(target>limits['upper']):
            raise SafetyError('target outside configured limits; choose opposite direction')
        if np.any(np.abs(target-self.baseline)>self.max_excursion):
            raise SafetyError(f'session excursion exceeds {self.max_excursion} counts; choose opposite direction')
        feedback_window=max(2.,self.step/SPEED+2.)
        tolerance=2 if self.step<=12 else 5
        result={'axis':axis,'direction':direction,'step_counts':self.step,'before':before.astype(int).tolist(),
                'target':target.astype(int).tolist(),'speed_field':SPEED,'acceleration_field':ACCELERATION,
                'feedback_window_s':feedback_window,'tolerance_counts':tolerance,'status':'not_sent'}
        try:
            payload=position_frames(target,SPEED,ACCELERATION)[(axis-1)*14:axis*14]
            self.event('joint_test_send_attempt',durable=True,**result)
            fresh=self.read()
            if np.any(np.abs(fresh-before)>2):raise SafetyError('state changed before write; no motion sent')
            self.write_attempts+=1
            self.transport.write(payload,deadline=self.clock()+self.session.config['safety']['max_feedback_s'])
            self.wire_written+=1
            self.event('joint_test_wire_written',axis=axis,controller_acknowledged=False)
            end=self.clock()+feedback_window;stable=0;max_progress=0.;after=before
            while self.clock()<end:
                self.sleep(.05);after=self.read();delta=after-before
                self.event('joint_test_feedback',axis=axis,state=after.astype(int).tolist())
                if np.any(np.abs(delta[np.arange(6)!=axis-1])>5):
                    raise SafetyError('another joint moved more than 5 counts; stopped')
                if delta[axis-1]*direction < -2 or abs(delta[axis-1])>self.step+max(4,tolerance):
                    raise SafetyError('unexpected direction or overshoot; stopped')
                max_progress=max(max_progress,float(delta[axis-1]*direction))
                stable=stable+1 if abs(after[axis-1]-target[axis-1])<=tolerance and delta[axis-1]*direction>=max(1,self.step-tolerance) else 0
                if stable>=3:break
            result.update(after=after.astype(int).tolist(),delta=(after-before).astype(int).tolist(),
                          max_progress_counts=max_progress,
                          status='reached' if stable>=3 else ('no_response' if max_progress<2 else 'partial'),
                          controller_acknowledged=False)
            self.event('joint_test_result',**result);self.results.append(result)
            return result
        except BaseException as exc:
            self.fault=type(exc).__name__+': '+str(exc)
            result.update(status='aborted',error=self.fault)
            self.results.append(result)
            self.event('joint_test_aborted',**result)
            raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/deploy.factory.local.json')
    parser.add_argument('--enable-motion',action='store_true')
    parser.add_argument('--leader-off',action='store_true')
    parser.add_argument('--step',type=int,default=DEFAULT_STEP,
                        help=f'每次相对实测位置的幅度，1..{MAX_STEP} count；默认 %(default)s')
    parser.add_argument('--max-excursion',type=int,default=DEFAULT_MAX_EXCURSION,
                        help='每轴相对会话起点的最大偏移，1..4096 count；默认 %(default)s')
    parser.add_argument('--mode-label',default='unknown',help='只标记当前模式，不切换机械臂模式')
    parser.add_argument('--axes',type=int,nargs='+',choices=range(1,7),help='逐轴各发送一次正向动作；未指定则交互')
    parser.add_argument('--output',help='报告文件路径，必须尚不存在')
    args=parser.parse_args(argv)
    if not 1<=args.step<=MAX_STEP:parser.error(f'--step must be 1..{MAX_STEP}')
    if not 1<=args.max_excursion<=4096:parser.error('--max-excursion must be 1..4096')
    if args.axes and not (args.enable_motion and args.leader_off):
        parser.error('--axes requires --enable-motion --leader-off')
    if args.axes and len(set(args.axes))!=len(args.axes):parser.error('--axes must not repeat joints')
    config_path=Path(args.config).resolve();original=config_path.read_bytes();config=json.loads(original)
    name=time.strftime('%Y%m%d-%H%M%S')+'-'+uuid4().hex[:8]
    output=Path(args.output).expanduser().resolve() if args.output else config_path.parent.parent/'outputs/joint-tests'/(name+'.json')
    output.parent.mkdir(parents=True,exist_ok=True)
    log_path=output.with_suffix('.jsonl')
    if output.exists() or log_path.exists():parser.error('output already exists')
    report={'mode_label':args.mode_label,'started_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'step_counts':args.step,'max_excursion_counts':args.max_excursion,
            'speed_field':SPEED,'acceleration_field':ACCELERATION,'results':[],
            'hardware_validation_passed':False,'policy_executed':False,'log':str(log_path)}
    transport=FactorySerial(config['robot']);tester=None;exit_code=0
    try:
        with log_path.open('x',buffering=1) as log:
            transport.connect()
            tester=JointTester(config,transport,log,enable_motion=args.enable_motion,
                               leader_off=args.leader_off,step=args.step,max_excursion=args.max_excursion)
            print('主臂应关闭；打开USB可能复位控制板。保持工作区清空并准备物理停止。',flush=True)
            print('不切模式、不改力矩、不自动回位；6为夹爪。退出只停止新指令，最后目标可能继续。',flush=True)
            print('当前六轴：',tester.read().astype(int).tolist(),flush=True)
            print(f'单次幅度 {tester.step} count；会话偏移上限 ±{tester.max_excursion} count；速度字段 {SPEED}。',flush=True)
            def run(axis,direction):
                print(f'第{axis}轴：准备发送 {direction*tester.step:+d} count，等待实测反馈……',flush=True)
                result=tester.test(axis,direction)
                labels={'reached':'到位','no_response':f"{result['feedback_window_s']:g}秒未见明显响应",'partial':'有变化但未稳定到位'}
                print(f"第{axis}轴 {labels[result['status']]}：{result['before'][axis-1]} → 目标 {result['target'][axis-1]} → 实测 {result['after'][axis-1]}；六轴变化 {result['delta']}",flush=True)
            if args.axes:
                for axis in args.axes:run(axis,1)
            else:
                print(f'输入 1+ / 1- … 6+ / 6-；step N 改幅度（1..{MAX_STEP}）；state 查看；all逐轴正向各测一次；q退出。每条输入后按Enter。')
                while True:
                    command=input('关节测试> ').strip().lower()
                    if command in ('q','quit'):break
                    if command=='state':
                        print(tester.read().astype(int).tolist(),f'；当前幅度 {tester.step} count');continue
                    if command.startswith('step '):
                        try:tester.set_step(int(command.split(maxsplit=1)[1]))
                        except ValueError as exc:print(exc);continue
                        print(f'已改为每次 {tester.step} count；尚未发送运动指令。');continue
                    if command=='all':
                        for axis in range(1,7):run(axis,1)
                        continue
                    match=re.fullmatch(r'([1-6])([+-])',command)
                    if match:run(int(match[1]),1 if match[2]=='+' else -1)
                    else:print(f'请输入 state、step N（1..{MAX_STEP}）、1+ 到6-、all或q。')
    except (KeyboardInterrupt,EOFError):
        report['error']='operator interrupted';exit_code=2
        print('\n已中断，不再发新目标。',flush=True)
    except (HardwareError,ValueError,OSError) as exc:
        report['error']=type(exc).__name__+': '+str(exc);exit_code=2
        print('测试停止：',exc,flush=True)
    finally:
        transport.close()
        if tester:
            report.update(results=tester.results,write_attempts=tester.write_attempts,
                          wire_written=tester.wire_written,fault=tester.fault)
        report['config_unchanged']=config_path.read_bytes()==original
        with output.open('x') as stream:stream.write(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        print('报告：',output,flush=True)
    return exit_code or (2 if any(r['status']!='reached' for r in report['results']) else 0)


if __name__=='__main__':raise SystemExit(main())
