"""Slow real-robot pi trial: infer, deliver chunk[0], wait, observe again."""
from contextlib import ExitStack
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import signal
import threading
import time
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from .config import load_config, require_execution, vector
from .contract import Contract
from .hardware import act_modules
from .pipeline import log_event
from .policy import WebsocketPolicy


def run(config,prompt,steps,log_path,*,execute=False,stop_requested=lambda:False,
        client=None,policy=None,clock=time.monotonic,sleep=time.sleep):
    act_modules(config)
    from nexarm_act.remote_wire import request
    from nexarm_act.run_factory_act import DeployClient
    robot,camera=config['robot'],config['cameras'][0]
    if execute:require_execution(config)
    client=client or DeployClient(dict(base_url=robot['base_url'],token_file=robot['token_file'],
        fps=camera['fps'],camera_serial=camera['serial'],camera_mount=camera['mount'],
        timeout_s=3,max_round_trip_s=robot['max_round_trip_s'],persistent_observations=False))
    policy=policy or WebsocketPolicy(config['model'])
    contract=Contract(config);path=Path(log_path);path.parent.mkdir(parents=True,exist_ok=True)
    completed=0;submitted=0;wire_batches=0
    with ExitStack() as stack:
        stack.callback(client.close);stack.callback(policy.close)
        log=stack.enter_context(path.open('x',encoding='utf-8'))
        try:
            health=client.connect();settings=health.get('pi_step') or {}
            if execute and (not settings.get('enabled') or not health.get('local_motion_enabled')
                    or not health.get('leader_off_declared')):
                raise RuntimeError('设备未启用低速 pi 模式：启动设备服务时加 --enable-motion --leader-off --enable-pi-step')
            if execute and not (health.get('commissioning_skipped') or
                    (health.get('calibration_id') and health['safety'].get('validated_on_hardware'))):
                raise RuntimeError('device motion authorization unavailable')
            policy.connect();contract.check_metadata(policy.metadata,execute=execute)
            if execute and policy.metadata.get('simulation_only'):raise RuntimeError('simulation-only policy')
            log_event(log,{'event':'session','mode':'slow_pi_execute' if execute else 'shadow',
                'prompt':prompt,'health':health,'model_metadata':policy.metadata,
                'timing':'predict then move then reobserve; not 30Hz playback'})
            for index in range(steps):
                if stop_requested():break
                started=clock();image,state,meta,_=client.observe()
                response=policy.infer(contract.observation(state,{camera['name']:SimpleNamespace(image=image)},prompt))
                actions=contract.actions(response,state);inference_elapsed=clock()-started
                target=np.rint(actions[0]);log_event(log,{'event':'inference','step':index,
                    'state':state,'action_chunk':actions,'selected_chunk_index':0,
                    'target':target,'observation_to_proposal_s':inference_elapsed})
                print(f'pi 第 {index+1}/{steps} 次：实测 {state.astype(int).tolist()} → 模型首动作 {target.astype(int).tolist()}；耗时 {inference_elapsed:.3f}s',flush=True)
                if not execute:completed+=1;continue
                if stop_requested():break
                if inference_elapsed>=settings['max_observation_age_s']:
                    raise RuntimeError('pi inference observation expired; no command sent')
                limit=vector(settings['max_step_counts'],'pi step limit')
                low=vector(health['safety']['lower'],'lower');high=vector(health['safety']['upper'],'upper')
                for a in (actions[0],target):
                    if np.any(a<low) or np.any(a>high):raise RuntimeError('pi target outside joint bounds')
                if np.any(np.abs(target-state)>limit):
                    raise RuntimeError('pi首动作超过设备100-count试运行幅度；未截断、未放大、未发送')
                operation=uuid4().hex;pending=True
                def call(endpoint,body):
                    return request(robot['base_url'],client.token,'/v1/deploy/pi-step/'+endpoint,
                        timeout=3,body={'request_id':uuid4().hex,'service_epoch':health['service_epoch'],**body})
                try:
                    log_event(log,{'event':'send_attempt','step':index,'operation_id':operation,'target':target})
                    if stop_requested():break
                    submitted+=1
                    result=request(robot['base_url'],client.token,'/v1/deploy/pi-step/start',timeout=3,
                        body={'request_id':operation,'service_epoch':health['service_epoch'],
                              'observation_token':meta['observation_token'],'action':actions[0].tolist()})
                    deadline=clock()+settings['timeout_s']+2
                    while True:
                        if result.get('service_epoch')!=health['service_epoch'] or result.get('operation_id')!=operation:
                            raise RuntimeError('pi step identity mismatch')
                        if result.get('status')!='running':break
                        if stop_requested() or clock()>=deadline:raise InterruptedError('pi trial stopped')
                        sleep(.15)
                        result=call('heartbeat',{'operation_id':operation})
                    log_event(log,{'event':'step_result','step':index,'result':result})
                    wire_batches+=result.get('motion_batches_sent',0)
                    if result.get('status')!='succeeded':
                        raise RuntimeError('pi step failed: '+str(result.get('reason')))
                    pending=False;completed+=1
                    print(f"  实测 {result['state_counts']}；目标减实测 {result['error_counts']}；已写入 {result['motion_batches_sent']} 组",flush=True)
                finally:
                    if pending:
                        # Never retry an ambiguous /start. Revoke instead.
                        try:call('cancel',{'operation_id':operation})
                        except Exception as cancel_error:
                            log_event(log,{'event':'cancel_failed','error':str(cancel_error)})
                        finally:
                            revoked=request(robot['base_url'],client.token,'/v1/deploy/disarm',timeout=3,
                                body={'request_id':uuid4().hex})
                            if revoked.get('armed') is not False:raise RuntimeError('device disarm unconfirmed')
            result={'mode':'slow_pi_execute' if execute else 'shadow','completed_steps':completed,
                'submitted_operations':submitted,'confirmed_wire_batches':wire_batches,
                'interrupted':stop_requested(),'log':str(path)}
            log_event(log,{'event':'completed',**result});return result
        except BaseException as exc:
            log_event(log,{'event':'error','error':type(exc).__name__+': '+str(exc),
                'completed_steps':completed,'submitted_operations':submitted,'confirmed_wire_batches':wire_batches})
            raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path(__file__).resolve().parents[2]/'configs/server.shadow.json')
    parser.add_argument('--prompt',default='Pick up the shoe on the table and place it in the box next to it.')
    parser.add_argument('--steps',type=int,default=10,help='预测/执行次数，每次仅使用动作块第0帧')
    parser.add_argument('--execute',action='store_true',help='实际运动；默认仅预测')
    parser.add_argument('--skip-initialize',action='store_true',help='不在执行前回 episode0 初始位')
    parser.add_argument('--log',type=Path)
    args=parser.parse_args(argv)
    if not 1<=args.steps<=10000:parser.error('--steps must be 1..10000')
    config=load_config(args.config)
    # Check that this opt-in execution path is actually available before
    # initiating a reset; do not move to home only to fail on an old service.
    if args.execute:
        act_modules(config)
        from nexarm_act.remote_wire import request,token_file
        robot=config['robot']
        health=request(robot['base_url'],token_file(robot['token_file']),'/v1/deploy/health',timeout=3)
        if not (health.get('pi_step') or {}).get('enabled'):
            raise RuntimeError('本地服务尚未启用 --enable-pi-step；请按 README 更新服务后运行')
    if args.execute and not args.skip_initialize:
        from .initialize import main as initialize
        code=initialize(['--base-url',config['robot']['base_url'],'--token-file',config['robot']['token_file'],'--execute'])
        if code:return code
    stopped=threading.Event()
    handlers={sig:signal.getsignal(sig) for sig in (signal.SIGINT,signal.SIGTERM)}
    for sig in handlers:signal.signal(sig,lambda *_:stopped.set())
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    log=args.log or Path('runs')/f'pi-step-{stamp}-{uuid4().hex[:8]}.jsonl'
    try:
        result=run(config,args.prompt,args.steps,log,execute=args.execute,stop_requested=stopped.is_set)
        print(json.dumps(result,ensure_ascii=False,indent=2));return 130 if stopped.is_set() else 0
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}；日志：{log}',flush=True);return 1
    finally:
        for sig,handler in handlers.items():signal.signal(sig,handler)


if __name__=='__main__':raise SystemExit(main())
