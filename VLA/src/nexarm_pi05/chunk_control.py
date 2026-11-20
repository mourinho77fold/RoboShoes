"""Run complete pi action chunks at the configured device rate, then reobserve."""
from contextlib import ExitStack
from datetime import datetime, timezone
from functools import partial
import argparse
import json
import os
from pathlib import Path
import signal
import threading
import time
from uuid import uuid4

import numpy as np

from .config import load_config, require_execution, vector
from .contract import Contract
from .hardware import act_modules, deploy_client_config, deployment_frames
from .pipeline import log_event as write_log_event
from .policy import WebsocketPolicy


# Flush records to the OS immediately; sync between chunks, before observing.
# Per-record fsync here can consume observation freshness and heartbeat time.
log_event=partial(write_log_event,durable=False)
MAX_OBSERVATION_REFRESHES=2
SUBMIT_MARGIN_S=.25


def expired_before_start(error, hardware_error):
    """Only these explicit HTTP rejections guarantee no operation was armed."""
    return isinstance(error,hardware_error) and str(error) in {
        reason+'：/v1/deploy/pi-chunk/start (HTTP 409)'
        for reason in ('action chunk inference observation expired',
                       'action input expired during durable audit')}


def check_chunk_rate(config, settings):
    if (settings.get('fps') != config['control']['fps']
            or settings.get('chunk_size') != config['control']['execute_horizon']):
        raise ValueError('pi/device action rate or chunk size mismatch: '
                         f"configured {config['control']['fps']}Hz/{config['control']['execute_horizon']}, "
                         f"device {settings.get('fps')}Hz/{settings.get('chunk_size')}; no motion sent")


def check_binary_gripper(config, health, settings, *, require_close_wait=True):
    binary=config['control'].get('binary_gripper')
    if binary is None:return None
    device=settings.get('binary_gripper') or {}
    if (settings.get('binary_gripper_supported') is not True
            or any(device.get(key)!=binary[key] for key in ('open_count','closed_count'))):
        raise ValueError('pi binary gripper endpoints/support differ from device; no motion sent')
    low=vector(health['safety']['lower'],'lower')
    high=vector(health['safety']['upper'],'upper')
    if not low[5]<=binary['open_count']<binary['closed_count']<=high[5]:
        raise ValueError('pi binary gripper endpoints outside device joint bounds; no motion sent')
    if require_close_wait and binary.get('wait_for_close'):
        wait=settings.get('binary_gripper_close_wait') or {}
        if (wait.get('supported') is not True
                or type(wait.get('max_total_wait_s')) not in (int,float)
                or not 0<wait['max_total_wait_s']<=24):
            raise ValueError('设备服务尚不支持闭合读数稳定等待；请更新并重启 v21 设备服务；本次未复位或发送动作')
    return binary


def binary_gripper_targets(actions, binary):
    """Threshold unrounded counts or a binary score; retain the other five axes."""
    targets=np.rint(actions)
    wire=targets.copy()
    if binary is not None:
        threshold=binary['threshold'] if binary.get('input_mode')=='binary_score' else binary['threshold_counts']
        closed=actions[:,5]>=threshold
        targets[:,5]=np.where(closed,binary['closed_count'],binary['open_count'])
        # Existing device binary-gripper execution expands labels to bounded
        # count steps; never submit the endpoint jump as a raw-count command.
        wire[:,5]=closed.astype(int)
    return targets,wire


def run(config,prompt,steps,log_path,*,execute=False,stop_requested=lambda:False,
        client=None,policy=None,clock=time.monotonic,sleep=time.sleep,chunk_pause_s=0.,
        bounds_mode='error'):
    if bounds_mode not in ('error','clamp'):
        raise ValueError('bounds_mode must be error or clamp')
    if (type(chunk_pause_s) not in (int,float) or not np.isfinite(chunk_pause_s)
            or not 0<=chunk_pause_s<=5):
        raise ValueError('chunk_pause_s must be finite and in [0,5] seconds')
    hardware=act_modules(config)
    from nexarm_act.remote_wire import request
    from nexarm_act.run_factory_act import DeployClient
    robot=config['robot']
    if execute:require_execution(config)
    client=client or DeployClient(deploy_client_config(config))
    policy=policy or WebsocketPolicy(config['model'])
    contract=Contract(config);path=Path(log_path);path.parent.mkdir(parents=True,exist_ok=True)
    completed=0;submitted=0;wire_batches=0;refreshes=0;refresh_total=0
    with ExitStack() as stack:
        stack.callback(client.close);stack.callback(policy.close)
        log=stack.enter_context(path.open('x',encoding='utf-8'))
        stack.callback(lambda:os.fsync(log.fileno()))
        def refresh_observation(index,reason,elapsed):
            nonlocal refreshes,refresh_total
            log_event(log,{'event':'observation_refresh','step':index,'reason':reason,
                'observation_to_refresh_s':elapsed,'refreshes_used':refreshes,
                'max_refreshes':MAX_OBSERVATION_REFRESHES,'rejected_before_motion':True})
            if refreshes>=MAX_OBSERVATION_REFRESHES:
                raise RuntimeError('观测持续过期：已重新采集并推理2次，当前块未执行；'
                    '检查推理/网络耗时；不会重发旧动作')
            refreshes+=1;refresh_total+=1
            print(f'  观测过期：当前块尚未开始，重新采集双视角和状态并推理 '
                  f'({refreshes}/{MAX_OBSERVATION_REFRESHES})。',flush=True)
        try:
            health=client.connect();settings=health.get('pi_chunk') or {}
            if execute and (not settings.get('enabled') or not health.get('local_motion_enabled')
                    or not health.get('leader_off_declared')):
                raise RuntimeError('设备未启用pi 动作块模式：启动设备服务时加 --enable-motion --leader-off --enable-pi-chunk')
            if execute and not (health.get('commissioning_skipped') or
                    (health.get('calibration_id') and health['safety'].get('validated_on_hardware'))):
                raise RuntimeError('device motion authorization unavailable')
            if execute:check_chunk_rate(config,settings)
            binary=check_binary_gripper(config,health,settings,require_close_wait=execute)
            policy.connect();contract.check_metadata(policy.metadata,execute=execute)
            if execute and policy.metadata.get('simulation_only'):raise RuntimeError('simulation-only policy')
            log_event(log,{'event':'session','mode':'pi_chunk_execute' if execute else 'shadow',
                'prompt':prompt,'health':health,'model_metadata':policy.metadata,
                'requested_steps':steps,'chunk_pause_s':chunk_pause_s,
                'binary_gripper':binary,
                'bounds_mode':bounds_mode,'max_bound_correction_counts':64,
                'max_observation_refreshes':MAX_OBSERVATION_REFRESHES,
                'submit_margin_s':SUBMIT_MARGIN_S,
                'audit_sync':'flush each event; fsync before observations and on exit',
                'wire_quantization':'numpy.rint integer servo counts; bounds checked after quantization',
                'timing':f"complete action chunk at device {settings.get('fps')}Hz; infer between chunks"})
            index=0
            while index<steps:
                if stop_requested():break
                # No active action chunk and no fresh input yet: disk latency
                # belongs here, outside the observation/submit deadline.
                os.fsync(log.fileno())
                started=clock();image,state,meta,_=client.observe()
                observed=clock()
                response=policy.infer(contract.observation(state,deployment_frames(config,image),prompt))
                actions=contract.actions(response,state);inference_elapsed=clock()-started
                if actions.shape!=(settings.get('chunk_size',10),6):raise ValueError('pi requires [10,6] chunk')
                targets=np.rint(actions);target=targets[-1];log_event(log,{'event':'inference','step':index,
                    'state':state,'action_chunk':actions,'selected_chunk_indices':list(range(len(actions))),
                    'camera_frames':meta.get('cameras'),
                    'observation_s':observed-started,'policy_and_mapping_s':clock()-observed,
                    'observation_transport':getattr(client,'last_observation_timing',{}),
                    'target':target,'observation_to_proposal_s':inference_elapsed})
                preview_first=targets[0].astype(int).tolist();preview_last=target.astype(int).tolist()
                score_mode=binary is not None and binary.get('input_mode')=='binary_score'
                if score_mode:
                    preview_first[5]=round(float(actions[0,5]),4)
                    preview_last[5]=round(float(actions[-1,5]),4)
                print(f'pi 第 {index+1}/{steps} 次：实测 {state.astype(int).tolist()} → 模型 {len(actions)} 帧；首 {preview_first}；末 {preview_last}；耗时 {inference_elapsed:.3f}s',flush=True)
                if binary is not None:
                    targets,wire=binary_gripper_targets(actions,binary);target=targets[-1]
                    score_mode=binary.get('input_mode')=='binary_score'
                    threshold=binary['threshold'] if score_mode else binary['threshold_counts']
                    log_event(log,{'event':'gripper_binary_mapping','step':index,
                        'input_mode':binary.get('input_mode','servo_counts'),
                        ('threshold' if score_mode else 'threshold_counts'):threshold,
                        ('raw_gripper_scores' if score_mode else 'raw_gripper_counts'):actions[:,5],
                        'binary_labels':wire[:,5].astype(int).tolist(),
                        'mapped_endpoint_counts':targets[:,5].astype(int).tolist(),
                        'mapped_action_chunk':targets.astype(int).tolist(),
                        'device_expands_labels_with_bounded_steps':True})
                    print(f"  夹爪二值：{'分数' if score_mode else 'count'}阈值 {threshold:g}，"
                          f"张开 {binary['open_count']} / 闭合 {binary['closed_count']}；"
                          f"本块开合标签 {wire[:,5].astype(int).tolist()}（0开/1合）",flush=True)
                if not execute:completed+=1;index+=1;continue
                if stop_requested():break
                submit_budget=settings['max_observation_age_s']-min(SUBMIT_MARGIN_S,
                    settings['max_observation_age_s']*.2)
                if clock()-started>=submit_budget:
                    refresh_observation(index,'expired before target validation',clock()-started)
                    continue
                limit=vector(settings['max_step_counts'],'pi step limit')
                low=vector(health['safety']['lower'],'lower');high=vector(health['safety']['upper'],'upper')
                # The wire protocol accepts integer counts. Validate the actual
                # quantized command, not sub-count noise (e.g. 3148.363 -> 3148).
                outside=(targets<low)|(targets>high)
                if np.any(outside):
                    violations=[]
                    for frame,joint in np.argwhere(outside):
                        violations.append({'frame_index':int(frame),'joint_number':int(joint)+1,
                            'raw_target':float(actions[frame,joint]),
                            'rounded_target':int(targets[frame,joint]),
                            'lower':float(low[joint]),'upper':float(high[joint])})
                    bounded=np.clip(targets,np.ceil(low),np.floor(high))
                    correction=np.abs(bounded-targets)
                    if bounds_mode=='clamp' and np.all(correction<=64):
                        for v in violations:
                            v['submitted_target']=int(bounded[v['frame_index'],v['joint_number']-1])
                        log_event(log,{'event':'bound_adjustment','step':index,'mode':bounds_mode,
                            'max_correction_counts':float(correction.max()),'adjustments':violations,
                            'bounded_action_chunk':bounded.astype(int).tolist()})
                        targets=bounded;target=targets[-1]
                        print(f'  限位内投影：{len(violations)} 个目标值，最大修正 '
                            f'{correction.max():g} count；下发首 {targets[0].astype(int).tolist()}；'
                            f'末 {target.astype(int).tolist()}；机械边界保持不变',flush=True)
                    else:
                        log_event(log,{'event':'guard_rejection','step':index,
                            'reason':'joint_bounds','violations':violations,
                            'bounds_mode':bounds_mode,'chunk_submitted':False})
                        first=violations[0]
                        raise RuntimeError('pi target outside joint bounds: '
                            f"动作块 {index+1}，帧 {first['frame_index']+1}，关节 {first['joint_number']}；"
                            f"模型 {first['raw_target']:.3f} → 整数 {first['rounded_target']}，"
                            f"允许 [{first['lower']:g}, {first['upper']:g}]；本块未发送"
                            +('；投影修正超过 64 count' if bounds_mode=='clamp' else ''))
                axes=slice(0,5) if binary is not None else slice(None)
                if (np.any(np.abs(targets[0,axes]-state[axes])>limit[axes])
                        or np.any(np.abs(np.diff(targets[:,axes],axis=0))>limit[axes])):
                    raise RuntimeError('pi动作超过配置步长，未发送')
                submitted_targets=targets.astype(int)
                if binary is not None:
                    submitted_targets[:,5]=wire[:,5].astype(int)
                body_extra={'binary_gripper':True} if binary is not None else {}
                close_wait=binary is not None and binary.get('wait_for_close',False)
                if close_wait:body_extra['binary_gripper_close_wait']=True
                operation=uuid4().hex;pending=False
                def call(endpoint,body):
                    return request(robot['base_url'],client.token,'/v1/deploy/pi-chunk/'+endpoint,
                        timeout=3,body={'request_id':uuid4().hex,'service_epoch':health['service_epoch'],**body})
                try:
                    log_event(log,{'event':'send_attempt','step':index,'operation_id':operation,'target':target,
                        'submitted_action_chunk':submitted_targets.tolist(),
                        'observation_to_send_attempt_s':clock()-started,
                        'gripper_encoding':'binary_labels' if binary is not None else 'absolute_counts'})
                    if stop_requested():break
                    # Include logging/console/preparation time, not only infer.
                    if clock()-started>=submit_budget:
                        refresh_observation(index,'expired after action preparation',clock()-started)
                        continue
                    pending=True
                    submitted+=1
                    request_started=clock()
                    try:
                        result=request(robot['base_url'],client.token,'/v1/deploy/pi-chunk/start',timeout=3,
                            body={'request_id':operation,'service_epoch':health['service_epoch'],
                                  'observation_token':meta['observation_token'],'actions':submitted_targets.tolist(),**body_extra})
                    except Exception as exc:
                        if expired_before_start(exc,hardware.HardwareError):
                            pending=False
                            log_event(log,{'event':'start_rejected_before_motion','step':index,
                                'operation_id':operation,'error':str(exc),
                                'request_s':clock()-request_started})
                            refresh_observation(index,str(exc),clock()-started)
                            continue
                        raise
                    log_event(log,{'event':'start_response','step':index,'operation_id':operation,
                        'request_s':clock()-request_started,
                        'observation_to_response_s':clock()-started})
                    extra_wait=0.
                    if binary is not None and settings.get('arm_feedback_pacing_supported'):
                        extra_wait=settings['arm_feedback_pacing']['max_total_wait_s']+.5
                    if close_wait:extra_wait+=settings['binary_gripper_close_wait']['max_total_wait_s']
                    deadline=clock()+len(actions)/settings['fps']+5+extra_wait
                    reported_close_wait=False
                    while True:
                        if result.get('service_epoch')!=health['service_epoch'] or result.get('operation_id')!=operation:
                            raise RuntimeError('pi step identity mismatch')
                        if result.get('status')!='running':break
                        if result.get('waiting_for_gripper_close') and not reported_close_wait:
                            print('  闭合中：保持当前机械臂目标，等夹爪读数稳定后继续。',flush=True)
                            reported_close_wait=True
                        if stop_requested() or clock()>=deadline:raise InterruptedError('pi chunk stopped')
                        sleep(.15)
                        result=call('heartbeat',{'operation_id':operation})
                    log_event(log,{'event':'step_result','step':index,'result':result})
                    wire_batches+=result.get('motion_batches_sent',0)
                    if result.get('status')!='succeeded':
                        raise RuntimeError('pi step failed: '+str(result.get('reason')))
                    close_batches=result.get('gripper_close_motion_batches_sent',0) if close_wait else 0
                    if (type(close_batches) is not int or close_batches<0
                            or result.get('motion_batches_sent')!=len(targets)+close_batches
                            or result.get('actions_sent',len(targets))!=len(targets)):
                        raise RuntimeError('pi chunk reported success without all frames written; no next chunk')
                    if close_wait:
                        labels=submitted_targets[:,5]
                        expected=int(labels[0]==1)+int(np.count_nonzero((labels[1:]==1)&(labels[:-1]==0)))
                        if (result.get('binary_gripper_close_wait') is not True
                                or result.get('gripper_close_confirmations',0)!=expected
                                or (labels[-1]==1 and result.get('gripper_completion')!='closed_feedback_stable')):
                            raise RuntimeError('设备未确认夹爪闭合读数稳定；不执行下一动作块')
                    pending=False;completed+=1;refreshes=0
                    print(f"  实测 {result['state_counts']}；目标减实测 {result['error_counts']}；已写入 {result['motion_batches_sent']} 组",flush=True)
                    if binary is not None:
                        if close_wait:
                            print(f"  闭合稳定确认 {result.get('gripper_close_confirmations',0)} 次；"
                                  f"等待 {result.get('gripper_close_wait_s',0):.2f}s；读数稳定不等于抓取成功。",flush=True)
                        else:print('  夹爪开合指令已写入；不代表夹爪到位或抓取成功。',flush=True)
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
                if chunk_pause_s and index+1<steps and not stop_requested():
                    # All ten frames are confirmed written and the device has
                    # revoked its lease. Give the last target time to respond;
                    # never resend it, and observe afresh only after this pause.
                    pause_started=clock();remaining=chunk_pause_s
                    log_event(log,{'event':'chunk_pause','step':index,'seconds':chunk_pause_s,
                        'motion_commands_sent':0,'pose_reached':False})
                    while remaining>0 and not stop_requested():
                        duration=min(.05,remaining);sleep(duration)
                        remaining-=duration
                    log_event(log,{'event':'chunk_pause_finished','step':index,
                        'elapsed_s':clock()-pause_started,'interrupted':stop_requested()})
                index+=1
            result={'mode':'pi_chunk_execute' if execute else 'shadow','completed_steps':completed,
                'submitted_operations':submitted,'confirmed_wire_batches':wire_batches,
                'observation_refreshes':refresh_total,
                'interrupted':stop_requested(),'log':str(path)}
            log_event(log,{'event':'completed',**result});return result
        except BaseException as exc:
            log_event(log,{'event':'error','error':type(exc).__name__+': '+str(exc),
                'completed_steps':completed,'submitted_operations':submitted,'confirmed_wire_batches':wire_batches})
            raise


def _main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path(__file__).resolve().parents[2]/'configs/server.dual.execute.json')
    parser.add_argument('--prompt',help='任务描述；默认使用所选配置的 task_prompt')
    parser.add_argument('--steps',type=int,default=10,help='预测执行的动作块数量，每块10帧')
    parser.add_argument('--execute',action='store_true',help='实际运动；默认仅预测')
    parser.add_argument('--skip-initialize',action='store_true',help='不在执行前回 episode0 初始位')
    parser.add_argument('--chunk-pause-s',type=float,default=0.,
        help='每块完整下发后额外等待 0..5 秒，再重新观测；默认 0，不改变配置的块内频率')
    parser.add_argument('--bounds-mode',choices=('error','clamp'),default='error',
        help='error：越界即停；clamp：最多 64 count 的越界目标投影到原边界并记录，不解除机械限位')
    parser.add_argument('--log',type=Path)
    args=parser.parse_args(argv)
    if not 1<=args.steps<=10000:parser.error('--steps must be 1..10000')
    if not np.isfinite(args.chunk_pause_s) or not 0<=args.chunk_pause_s<=5:
        parser.error('--chunk-pause-s must be finite and in [0,5]')
    config=load_config(args.config)
    prompt=args.prompt or config.get('task_prompt','Pick up the shoe on the table and place it in the box next to it.')
    # Check that this opt-in execution path is actually available before
    # initiating a reset; do not move to home only to fail on an old service.
    if args.execute:
        act_modules(config)
        from nexarm_act.remote_wire import request,token_file
        robot=config['robot']
        health=request(robot['base_url'],token_file(robot['token_file']),'/v1/deploy/health',timeout=3)
        from .initialize import require_service_ready
        require_service_ready(health)
        settings=health.get('pi_chunk') or {}
        if not settings.get('enabled'):
            raise RuntimeError('本地服务尚未启用 --enable-pi-chunk；请按 README 更新服务后运行')
        check_chunk_rate(config,settings)
        check_binary_gripper(config,health,settings)
        if len(config['cameras'])>1:
            # Reuse ACT camera identity/mount validation before reset can move.
            from nexarm_act.run_factory_act import DeployClient
            with ExitStack() as stack:
                preflight_client=DeployClient(deploy_client_config(config))
                stack.callback(preflight_client.close)
                preflight_client.connect()
        # Verify the live model contract before reset can move the arm.
        with ExitStack() as stack:
            policy=WebsocketPolicy(config['model'])
            stack.callback(policy.close)
            policy.connect()
            Contract(config).check_metadata(policy.metadata,execute=True)
            if policy.metadata.get('simulation_only'):
                raise RuntimeError('simulation-only policy')
    if args.execute and not args.skip_initialize:
        from .initialize import main as initialize
        target=config.get('initial_pose_path',str(Path(__file__).resolve().parents[2]/'configs/initial_pose.episode0.json'))
        code=initialize(['--base-url',config['robot']['base_url'],'--token-file',config['robot']['token_file'],
                         '--target',target,'--execute'])
        if code:return code
    stopped=threading.Event()
    handlers={sig:signal.getsignal(sig) for sig in (signal.SIGINT,signal.SIGTERM)}
    for sig in handlers:signal.signal(sig,lambda *_:stopped.set())
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    log=args.log or Path('runs')/f'pi-chunk-{stamp}-{uuid4().hex[:8]}.jsonl'
    try:
        result=run(config,prompt,args.steps,log,execute=args.execute,stop_requested=stopped.is_set,
            chunk_pause_s=args.chunk_pause_s,bounds_mode=args.bounds_mode)
        print(json.dumps(result,ensure_ascii=False,indent=2));return 130 if stopped.is_set() else 0
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}；日志：{log}',flush=True);return 1
    finally:
        for sig,handler in handlers.items():signal.signal(sig,handler)


def main(argv=None):
    # Startup health and initialize errors precede the per-run log. Report
    # their real device reason instead of leaking an unhandled traceback.
    try:
        return _main(argv)
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}', flush=True)
        return 1


if __name__=='__main__':raise SystemExit(main())
