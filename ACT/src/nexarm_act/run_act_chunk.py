"""ACT chunks at the checkpoint's recorded rate, checked against the device.

The 5Hz model predicts ten actions over two seconds. Inference and transport
occur between chunks; gripper feedback waits can lengthen an execution.
"""
from __future__ import annotations

import argparse
import faulthandler
import hashlib
import json
from pathlib import Path
import signal
import sys
import threading
import time
from uuid import uuid4

import numpy as np

from .factory_reset import load_initial_pose
from .hardware import SafetyError
from .remote_wire import request
from .run_factory_act import DeployClient, load_policy, policy_images, return_to_initial_pose


def select_targets(chunk, state, health, *, prediction_frames=30, prefix=10, fps=30,
                   binary_gripper=False):
    settings = health.get('action_chunk') or {}
    actions = np.asarray(chunk, dtype=float)
    if actions.shape != (prediction_frames, 6) or not np.isfinite(actions).all():
        raise ValueError(f'ACT must return finite [{prediction_frames},6] actions')
    if (type(fps) is not int or fps not in (5,30) or prefix!=10 or prefix>prediction_frames
            or settings.get('chunk_size')!=prefix or settings.get('fps')!=fps):
        raise ValueError(f'device requires a {prefix}-frame chunk at model rate {fps} Hz; update local configuration')
    selected = actions[:prefix].copy()
    if binary_gripper:
        selected[:,5] = (selected[:,5] >= .5).astype(float)
    targets = np.rint(selected)
    low = np.asarray(health['safety']['lower'])
    high = np.asarray(health['safety']['upper'])
    outside = (selected[:,:5] < low[:5]) | (selected[:,:5] > high[:5]) | (targets[:,:5] < low[:5]) | (targets[:,:5] > high[:5])
    if not binary_gripper:
        outside = (selected < low) | (selected > high) | (targets < low) | (targets > high)
    if outside.any():
        frame, axis = np.argwhere(outside)[0]
        raise SafetyError(f'ACT frame {frame+1}, axis {axis+1}: {selected[frame,axis]:.3f} outside [{low[axis]}, {high[axis]}]; chunk not sent')
    limit = np.asarray(settings['max_step_counts'])
    axes = slice(0,5) if binary_gripper else slice(None)
    first_delta = abs(targets[0,axes] - state[axes])
    if np.any(first_delta > limit[axes]):
        axis = int(np.flatnonzero(first_delta > limit[axes])[0])
        raise SafetyError(f'ACT frame 1, axis {axis+1}: target {int(targets[0,axis])}, measured {state[axis]:g}, step {first_delta[axis]:g} exceeds {limit[axis]:g}; chunk not sent; use --execute --reset to return to the initial pose before inference')
    changes = abs(np.diff(targets[:,axes], axis=0))
    if np.any(changes > limit[axes]):
        frame, axis = np.argwhere(changes > limit[axes])[0]
        raise SafetyError(f'ACT frame {frame+2}, axis {axis+1}: consecutive step {changes[frame,axis]:g} exceeds {limit[axis]:g}; chunk not sent')
    return targets.astype(int)


class StopKeys:
    def __init__(self, stop):
        self.stop = stop

    def poll(self):
        return ['q'] if self.stop.is_set() else []


def run(config, log_path, *, chunks=1, execute=False, reset=False, stop=None,
        client=None, policy=None):
    stop = stop or threading.Event()
    if reset and not execute:
        raise ValueError('--reset requires --execute')
    gripper_mode=config.get('gripper_mode','fixed')
    if gripper_mode not in ('fixed','feedback'):
        raise ValueError('gripper_mode must be fixed or feedback')
    policy = policy or load_policy(config)
    faulthandler.cancel_dump_traceback_later()
    if stop.is_set():
        raise InterruptedError('ACT startup cancelled; no device operation started')
    binary_gripper = getattr(policy, 'metadata', {}).get('control_mode') == 'servo_counts_binary_gripper'
    if binary_gripper and gripper_mode == 'feedback':
        raise ValueError('binary gripper models use an open/closed command; use --gripper-mode fixed')
    fps=config.get('fps',30)
    prediction_frames=config.get('prediction_frames',getattr(policy,'policy_config',{}).get('chunk_size',30))
    prefix=config.get('chunk_prefix',10)
    policy.reset()
    # Open the device connection after GPU loading, avoiding an idle HTTP
    # connection expiring during the initial model load.
    client = client or DeployClient(dict(config, persistent_observations=False, timeout_s=3))
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    submitted = confirmed = completed = 0
    pending = None
    video = None
    video_saved = None
    with path.open('x', buffering=1) as log:
        def record(event, **data):
            log.write(json.dumps({'event': event, 'server_monotonic_s': time.monotonic(), **data}, ensure_ascii=False, allow_nan=False) + chr(10))

        def finish_video(status):
            nonlocal video_saved
            if video is not None and video_saved is None:
                video_saved = video.close(status=status)
                record('video_saved', **video_saved)
                print('执行录像：'+json.dumps(video_saved, ensure_ascii=False), flush=True)
            return video_saved

        try:
            print('连接本地双相机/机械臂服务：'+str(getattr(client, 'url', config.get('base_url', 'configured device'))), flush=True)
            health = client.connect()
            settings = health.get('action_chunk') or {}
            if settings.get('fps')!=fps or settings.get('chunk_size')!=prefix:
                raise SafetyError(f'local action rate/chunk mismatch: expected {fps}Hz/{prefix}; restart local service with the matching configuration')
            if execute:
                if config.get('require_arm_feedback_pacing') and not settings.get('arm_feedback_pacing_supported'):
                    raise SafetyError('请更新并重启本地v20执行包；当前服务不支持有界关节反馈等待')
                if binary_gripper and not settings.get('binary_gripper_supported'):
                    raise SafetyError('local executor lacks binary gripper mapping; install and restart the matching 5Hz runtime')
                if binary_gripper and any((settings.get('binary_gripper') or {}).get(k) != v
                        for k,v in config.get('binary_gripper', {}).items()):
                    raise SafetyError('server and local binary gripper endpoints disagree')
                if gripper_mode=='feedback' and not (settings.get('act_gripper_pacing') or {}).get('supported'):
                    raise SafetyError('device needs ACT gripper feedback pacing support; update and restart the local device service')
                if not (settings.get('enabled') and health.get('local_motion_enabled') and health.get('leader_off_declared')):
                    raise SafetyError('device action-chunk motion not enabled')
                if health.get('armed') or (health.get('reset_status') or {}).get('status') == 'running' or (health.get('action_chunk_status') or {}).get('status') == 'running':
                    raise SafetyError('another motion operation is active')
                if not (health.get('commissioning_skipped') or (health.get('calibration_id') and health['safety'].get('validated_on_hardware'))):
                    raise SafetyError('device motion authorization unavailable')
            checkpoint = Path(config['checkpoint']).resolve()
            record('session', model='ACT', checkpoint=str(checkpoint),
                   checkpoint_sha256=hashlib.sha256((checkpoint/'policy.pt').read_bytes()).hexdigest(),
                   health=health, mode='execute' if execute else 'shadow', requested_chunks=chunks,
                   prediction_frames=prediction_frames, executed_prefix_frames=prefix, local_action_hz=fps,
                   gripper_mode=gripper_mode,
                   timing=f'local targets at {fps}Hz; inference between chunks; gripper waits may extend duration')
            if config.get('record_video', False):
                from .execution_video import ExecutionVideo
                video = ExecutionVideo(config, health, config.get('video_dir') or str(path.with_suffix('')),
                                       execution_log=path.resolve())
                video.start(client.url, client.token)
                record('video_started', directory=str(video.writer.directory), includes_reset=reset)
                print('连续录像已开始：'+str(video.writer.directory)+'（front/wrist 各一个 MP4）', flush=True)
            if reset:
                pose_path = Path(config.get('initial_pose_path', 'configs/initial_pose.episode0.json'))
                pose, digest = load_initial_pose(pose_path)
                if not return_to_initial_pose(client, pose, digest, StopKeys(stop), log):
                    raise InterruptedError('initial-pose return interrupted')
            # Warm up only the GPU; the observation used below is acquired
            # after warm-up and remains bound to its own device token.
            image, state, _, _ = client.observe(enforce_timing=False)
            print('图像与关节反馈已取得；正在进行 3 次 GPU 推理预热。', flush=True)
            for _ in range(3):
                if stop.is_set():
                    break
                images=policy_images(image)
                policy.propose({**images,'observation.state':state})
            print('预热结束；模式：'+('实机执行' if execute else '只读预测'), flush=True)
            for index in range(chunks):
                if stop.is_set():
                    break
                start = time.monotonic()
                image, state, meta, observation_s = client.observe(enforce_timing=False)
                infer_start = time.monotonic()
                images=policy_images(image)
                chunk = policy.propose({**images,'observation.state':state})
                inference_s = time.monotonic() - infer_start
                record('inference', chunk_index=index, state=state.tolist(), action_chunk=np.asarray(chunk).tolist(),
                       observation_s=observation_s, inference_s=inference_s,
                       raw_gripper_scores=(getattr(policy, 'last_raw_action_chunk', np.asarray(chunk))[:,5].tolist()
                                           if binary_gripper else None))
                targets = select_targets(chunk, state, health, prediction_frames=prediction_frames,prefix=prefix,fps=fps,
                                         binary_gripper=binary_gripper)
                print(f'ACT {index+1}/{chunks}: state {state.astype(int).tolist()} -> first {targets[0].tolist()}, last {targets[-1].tolist()}; inference {inference_s*1000:.1f} ms', flush=True)
                if not execute:
                    completed += 1
                    continue
                if stop.is_set():
                    break
                if time.monotonic()-start >= settings['max_observation_age_s']:
                    raise SafetyError('ACT inference observation expired; no chunk sent')
                pending = uuid4().hex
                record('send_attempt', chunk_index=index, operation_id=pending, targets=targets.tolist())
                submitted += 1
                body={'request_id':pending, 'service_epoch':health['service_epoch'],
                      'observation_token':meta['observation_token'], 'actions':targets.tolist()}
                if binary_gripper:
                    body['binary_gripper'] = True
                elif gripper_mode=='feedback':
                    body['gripper_feedback_pacing']=True
                start_request_at = time.monotonic()
                result = request(client.url, client.token, '/v1/deploy/action-chunk/start', timeout=3,
                    body=body)
                start_request_s = time.monotonic() - start_request_at
                heartbeat_timing = []
                max_duration=(settings['act_gripper_pacing']['max_chunk_duration_s']
                              if gripper_mode=='feedback' else len(targets)/settings['fps'])
                if binary_gripper and settings.get('arm_feedback_pacing_supported'):
                    max_duration+=settings['arm_feedback_pacing']['max_total_wait_s']+.5
                deadline = time.monotonic()+5+max_duration
                wait_reported=False;arm_wait_reported=False
                while True:
                    if result.get('service_epoch') != health['service_epoch'] or result.get('operation_id') != pending:
                        raise RuntimeError('device chunk operation identity mismatch')
                    if result.get('status') != 'running':
                        break
                    if result.get('waiting_for_gripper') and not wait_reported:
                        print('  等待夹爪实测位置追上；保持已下发目标，不提高力矩。',flush=True)
                        wait_reported=True
                    if result.get('waiting_for_arm') and not arm_wait_reported:
                        print('  关节尚未跟上：保持上一目标，等待实测反馈；不跳帧、不追加更远目标。',flush=True)
                        arm_wait_reported=True
                    if stop.wait(.1) or time.monotonic() >= deadline:
                        raise InterruptedError('ACT execution interrupted or timed out')
                    heartbeat_at = time.monotonic()
                    result = request(client.url, client.token, '/v1/deploy/action-chunk/heartbeat', timeout=3,
                        body={'request_id':uuid4().hex, 'service_epoch':health['service_epoch'], 'operation_id':pending})
                    heartbeat_timing.append({'server_sent_s': heartbeat_at, 'round_trip_s': time.monotonic()-heartbeat_at})
                confirmed += int(result.get('motion_batches_sent', 0))
                record('chunk_result', chunk_index=index, result=result,
                       start_request_s=start_request_s, heartbeat_timing=heartbeat_timing)
                if (result.get('status') != 'succeeded' or result.get('actions_sent') != len(targets)
                        or result.get('motion_batches_sent') != len(targets)):
                    raise RuntimeError(f'device chunk did not finish ({result.get("actions_sent",0)}/{len(targets)} targets written): '+str(result.get('reason')))
                if gripper_mode=='feedback':
                    pacing=settings['act_gripper_pacing']
                    settled_tolerance=pacing.get('settled_tolerance_counts')
                    measured=np.asarray(result.get('state_counts',[]),dtype=float)
                    settled=(result.get('gripper_settled') is True
                             and result.get('gripper_completion')=='near_target_settled'
                             and type(settled_tolerance) in (int,float)
                             and 0<settled_tolerance<=26
                             and measured.shape==(6,) and np.isfinite(measured).all()
                             and abs(targets[-1,5]-measured[5])<=settled_tolerance)
                    if result.get('gripper_reached') is not True and not settled:
                        raise RuntimeError('device did not confirm final gripper feedback; no next chunk')
                pending = None
                completed += 1
                print('Measured after chunk:', result.get('state_counts'), '; targets written:', result.get('actions_sent'), flush=True)
                if binary_gripper:
                    print('  夹爪开合命令已下发；不等待空载闭合位置，未判定是否抓稳。', flush=True)
                if gripper_mode=='feedback':
                    print('  夹爪严格到位:', result.get('gripper_reached'),
                          '; 近目标稳定:', result.get('gripper_settled',False),
                          '; 误差:', result.get('error_counts',[None]*6)[5],
                          '; 反馈等待:', round(result.get('gripper_wait_s',0),3),'s',flush=True)
            image, state, _, _ = client.observe(enforce_timing=False)
            recording = finish_video('interrupted' if stop.is_set() else 'completed')
            result = {'model':'ACT', 'mode':'execute' if execute else 'shadow', 'completed_chunks':completed,
                      'submitted_operations':submitted, 'confirmed_wire_batches':confirmed,
                      'after_counts':state.astype(int).tolist(), 'interrupted':stop.is_set(), 'log':str(path)}
            if recording is not None:
                result['video'] = recording
            record('completed', **result)
            return result
        except BaseException as exc:
            record('error', error=type(exc).__name__+': '+str(exc), submitted_operations=submitted,
                   confirmed_wire_batches=confirmed, completed_chunks=completed)
            raise
        finally:
            primary_error=sys.exc_info()[1]
            try:
                if pending:
                    try:
                        result = request(client.url, client.token, '/v1/deploy/action-chunk/cancel', timeout=3,
                            body={'request_id':uuid4().hex, 'service_epoch':client.health['service_epoch'], 'operation_id':pending})
                        record('cancel', result=result)
                    except Exception as cleanup_error:
                        record('cancel_error',error=type(cleanup_error).__name__+': '+str(cleanup_error))
                        if primary_error is None:raise
                    finally:
                        try:
                            result = request(client.url, client.token, '/v1/deploy/disarm', timeout=3,
                                body={'request_id':uuid4().hex})
                            record('disarm', result=result)
                            if result.get('armed') is not False:
                                raise RuntimeError('device disarm unconfirmed')
                        except Exception as cleanup_error:
                            record('disarm_error',error=type(cleanup_error).__name__+': '+str(cleanup_error))
                            if primary_error is None:raise
            finally:
                try:
                    client.close()
                finally:
                    finish_video('interrupted' if stop.is_set() else 'failed')


def _main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/deploy.act.chunk.dual-5hz.json')
    parser.add_argument('--chunks', type=int, default=1)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--reset', action='store_true')
    parser.add_argument('--gripper-mode',choices=('feedback','fixed'),
                        help='feedback waits for gripper feedback; fixed uses the configured model rate')
    parser.add_argument('--log')
    parser.add_argument('--no-video', action='store_true', help='disable continuous execution recording')
    parser.add_argument('--video-dir', help='new directory for front.mp4, wrist.mp4 and frame timestamps')
    args = parser.parse_args(argv)
    if not 1 <= args.chunks <= 30:
        parser.error('--chunks must be 1..30')
    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text())
    if args.gripper_mode is not None:
        config['gripper_mode']=args.gripper_mode
    config['initial_pose_path'] = str(config_path.parent/config['initial_pose_file'])
    config['record_video'] = not args.no_video
    if args.video_dir:
        config['video_dir'] = args.video_dir
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    log = args.log or ('outputs/deploy/act-chunk-'+time.strftime('%Y%m%d-%H%M%S')+'-'+uuid4().hex[:6]+'.jsonl')
    result = run(config, log, chunks=args.chunks, execute=args.execute, reset=args.reset, stop=stop)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


def main(argv=None):
    try:
        return _main(argv)
    except Exception as exc:
        print('ACT 运行停止：'+type(exc).__name__+': '+str(exc), file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
