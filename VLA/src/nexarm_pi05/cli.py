"""NexArm pi0.5 CLI: validate, read-only doctor, shadow and explicit execution."""
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import sys
import threading
from uuid import uuid4
from PIL import Image
from .config import load_config, validate, integer
from .contract import Contract
from .hardware import act_modules, build_io, observe
from .pipeline import json_value, run
from .policy import MockPolicy, WebsocketPolicy, endpoint

def parser():
    import argparse
    p = argparse.ArgumentParser(description='NexArm camera/state/prompt → remote pi0.5 → guarded action')
    sub = p.add_subparsers(dest='command', required=True)
    for command in ('validate', 'doctor', 'run'):
        item = sub.add_parser(command)
        item.add_argument('--config', type=Path,
                          default=Path(__file__).resolve().parents[2] / 'configs' / 'server.dual.shadow.json',
                          help='configuration file (default: configs/server.dual.shadow.json, live read-only dual cameras)')
        item.add_argument('--host', help='pi0.5 IP/hostname or full ws:// / wss:// URL')
        item.add_argument('--port', type=int, help='pi0.5 service port')
        if command == 'doctor':
            item.add_argument('--connect', action='store_true', help='read-only arm/camera capture')
            item.add_argument('--policy', action='store_true', help='read server metadata; no inference')
            item.add_argument('--preview-dir', type=Path, help='save raw RGB PNGs; requires --connect')
        elif command == 'run':
            item.add_argument('--prompt', required=True)
            item.add_argument('--steps', type=int, default=20, help='number of action proposals/commands')
            item.add_argument('--log', type=Path, help='new JSONL file, never overwrites')
            item.add_argument('--execute', action='store_true', help='enable guarded robot commands; default shadow')
    return p

def doctor(cfg, *, connect_hardware=False, connect_policy=False, preview_dir=None):
    contract = Contract(cfg)
    hw = act_modules(cfg)
    report = {'config_valid': True, 'control_mode': cfg['control_mode'],
              'robot_backend': cfg['robot']['backend'], 'motion_commands_sent': 0,
              'hardware_module': hw.__file__, 'hardware_connected': False,
              'policy_connected': False, 'contract_confirmed': cfg['model']['contract_confirmed']}
    if preview_dir is not None and not connect_hardware:
        raise ValueError('--preview-dir requires --connect')
    with ExitStack() as stack:
        if connect_policy:
            policy = MockPolicy(cfg) if cfg['model']['backend'] == 'mock' else WebsocketPolicy(cfg['model'])
            stack.callback(policy.close)
            policy.connect()
            contract.check_metadata(policy.metadata)
            report.update(policy_connected=True, server_metadata=policy.metadata)
        if connect_hardware:
            arm, cameras = build_io(cfg)
            stack.callback(arm.close)
            stack.callback(cameras.close)
            arm.connect()
            cameras.start()
            obs = observe(cfg, arm, cameras)
            report.update(hardware_connected=True, simulation_only=arm.is_mock,
                          state=obs.state, raw_servo_counts=obs.raw_servo_counts,
                          images={name: list(frame.image.shape) for name, frame in obs.frames.items()})
            if preview_dir is not None:
                preview_dir.mkdir(parents=True, exist_ok=False)
                for index, frame in enumerate(obs.frames.values()):
                    Image.fromarray(frame.image).save(preview_dir / f'camera-{index}.png')
                (preview_dir / 'report.json').write_text(json.dumps(report, ensure_ascii=False, default=json_value, indent=2), encoding='utf-8')
    return report

def main(argv=None):
    args = parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
        if args.host is not None:
            cfg['model'].update(backend='websocket', host=args.host)
        if args.port is not None:
            cfg['model']['port'] = args.port
        cfg = validate(cfg)
        if args.command == 'validate':
            result = {'config_valid': True, 'control_mode': cfg['control_mode'],
                      'endpoint': endpoint(cfg['model']['host'], cfg['model']['port']) if cfg['model']['backend'] == 'websocket' and cfg['model'].get('host') else None,
                      'contract_confirmed': cfg['model']['contract_confirmed']}
        elif args.command == 'doctor':
            result = doctor(cfg, connect_hardware=args.connect, connect_policy=args.policy, preview_dir=args.preview_dir)
        else:
            integer(args.steps, 'steps', 1, 1000000000)
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            log_path = args.log or Path('runs') / f'{stamp}-{uuid4().hex[:8]}.jsonl'
            stopped = threading.Event()
            previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
            for sig in previous:
                signal.signal(sig, lambda *_: stopped.set())
            try:
                result = run(cfg, args.prompt, args.steps, log_path, execute=args.execute, stop_requested=stopped.is_set)
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
        print(json.dumps(result, ensure_ascii=False, default=json_value, indent=2))
        return 130 if result.get('interrupted') else 0
    except (Exception, KeyboardInterrupt) as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1
