"""One-shot initialization on the Ubuntu computer physically attached to NexArm.

Stop the existing device service before opening its serial port. Never changes
commissioning flags in the supplied local configuration.
"""
import argparse
import json
from pathlib import Path
import signal
import threading

from .hardware import act_modules
from .initialize import load_target, move_controller, preflight


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path, help='existing hardware-validated deploy.factory.local.json')
    parser.add_argument('--target', type=Path, default=Path(__file__).resolve().parents[2] / 'configs/initial_pose.episode0.json')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--enable-motion', action='store_true')
    parser.add_argument('--leader-off', action='store_true', help='operator declares the ESP-NOW leader is powered off')
    parser.add_argument('--audit', required=True, type=Path)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    target = load_target(args.target)
    if not args.execute:
        print(json.dumps({'target': target, 'motion_commands_sent': 0}, ensure_ascii=False, indent=2))
        return 0
    preflight({'ok': True, 'hardware_connected': True, 'simulation_only': False, 'fault': None,
               'local_motion_enabled': args.enable_motion, 'leader_off_declared': args.leader_off,
               'calibration_id': config.get('calibration_id'), 'safety': config['safety']}, target['target_counts'])
    act_modules({})
    from nexarm_act.factory_control import FactoryController, FactorySerial
    transport = FactorySerial(config['robot'])
    controller = FactoryController(config, transport, allow_motion=args.enable_motion,
                                   leader_off=args.leader_off, audit_path=args.audit)
    stopped = threading.Event()
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    for sig in previous:
        signal.signal(sig, lambda *_: stopped.set())
    try:
        transport.connect()
        result = move_controller(controller, target['target_counts'], stop_requested=stopped.is_set)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    finally:
        controller.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    raise SystemExit(main())
