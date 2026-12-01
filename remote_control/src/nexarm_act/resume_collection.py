"""Continue the shoes dataset in the server terminal, with offline preflight."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path

from .dataset import DatasetError, _check_resume_provenance, inspect_dataset, validate_dataset
from .passive import action_label, validate_config

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT / 'data/shoes-rack-aurora-dual-5hz-v001'


def preflight(root, config, repo_id):
    validate_config(config)
    if config['fps'] != 5 or config['camera']['fps'] != 5:
        raise DatasetError('Continuation requires configured 5Hz feedback and 5 FPS camera')
    if not Path(root).exists():
        return {'root':str(Path(root).resolve()),'repo_id':repo_id,'fps':5,
                'episodes':0,'frames':0,'next_episode_index':0,'resume':False,
                'hardware_contacted':False,'motion_commands_sent':0}
    summary = inspect_dataset(root)
    report = validate_dataset(root)
    if not report['valid']:
        raise DatasetError(str(report['errors']))
    session = summary['session']
    if summary['fps'] != 5:
        raise DatasetError('Dataset is not converted to 5Hz; never mix rates in one directory')
    mode = config.get('action_schema', 'servo_counts_binary_gripper')
    if session['repo_id'] != repo_id or session['control_mode'] != mode:
        raise DatasetError('Continuation dataset identity/control mode mismatch')
    if tuple(session['image_shape']) != (config['camera']['height'], config['camera']['width'], 3):
        raise DatasetError('Continuation camera resolution mismatch')
    labels = action_label(config['action_offset_frames'], config.get('gripper', {}).get('closed_threshold_count', 1965))
    if mode == 'servo_counts':
        labels.pop('gripper_label')
    _check_resume_provenance(session['provenance'],
        {'action_label': labels,
         'simulation_only': False, 'camera': config['camera'],
         **({'cameras':config['cameras']} if config.get('cameras') else {})}, mode)
    expected_keys=['observation.images.'+name for name in config.get('cameras',{'front':config['camera']})]
    if set(session.get('camera_keys',['observation.images.front']))!=set(expected_keys):
        raise DatasetError('Continuation camera features differ')
    return {'root': str(Path(root).resolve()), 'repo_id': repo_id, 'fps': 5,
            'episodes': summary['total_episodes'], 'frames': summary['total_frames'],
            'next_episode_index': summary['total_episodes'], 'resume': True,
            'hardware_contacted': False, 'motion_commands_sent': 0}


def main(argv=None, *, device_session=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=PROJECT / 'configs/factory.server.json')
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--repo-id', default='local/nexarm-shoes-rack-aurora-dual-5hz-v001')
    p.add_argument('--operator', default='liuyutong')
    p.add_argument('--shoe-id', default='shoe01')
    p.add_argument('--scene-id', default='shoe_rack01')
    p.add_argument('--session-id', default='rack_aurora01')
    p.add_argument('--task', default='pick up the shoe and place it on the shoe rack')
    p.add_argument('--check-only', action='store_true', help='Offline metadata check; no device or network access')
    args = p.parse_args(argv)
    config = json.loads(args.config.read_text())
    report = preflight(args.root, config, args.repo_id)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if args.check_only:
        return 0
    from .passive import main as collect
    command = ['record', '--config', str(args.config.resolve()), '--root', str(args.root.resolve()),
               '--repo-id', args.repo_id]
    if report['resume']:command.append('--resume')
    for name in ('operator', 'shoe_id', 'scene_id', 'session_id', 'task'):
        command.extend(['--' + name.replace('_', '-'), getattr(args, name)])
    with device_session(config) if device_session else nullcontext():
        return collect(command)


if __name__ == '__main__':
    raise SystemExit(main())
