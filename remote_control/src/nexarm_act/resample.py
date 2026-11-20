"""Offline integer-stride resampling of passive LeRobot v2.1 demonstrations.

Rebuild future-state labels; never subsample the old one-frame action column.
The source is immutable and the destination must be new. No hardware access.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from .dataset import (CAMERA_KEY, DatasetError, V21Recorder,
                      _read_json, _read_jsonl, _write_json, inspect_dataset, validate_dataset)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def file_manifest(root):
    root = Path(root).resolve()
    return {str(p.relative_to(root)): sha256(p)
            for p in sorted(root.rglob('*')) if p.is_file()}


def retained_indices(length, source_fps, target_fps):
    if (type(source_fps) is not int or type(target_fps) is not int
            or target_fps < 1 or source_fps <= target_fps or source_fps % target_fps):
        raise ValueError('Require positive target_fps strictly dividing source_fps')
    stride = source_fps // target_fps
    # Every action must have a real future observation within the same episode.
    indices = np.arange(0, max(0, length - stride), stride, dtype=np.int64)
    if not len(indices):
        raise ValueError('Episode too short for a future-state label at target fps')
    return indices, indices + stride


def motion_stats(state, action):
    state, action = np.asarray(state), np.asarray(action)
    equal = np.all(state == action, axis=1)
    def longest(mask):
        best = run = 0
        for value in mask:
            run = run + 1 if value else 0
            best = max(best, run)
        return best
    return {'frames': len(state), 'state_equals_action': int(equal.sum()),
            'state_equals_action_fraction': float(equal.mean()),
            'longest_hold_frames': longest(equal),
            'consecutive_equal_actions': int(np.all(action[1:] == action[:-1], axis=1).sum()),
            'longest_identical_action_run_frames': 1 + longest(np.all(action[1:] == action[:-1], axis=1)),
            'state_span_counts': np.ptp(state, axis=0).tolist(),
            'entire_episode_static': bool(np.all(state == state[0]) and np.all(action == state[0]))}


def remap_timing(rows, observation, future, stride, source_fps):
    old, new = rows[observation], rows[future]
    result = copy.deepcopy(old)
    result.update(source_frame_index=int(observation), action_source_frame_index=int(future),
                  source_timestamp=old['timestamp'], source_fps=source_fps,
                  resampling_stride=stride, action_offset_frames=1,
                  action_label='future_measured_state', motion_command_sent=False,
                  action_observation_offset_s=(new['state_receive_monotonic_s']
                                              - old['state_receive_monotonic_s']),
                  action_state_request_monotonic_s=new['state_request_monotonic_s'],
                  action_state_receive_monotonic_s=new['state_receive_monotonic_s'])
    if result['action_observation_offset_s'] <= 0:
        raise DatasetError('Nonmonotonic source action timing')
    return result


def episode_paths(root, info, ep):
    args = dict(episode_index=ep, episode_chunk=ep // info['chunks_size'], video_key=CAMERA_KEY)
    return Path(root) / info['data_path'].format(**args), Path(root) / info['video_path'].format(**args)


def convert(source, destination, target_fps=5):
    import av
    import pyarrow.parquet as pq
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists() or source in destination.parents:
        raise DatasetError('Destination must be new and outside the source directory')
    summary = inspect_dataset(source)
    source_validation = validate_dataset(source, deep=True)
    if not source_validation['valid']:
        raise DatasetError(str(source_validation))
    session, info = summary['session'], summary['info']
    if session['control_mode'] != 'servo_counts':
        raise DatasetError('This converter expects servo-count feedback')
    expected = {'source': 'future_measured_state', 'offset_frames': 1,
                'actual_controller_command_observed': False, 'pairing': 'within_episode_only'}
    if session['provenance'].get('action_label') != expected:
        raise DatasetError('Source must use known within-episode next-feedback labels')
    plans = [retained_indices(ep['length'], summary['fps'], target_fps) for ep in summary['episodes']]
    stride = summary['fps'] // target_fps
    original_hashes = file_manifest(source)
    lineage = {'schema_version': 1, 'operation': 'uniform_stride_rebuild_future_state',
               'source_root': str(source), 'source_fps': summary['fps'], 'target_fps': target_fps,
               'stride': stride, 'phase': 0, 'source_total_episodes': summary['total_episodes'],
               'source_total_frames': summary['total_frames'], 'source_files_sha256': original_hashes,
               'label': 'RGB[i],state[i] -> state[i+stride]; within episode only',
               'interpolated_frames': 0, 'synthetic_actions': 0, 'hardware_synchronized': False}
    provenance = copy.deepcopy(session['provenance'])
    provenance['camera']['fps'] = target_fps
    with V21Recorder(session['repo_id'], destination, target_fps, robot_type=session['robot_type'],
                     image_shape=tuple(session['image_shape']), control_mode=session['control_mode'],
                     provenance=provenance, image_writer_threads=4) as recorder:
        _write_json(destination / 'meta/nexarm/resampling.json', lineage)
        for episode, (indices, future) in zip(summary['episodes'], plans):
            ep = episode['episode_index']
            data_path, video_path = episode_paths(source, info, ep)
            table = pq.read_table(data_path)
            states = np.asarray(table['observation.state'].to_pylist(), dtype=np.float32)
            old_actions = np.asarray(table['action'].to_pylist(), dtype=np.float32)
            if not np.array_equal(old_actions[:-1], states[1:]):
                raise DatasetError(f'episode {ep}: original labels violate declared convention')
            timing = _read_jsonl(source / f'meta/nexarm/episode_{ep:06d}.timing.jsonl')
            sidecar = _read_json(source / f'meta/nexarm/episode_{ep:06d}.json')
            tasks = {row['task_index']: row['task'] for row in _read_jsonl(source / 'meta/tasks.jsonl')}
            cursor = 0
            with av.open(str(video_path)) as container:
                for source_index, frame in enumerate(container.decode(video=0)):
                    if cursor < len(indices) and source_index == indices[cursor]:
                        image = frame.to_ndarray(format='rgb24')
                        audit = remap_timing(timing, source_index, int(future[cursor]), stride, summary['fps'])
                        audit['source_decoded_rgb_sha256'] = hashlib.sha256(image.tobytes()).hexdigest()
                        recorder.add_frame(states[source_index], states[future[cursor]], image, timing=audit,
                                           task=tasks[table['task_index'][source_index].as_py()])
                        cursor += 1
            if cursor != len(indices):
                raise DatasetError(f'episode {ep}: missing selected video frames')
            recorder.provenance = copy.deepcopy(sidecar['provenance'])
            recorder.provenance['camera']['fps'] = target_fps
            metadata = {**sidecar.get('metadata', {}), 'raw_observations': len(indices) + 1,
                        'unlabeled_tail_frames': 1, 'original_episode_metadata': sidecar.get('metadata', {}),
                        'resampling': {'stride': stride, 'phase': 0, 'source_length': len(states),
                                       'source_saved_at_utc': sidecar.get('saved_at_utc')}}
            recorder.save_episode(sidecar.get('success'), sidecar.get('outcome'), metadata=metadata)
            print(f'converted episode {ep}: {len(states)} -> {len(indices)} frames', flush=True)
    if file_manifest(source) != original_hashes:
        raise DatasetError('Source changed during conversion; do not install destination')
    return verify(source, destination)


def verify(source, destination):
    """Check every table row, timing pair and decoded RGB against its source."""
    import av
    import pyarrow.parquet as pq
    source, destination = Path(source).resolve(), Path(destination).resolve()
    old, new = inspect_dataset(source), inspect_dataset(destination)
    validation = validate_dataset(destination, deep=True)
    if not validation['valid']:
        raise DatasetError(str(validation))
    if old['total_episodes'] != new['total_episodes']:
        raise DatasetError('Episode count changed')
    lineage = _read_json(destination / 'meta/nexarm/resampling.json')
    if file_manifest(source) != lineage['source_files_sha256']:
        raise DatasetError('Source backup differs from conversion manifest')
    report = {'valid': True, 'fps': new['fps'], 'total_episodes': new['total_episodes'],
              'total_frames': new['total_frames'], 'source_total_frames': old['total_frames'],
              'source_backup': str(source), 'episodes': [], 'hardware_synchronized': False,
              'action_source': 'next 5Hz measured follower state; not observed leader commands'}
    for episode in old['episodes']:
        ep = episode['episode_index']
        old_data, old_video = episode_paths(source, old['info'], ep)
        new_data, new_video = episode_paths(destination, new['info'], ep)
        ot, nt = pq.read_table(old_data), pq.read_table(new_data)
        states = np.asarray(ot['observation.state'].to_pylist(), dtype=np.float32)
        out_state = np.asarray(nt['observation.state'].to_pylist(), dtype=np.float32)
        out_action = np.asarray(nt['action'].to_pylist(), dtype=np.float32)
        indices, future = retained_indices(len(states), old['fps'], new['fps'])
        if not (np.array_equal(out_state, states[indices]) and np.array_equal(out_action, states[future])):
            raise DatasetError(f'episode {ep}: state/action source mapping mismatch')
        timing = _read_jsonl(destination / f'meta/nexarm/episode_{ep:06d}.timing.jsonl')
        source_timing = _read_jsonl(source / f'meta/nexarm/episode_{ep:06d}.timing.jsonl')
        for t, i, j in zip(timing, indices, future):
            expected = remap_timing(source_timing, int(i), int(j), old['fps']//new['fps'], old['fps'])
            if any(t.get(k) != v for k, v in expected.items() if k not in ('frame_index', 'timestamp')):
                raise DatasetError(f'episode {ep}: timing/action alignment mismatch')
        before = _read_json(source / f'meta/nexarm/episode_{ep:06d}.json')
        after = _read_json(destination / f'meta/nexarm/episode_{ep:06d}.json')
        if any(before.get(k) != after.get(k) for k in ('success', 'outcome')):
            raise DatasetError(f'episode {ep}: outcome changed')
        image_error = []
        with av.open(str(old_video)) as original, av.open(str(new_video)) as output:
            stream = output.streams.video[0]
            if float(stream.average_rate) != new['fps']:
                raise DatasetError(f'episode {ep}: wrong encoded video fps')
            decoded_output = iter(output.decode(video=0))
            cursor = 0
            for source_index, frame in enumerate(original.decode(video=0)):
                if cursor >= len(indices) or source_index != indices[cursor]:
                    continue
                expected_rgb = frame.to_ndarray(format='rgb24')
                if hashlib.sha256(expected_rgb.tobytes()).hexdigest() != timing[cursor]['source_decoded_rgb_sha256']:
                    raise DatasetError(f'episode {ep}: source RGB hash mismatch')
                actual = next(decoded_output)
                if abs(float(actual.time) - cursor / new['fps']) > 1e-4:
                    raise DatasetError(f'episode {ep}: video timestamp mismatch')
                mae = float(np.abs(actual.to_ndarray(format='rgb24').astype(np.int16)
                                   - expected_rgb.astype(np.int16)).mean())
                image_error.append(mae)
                cursor += 1
            if cursor != len(indices) or next(decoded_output, None) is not None or max(image_error) > 15:
                raise DatasetError(f'episode {ep}: encoded RGB/source verification failed')
        metrics = motion_stats(out_state, out_action)
        metrics.update(episode_index=ep, original=motion_stats(states, np.asarray(ot['action'].to_pylist())),
                       image_pairs_verified=cursor, decoded_rgb_mae_max=max(image_error),
                       action_horizon_mean_s=float(np.mean([t['action_observation_offset_s'] for t in timing])))
        report['episodes'].append(metrics)
    report['state_equals_action'] = sum(e['state_equals_action'] for e in report['episodes'])
    report['state_equals_action_fraction'] = report['state_equals_action'] / report['total_frames']
    report['original_state_equals_action_fraction'] = (sum(e['original']['state_equals_action'] for e in report['episodes'])
                                                      / old['total_frames'])
    report['entirely_static_episodes'] = [e['episode_index'] for e in report['episodes'] if e['entire_episode_static']]
    report['longest_hold_frames'] = max(e['longest_hold_frames'] for e in report['episodes'])
    _write_json(destination / 'meta/nexarm/resampling-validation.json', report)
    return report


def historical_source(root, relative_path, expected_sha256):
    """Resolve historical provenance after migration, without changing pose bytes."""
    root = Path(root).resolve()
    candidate = (root / relative_path).resolve()
    if not candidate.is_relative_to(root):
        raise DatasetError('Historical source path escapes dataset')
    if candidate.is_file() and sha256(candidate) == expected_sha256:
        return candidate
    lineage = _read_json(root / 'meta/nexarm/resampling.json')
    if lineage['source_files_sha256'].get(relative_path) != expected_sha256:
        raise DatasetError('Historical file digest not present in resampling manifest')
    backup = Path(lineage['source_root']).resolve()
    candidate = (backup / relative_path).resolve()
    if not candidate.is_relative_to(backup) or not candidate.is_file() or sha256(candidate) != expected_sha256:
        raise DatasetError('Historical source backup is missing or corrupt')
    return candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--fps', type=int, default=5)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    result = verify(args.source, args.destination) if args.verify_only else convert(args.source, args.destination, args.fps)
    print(json.dumps({k: v for k, v in result.items() if k != 'episodes'}, indent=2))


if __name__ == '__main__':
    main()
