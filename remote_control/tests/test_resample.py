import json

import numpy as np
import pytest

from nexarm_act.dataset import DatasetError
from nexarm_act.resample import (file_manifest, historical_source, motion_stats,
                                 remap_timing, retained_indices, sha256)


def test_stride_labels_use_next_retained_state_not_old_action():
    # Simulate 200ms firmware feedback blocks inside a 30Hz recording.
    state = np.repeat(np.arange(5), 6)[:, None] * np.ones((1, 6))
    ix, future = retained_indices(len(state), 30, 5)
    np.testing.assert_array_equal(ix, [0, 6, 12, 18])
    np.testing.assert_array_equal(future, [6, 12, 18, 24])
    assert not np.any(np.all(state[ix] == state[future], axis=1))
    assert np.all(state[ix] == state[ix + 1])  # naive old-label subsampling fails
    np.testing.assert_array_equal(state[future][:-1], state[ix][1:])


@pytest.mark.parametrize('length', [7, 12, 13, 599, 543, 600])
def test_no_tail_duplication_or_cross_episode_labels(length):
    ix, future = retained_indices(length, 30, 5)
    assert ix[0] == 0
    assert np.all(np.diff(ix) == 6)
    assert np.all(future == ix + 6)
    assert future[-1] < length
    assert len(ix) == (length - 1) // 6


@pytest.mark.parametrize('length,source,target', [(6, 30, 5), (100, 30, 7), (10, 5, 5), (10, 5, 30)])
def test_invalid_resampling_is_rejected(length, source, target):
    with pytest.raises(ValueError):
        retained_indices(length, source, target)


def test_true_holds_are_preserved_and_reported():
    state = np.array([[0] * 6, [0] * 6, [0] * 6, [1] * 6])
    action = np.array([[0] * 6, [0] * 6, [1] * 6, [2] * 6])
    result = motion_stats(state, action)
    assert result['state_equals_action'] == 2
    assert result['longest_hold_frames'] == 2
    assert not result['entire_episode_static']
    assert motion_stats(state[:2], action[:2])['entire_episode_static']


def test_timing_uses_future_source_feedback_and_keeps_source_camera():
    rows = [{'timestamp': i/30, 'state_receive_monotonic_s': 10 + i/30,
             'state_request_monotonic_s': 10 + i/30 - .005,
             'camera_frame_number': i + 123} for i in range(20)]
    result = remap_timing(rows, 0, 6, 6, 30)
    assert result['camera_frame_number'] == 123
    assert result['source_frame_index'] == 0 and result['action_source_frame_index'] == 6
    assert result['action_offset_frames'] == 1
    assert result['action_observation_offset_s'] == pytest.approx(.2)
    assert result['action_state_receive_monotonic_s'] == rows[6]['state_receive_monotonic_s']
    assert 'source_frame_index' not in rows[0]


def test_historical_source_follows_verified_manifest_without_changing_pose(tmp_path):
    root, backup = tmp_path/'canonical', tmp_path/'backup'
    root.mkdir(); backup.mkdir()
    original = backup/'data.parquet'; original.write_bytes(b'original')
    (root/'data.parquet').write_bytes(b'converted')
    (root/'meta/nexarm').mkdir(parents=True)
    manifest = {'source_root': str(backup), 'source_files_sha256': file_manifest(backup)}
    (root/'meta/nexarm/resampling.json').write_text(json.dumps(manifest))
    assert historical_source(root, 'data.parquet', sha256(original)) == original
    with pytest.raises(DatasetError):
        historical_source(root, '../backup/data.parquet', sha256(original))
    digest = sha256(original)
    original.write_bytes(b'corrupt')
    with pytest.raises(DatasetError):
        historical_source(root, 'data.parquet', digest)
