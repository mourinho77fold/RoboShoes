import copy
import json
from pathlib import Path

import pytest

from nexarm_act import resume_collection as rc
from nexarm_act.dataset import DatasetError
from nexarm_act.passive import action_label


def fixture(monkeypatch):
    config = json.loads((Path(__file__).resolve().parents[1] / 'configs/factory.server.json').read_text())
    session = {'repo_id': 'local/test', 'control_mode': 'servo_counts_binary_gripper', 'image_shape': [480, 640, 3],
               'camera_keys':['observation.images.front','observation.images.wrist'],
               'provenance': {'action_label': action_label(1), 'simulation_only': False,
                              'camera': copy.deepcopy(config['camera']),
                              'cameras':copy.deepcopy(config['cameras'])}}
    summary = {'session': session, 'fps': 5, 'total_episodes': 51, 'total_frames': 3366}
    monkeypatch.setattr(rc, 'inspect_dataset', lambda root: summary)
    monkeypatch.setattr(rc, 'validate_dataset', lambda root: {'valid': True})
    return config, summary


def test_continuation_uses_episode51_without_opening_hardware(monkeypatch, tmp_path):
    config, summary = fixture(monkeypatch)
    report = rc.preflight(tmp_path, config, 'local/test')
    assert report['next_episode_index'] == 51 and report['resume']
    assert report['fps'] == 5 and not report['hardware_contacted']


@pytest.mark.parametrize('change', ['old30hz', 'wrong_repo', 'wrong_mount', 'wrong_label', 'simulation'])
def test_resume_still_rejects_incompatible_datasets(monkeypatch, tmp_path, change):
    config, summary = fixture(monkeypatch)
    if change == 'old30hz': summary['fps'] = 30
    if change == 'wrong_repo': summary['session']['repo_id'] = 'wrong/repo'
    if change == 'wrong_mount': summary['session']['provenance']['camera']['mount'] = 'eye_in_hand'
    if change == 'wrong_label': summary['session']['provenance']['action_label'] = action_label(6)
    if change == 'simulation': summary['session']['provenance']['simulation_only'] = True
    with pytest.raises(DatasetError):
        rc.preflight(tmp_path, config, 'local/test')


def test_entry_passes_same_root_and_explicit_resume(monkeypatch, tmp_path):
    from nexarm_act import passive
    fixture(monkeypatch)
    seen = []
    monkeypatch.setattr(passive, 'main', lambda argv: seen.append(argv) or 0)
    rc.main(['--root', str(tmp_path), '--repo-id', 'local/test'])
    assert len(seen) == 1 and '--resume' in seen[0]
    assert seen[0][seen[0].index('--root') + 1] == str(tmp_path.resolve())


def test_new_directory_starts_episode_zero_without_resume(monkeypatch,tmp_path):
    from nexarm_act import passive
    seen=[]
    monkeypatch.setattr(passive,'main',lambda argv:seen.append(argv) or 0)
    rc.main(['--root',str(tmp_path/'fresh')])
    assert '--resume' not in seen[0]


def test_old_single_view_dataset_is_rejected(monkeypatch,tmp_path):
    config,summary=fixture(monkeypatch)
    summary['session']['provenance'].pop('cameras')
    summary['session']['camera_keys']=['observation.images.front']
    with pytest.raises(DatasetError,match='camera'):
        rc.preflight(tmp_path,config,'local/test')
