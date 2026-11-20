import copy
import json
from pathlib import Path
import struct
import threading
import numpy as np
import pytest

from nexarm_pi05.hardware import act_modules
from nexarm_pi05.initialize import load_target, move_controller, preflight

ROOT = Path(__file__).resolve().parents[1]
TARGET = [2013, 2345, 1862, 3075, 1995, 1194]

class Clock:
    def __init__(self):
        self.now = 1.
    def __call__(self):
        return self.now
    def sleep(self, seconds):
        self.now += seconds

class Transport:
    def __init__(self, controller, follow=True, fail=False):
        self.controller, self.follow, self.fail = controller, follow, fail
        self.writes = []
    def write(self, payload, *, deadline):
        if self.fail:
            raise OSError('injected partial serial write')
        assert len(payload) == 84
        positions = [struct.unpack_from('<H', payload, i * 14 + 7)[0] for i in range(6)]
        self.writes.append(positions)
        if self.follow:
            self.controller.state = np.array(positions, dtype=float)

class Controller:
    def __init__(self):
        act_modules({})
        self.lock = threading.RLock()
        self.config = json.loads((ROOT.parent / 'local_control/configs/deploy.factory.local.json').read_text())
        # This fixture is a simulated commissioned controller, never a file edit.
        self.config['calibration_id'] = 'test-simulation-only'
        self.config['safety']['validated_on_hardware'] = True
        self.limits = {key: np.array(self.config['safety'][key]) for key in
                       ('lower', 'upper', 'max_step', 'max_tracking_error', 'max_velocity_counts_s')}
        self.allow_motion, self.leader_off, self.fault, self.lease = True, True, None, None
        self.motion_batches_sent = 0
        self.state = np.array([2019, 3140, 1052, 2085, 2097, 1254], dtype=float)
        self.transport = Transport(self)
        self.events = []
    def read(self):
        return self.state.copy(), {}, 0., 0.
    def _bounds(self, value):
        if np.any(value < self.limits['lower']) or np.any(value > self.limits['upper']):
            raise ValueError('bounds')
    def log(self, event, **_):
        self.events.append(event)

def health(controller):
    return {'ok': True, 'hardware_connected': True, 'simulation_only': False, 'fault': controller.fault,
            'local_motion_enabled': controller.allow_motion, 'leader_off_declared': controller.leader_off,
            'calibration_id': controller.config['calibration_id'], 'safety': controller.config['safety']}

def test_latched_chunk_fault_reports_real_reason_and_frame_count():
    c = Controller()
    h = health(c)
    h.update(fault='SafetyError: pi chunk target too far from measured feedback',
             service_revision='factory-deploy-pi-chunk-v12',
             pi_chunk_status={'status':'failed','actions_sent':9,'actions_total':10})
    with pytest.raises(RuntimeError, match='fault latched.*target too far.*written=9/10'):
        preflight(h, TARGET)
    assert c.transport.writes == []


def test_tracking_stop_reset_requirement_does_not_block_initialization_preflight():
    c = Controller()
    h = health(c)
    h.update(fault=None, reset_required=True,
             service_revision='factory-deploy-tracking-recovery-v16',
             last_tracking_stop={'reason':'TrackingStop: target too far', 'actions_sent':9},
             pi_chunk_status={'status':'failed','actions_sent':9,'actions_total':10})
    preflight(h, TARGET)
    assert h['reset_required'] and c.transport.writes == []


@pytest.mark.parametrize('field,value', [('ok',False), ('hardware_connected',False), ('simulation_only',True)])
def test_readiness_error_names_the_missing_condition(field,value):
    c = Controller()
    h = health(c); h[field] = value
    with pytest.raises(RuntimeError, match=field):
        preflight(h, TARGET)
    assert c.transport.writes == []


def test_saved_episode_zero_target():
    target = load_target(ROOT / 'configs/initial_pose.episode0.json')
    assert target['target_counts'] == TARGET
    assert target['episode_index'] == 0 and target['frame_index'] == 0
    assert target['state_key'] == 'observation.state'

def test_incremental_move_reaches_measured_target():
    c, clock = Controller(), Clock()
    start = c.state.copy()
    result = move_controller(c, TARGET, clock=clock, sleep=clock.sleep)
    assert result['within_tolerance']
    assert np.all(np.abs(c.state - TARGET) <= 6)
    writes = np.array(c.transport.writes)
    deltas = np.abs(np.diff(np.vstack([start, writes]), axis=0))
    assert np.all(deltas <= c.limits['max_step'])
    assert c.motion_batches_sent == len(writes)
    assert c.fault is None

@pytest.mark.parametrize('flag', ['local_motion_enabled', 'leader_off_declared'])
def test_missing_local_gate_never_writes(flag):
    c = Controller()
    h = health(c)
    h[flag] = False
    with pytest.raises(RuntimeError, match=flag):
        preflight(h, TARGET)
    assert c.transport.writes == []

def test_unvalidated_configuration_never_writes():
    c, clock = Controller(), Clock()
    c.config['safety']['validated_on_hardware'] = False
    with pytest.raises(RuntimeError, match='not validated'):
        move_controller(c, TARGET, clock=clock, sleep=clock.sleep)
    assert c.transport.writes == []


def test_scoped_reset_evidence_is_only_accepted_for_device_reset_worker():
    c = Controller()
    h = health(c)
    h['calibration_id'] = None
    h['safety']['validated_on_hardware'] = False
    h['reset_io_qualified'] = True
    h['initial_pose'] = {'target_counts': TARGET}
    preflight(h, TARGET, allow_reset_io=True)
    with pytest.raises(RuntimeError, match='not validated'):
        preflight(h, TARGET)
    h['reset_io_qualified'] = False
    with pytest.raises(RuntimeError, match='not validated'):
        preflight(h, TARGET, allow_reset_io=True)
    h['commissioning_skipped']=True
    preflight(h,TARGET,allow_reset_io=True)
    with pytest.raises(RuntimeError,match='not validated'):preflight(h,TARGET)

def test_out_of_bounds_target_never_writes():
    c, clock = Controller(), Clock()
    with pytest.raises(ValueError, match='exceeds'):
        move_controller(c, [2013, 2345, 1862, 4000, 1995, 1194], clock=clock, sleep=clock.sleep)
    assert c.transport.writes == []

def test_already_at_target_writes_nothing():
    c, clock = Controller(), Clock()
    c.state = np.array(TARGET, dtype=float)
    result = move_controller(c, TARGET, clock=clock, sleep=clock.sleep)
    assert result['motion_batches_sent'] == 0

def test_interruption_blocks_motion():
    c, clock = Controller(), Clock()
    with pytest.raises(InterruptedError):
        move_controller(c, TARGET, stop_requested=lambda: True, clock=clock, sleep=clock.sleep)
    assert c.transport.writes == []

def test_write_failure_latches_fault_and_never_retries():
    c, clock = Controller(), Clock()
    c.transport.fail = True
    with pytest.raises(OSError, match='partial'):
        move_controller(c, TARGET, clock=clock, sleep=clock.sleep)
    assert c.transport.writes == []
    assert c.fault.startswith('OSError')

def test_unresponsive_feedback_times_out_without_large_target_jump():
    c, clock = Controller(), Clock()
    c.transport.follow = False
    with pytest.raises(TimeoutError):
        move_controller(c, TARGET, timeout_s=.5, clock=clock, sleep=clock.sleep)
    assert np.max(np.abs(np.array(c.transport.writes) - c.state)) <= 12

def test_armed_policy_excludes_initialization():
    c, clock = Controller(), Clock()
    c.lease = 'active-policy-lease'
    with pytest.raises(RuntimeError, match='armed'):
        move_controller(c, TARGET, clock=clock, sleep=clock.sleep)
    assert c.transport.writes == []
