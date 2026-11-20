from types import SimpleNamespace
import json
import time
import numpy as np
import pytest
from nexarm_act.hardware import (
    AdvisoryLock, Command, HardwareError, KeyboardCommandSource, LeaderPoseSource,
    JsonlCommandSource, MockArm, MockCamera, MotionDisabledError, NexArmAdapter,
    ObservationReader, RealSenseCamera, SafeExecutor, SafetyError, SafetyLimits,
    device_identity, make_arm, make_camera, quantize_action, vector6,
)


def limits(**kwargs):
    values = dict(lower=[100,-100,20,-90,-90,0], upper=[400,100,500,90,90,90],
                  max_step=[5,5,5,3,3,3], max_tracking_error=[10,10,10,5,5,5],
                  max_feedback_age_s=.25)
    values.update(kwargs)
    return SafetyLimits.from_config(values)


def test_mock_observation_and_safe_dispatch():
    arm = MockArm().connect()
    camera = MockCamera(width=32, height=24).start()
    observation = ObservationReader(arm, camera).read()
    assert observation.image.shape == (24,32,3)
    assert observation.image.dtype == np.uint8
    assert observation.state.dtype == np.float32
    assert observation.capture_monotonic_s <= observation.state_monotonic_s
    assert observation.raw_servo_counts is None
    executor = SafeExecutor(arm, limits(), enable_motion=True)
    actual = executor.execute([201.4,0,200,0.16,0,0], duration_ms=200)
    np.testing.assert_allclose(actual, [201,0,200,.2,0,0])
    assert arm.commands[-1]["wait"] is False
    assert len(arm.ik_checks) == 1
    executor.close()
    camera.close()
    assert len(arm.commands) == 1


@pytest.mark.parametrize("value", [[1]*5,[1]*7,[True]*6,[0,0,np.nan,0,0,0], ["1"]*6])
def test_invalid_vector(value):
    with pytest.raises(ValueError):
        vector6(value)


def test_explicit_enable_and_hardware_validation():
    arm = MockArm().connect()
    with pytest.raises(MotionDisabledError):
        SafeExecutor(arm, limits()).execute(arm.read_state())
    arm.is_mock = False
    with pytest.raises(SafetyError, match="validated"):
        SafeExecutor(arm, limits(), enable_motion=True).execute(arm.read_state())
    assert not arm.commands


def test_bounds_and_step_are_rejected_without_clipping():
    arm = MockArm().connect()
    executor = SafeExecutor(arm, limits(), enable_motion=True)
    with pytest.raises(SafetyError, match="bounds"):
        executor.execute([450,0,200,0,0,0])
    with pytest.raises(SafetyError, match="max_step"):
        executor.execute([220,0,200,0,0,0])
    assert executor.faulted
    assert not arm.commands
    with pytest.raises(SafetyError, match="faulted"):
        executor.execute([201,0,200,0,0,0])


def test_transport_fault_never_retried_and_close_sends_no_motion():
    arm = MockArm().connect()
    arm.fail_on_move = True
    executor = SafeExecutor(arm, limits(), enable_motion=True)
    with pytest.raises(HardwareError, match="injected"):
        executor.execute([201,0,200,0,0,0])
    assert executor.faulted
    assert len(arm.ik_checks) == 1
    with pytest.raises(SafetyError):
        executor.execute([201,0,200,0,0,0])
    executor.close()
    assert arm.commands == []


def test_fresh_feedback_timeout_latches():
    arm = MockArm().connect()
    original = arm.read_state
    def slow():
        time.sleep(.005)
        return original()
    arm.read_state = slow
    executor = SafeExecutor(arm, limits(max_feedback_age_s=.001), enable_motion=True)
    with pytest.raises(SafetyError, match="feedback"):
        executor.execute([201,0,200,0,0,0])
    assert not arm.commands


def test_quantization_matches_sdk_ties_even():
    np.testing.assert_allclose(quantize_action([200.5,.5,200.5,.25,.5,.5]), [200,0,200,.2,0,0])


def test_deadline_expiry_during_ik_sends_nothing():
    arm = MockArm().connect()
    original = arm.solve_ik
    def slow(action, duration_ms):
        time.sleep(.005)
        return original(action, duration_ms)
    arm.solve_ik = slow
    executor = SafeExecutor(arm, limits(), enable_motion=True)
    with pytest.raises(SafetyError, match="deadline"):
        executor.execute([201,0,200,0,0,0], deadline_monotonic_s=time.monotonic() + .002)
    assert executor.faulted
    assert not arm.commands


def test_advisory_ownership_released(tmp_path):
    a, b = AdvisoryLock("test", tmp_path), AdvisoryLock("test", tmp_path)
    a.acquire()
    try:
        with pytest.raises(HardwareError):
            b.acquire()
    finally:
        a.release()
    b.acquire()
    b.release()


def test_device_alias_identity(tmp_path):
    device = tmp_path / "port"
    device.touch()
    alias = tmp_path / "alias"
    alias.symlink_to(device)
    assert device_identity({"backend":"serial","port":str(device)}) == device_identity({"backend":"serial","port":str(alias)})


class FakeClient:
    def __init__(self):
        self.calls = []
    def connect(self):
        self.calls.append("connect")
    def close(self):
        self.calls.append("close")
    def get_feedback(self):
        self.calls.append("get_feedback")
        return SimpleNamespace(pose=SimpleNamespace(x=200,y=0,z=200,pitch=1.2,roll=3,claw=4), servo_positions=(2048,2000,1000,2100,2050,2833))
    def solve_ik(self, *args, **kwargs):
        self.calls.append(("ik",args,kwargs))
        return SimpleNamespace()
    def move_pose(self,*args,**kwargs):
        self.calls.append(("move",args,kwargs))


def test_sdk_adapter_is_lazy_and_never_relabels_counts(tmp_path):
    client = FakeClient()
    arm = NexArmAdapter({"backend":"serial","port":"/dev/nonexistent-test-device","lock_directory":str(tmp_path)}, client=client)
    assert client.calls == []
    arm.connect()
    state, counts = arm.read_feedback()
    np.testing.assert_allclose(state, [200,0,200,1.2,3,4])
    assert counts == (2048,2000,1000,2100,2050,2833)
    arm.move([201,0,200,0,0,0],200)
    assert client.calls[-1][0] == "move"
    assert client.calls[-1][2]["wait"] is False
    arm.close()
    assert client.calls[-1] == "close"


def test_leader_maps_only_own_feedback_and_requires_explicit_map():
    master = MockArm([210,5,220,1,2,3]).connect()
    source = LeaderPoseSource(master, [1,1,1,-1,1,1], [-10,0,0,0,0,0])
    command = source.read()
    assert isinstance(command, Command)
    np.testing.assert_allclose(command.action, [200,5,220,-1,2,3])
    assert command.request_monotonic_s <= command.source_monotonic_s
    with pytest.raises(ValueError):
        LeaderPoseSource(master,None,None)
    master.is_mock = False
    with pytest.raises(SafetyError,match="mapping"):
        LeaderPoseSource(master,[1]*6,[0]*6)


def test_keyboard_event_path_and_reclutch():
    arm = MockArm().connect()
    camera = MockCamera(width=8,height=8).start()
    observation = ObservationReader(arm,camera).read()
    source = KeyboardCommandSource()
    assert source.read(observation) is None
    source.set_active(True,observation)
    source.feed_key(ord("d"),observation)
    assert source.read(observation).action[0] == 201
    source.set_active(False)
    assert source.read(observation) is None
    source.set_active(True,observation)
    assert source.read(observation).action[0] == 200


def test_jsonl_labels_are_commands_and_fail_closed(tmp_path):
    path = tmp_path / "commands.jsonl"
    path.write_text(json.dumps({"action":[201,0,200,0,0,0],"source":"expert"}) + chr(10))
    source = JsonlCommandSource(path)
    np.testing.assert_array_equal(source.read().action,[201,0,200,0,0,0])
    with pytest.raises(EOFError):
        source.read()
    source.close()
    path.write_text('{"action":[200,0,200,NaN,0,0]}' + chr(10))
    with pytest.raises(HardwareError):
        JsonlCommandSource(path).read()


def test_make_factories_support_top_level_and_subdict():
    assert make_arm({"robot":{"backend":"mock"}}).is_mock
    assert make_arm({"backend":"mock"}).is_mock
    assert make_camera({"camera":{"backend":"mock","width":16,"height":8}}).width == 16
    assert make_camera({"backend":"mock","width":16,"height":8}).height == 8


def test_realsense_constructor_has_no_io_and_requires_serial():
    with pytest.raises(ValueError,match="serial"):
        RealSenseCamera({"backend":"realsense"})
    camera = RealSenseCamera({"serial":"test","width":32,"height":24})
    with pytest.raises(HardwareError,match="not started"):
        camera.read()


def test_realsense_continuous_consumer_keeps_every_new_frame():
    class Frame:
        def __init__(self, number): self.number = number
        def get_color_frame(self): return self
        def get_frame_number(self): return self.number
        def get_timestamp(self): return self.number * 1000 / 30
        def get_frame_timestamp_domain(self): return "simulation_only"
        def get_data(self): return np.full((24, 32, 3), self.number, dtype=np.uint8)
    frames = iter(Frame(i) for i in range(1, 7))
    camera = RealSenseCamera({"serial": "continuous-test", "height": 24, "width": 32, "fps": 30})
    camera._pipeline = SimpleNamespace(wait_for_frames=lambda _: next(frames))
    assert camera.read().frame_number == 2  # Initial idle baseline discarded.
    assert camera.read_next().frame_number == 3
    assert camera.read_next().frame_number == 4
    assert camera.read().frame_number == 6  # Idle reads preserve old freshness rule.
