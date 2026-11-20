from pathlib import Path
import importlib.util
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parent

def _deployment_control_fixture():
    spec=importlib.util.spec_from_file_location('camera_recovery_fixture',ROOT/'test_factory_deploy.py')
    fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
    return fixture.control()

def test_camera_pair_miss_cancels_active_operation_and_recovers_new_frames():
    from nexarm_act.local_deploy import DeploySource
    from nexarm_act.remote_capture import CaptureFailure
    controller,transport,clock=_deployment_control_fixture()
    cancelled=[]
    class Executor:
        operation={'status':'running'}
        def cancel(self,reason):
            cancelled.append(reason);self.operation={'status':'cancelled'}
            controller.reset_active=False
    # Simulate a missed pair during an active motion, then a good idle sample.
    calls=[0];frames={'front':object(),'wrist':object()}
    def read_images():raise CaptureFailure('dual_camera_pair_skew')
    def read_paired(query,**kwargs):
        calls[0]+=1
        assert kwargs.get('first') is True
        result=query();source.stop.set()
        return frames,result
    camera=SimpleNamespace(pairing_clock='laptop_monotonic_receive',read_next=read_images,
        read_with_feedback=read_paired)
    controller.reset_active=True
    source=DeploySource(controller,camera,policy_chunker=Executor())
    source.frame={'old':'must_not_be_reused'}
    controller.snapshots.append(('old',1,1,1,None))
    source._produce()
    assert source.error is None and source.frame is frames
    assert source.camera_pair_misses==1 and cancelled==['camera pairing gap']
    assert controller.reset_required and not controller.snapshots and not transport.writes

def test_active_action_camera_capture_does_not_read_serial():
    from nexarm_act.local_deploy import DeploySource
    controller,transport,clock=_deployment_control_fixture()
    controller.reset_active=True
    controller.read=lambda:(_ for _ in ()).throw(AssertionError('camera queried serial during motion'))
    frames={'front':object(),'wrist':object()}
    def read_images():source.stop.set();return frames
    camera=SimpleNamespace(pairing_clock='laptop_monotonic_receive',read_next=read_images)
    source=DeploySource(controller,camera);source._produce()
    assert source.error is None and source.frame is frames and source.paired_feedback is None
    assert not transport.writes

def test_fatal_camera_error_health_retains_root_cause_without_motion():
    from nexarm_act.local_deploy import DeploySource
    controller,transport,clock=_deployment_control_fixture()
    def fail():raise RuntimeError('USB stream detached')
    source=DeploySource(controller,SimpleNamespace(read_next=fail));source._produce()
    value=source.health()
    assert value['hardware_connected'] is False and value['camera_error']=='RuntimeError'
    assert value['camera_error_detail']['detail']=='USB stream detached'
    assert 'RuntimeError' in value['camera_error_detail']['traceback'] and not transport.writes
