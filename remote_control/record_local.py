"""Record teleoperated shoe placement on the Ubuntu computer connected to the arm."""
from contextlib import ExitStack, contextmanager
import getpass
import os
from pathlib import Path
import secrets
import sys
from threading import Thread
from urllib.parse import urlsplit


@contextmanager
def serving(server):
    """The socket is already bound, so the recorder can connect immediately."""
    with server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield
        finally:
            server.shutdown()
            thread.join()


@contextmanager
def local_devices(config):
    from nexarm_bridge import ArmService, make_server as arm_server
    from nexarm_act.aurora_camera import AuroraCamera
    from nexarm_act.hardware import RealSenseCamera
    from nexarm_act.remote_capture import AuroraDualCamera, CaptureSource, make_server
    from nexarm_act.remote_wire import token_file

    front = config["cameras"]["front"]
    wrist = config["cameras"]["wrist"]
    cameras = AuroraDualCamera({
        "front": RealSenseCamera({**front, "fps": front["native_fps"]}),
        "wrist": AuroraCamera({**wrist, "fps": wrist["native_fps"]}),
    }, max_skew_s=config["max_pair_skew_s"])
    endpoint = urlsplit(config["robot"]["base_url"])
    camera_token = token_file(config["robot"]["token_file"])
    arm_token = secrets.token_urlsafe(32)
    with ExitStack() as stack:
        arm = ArmService(port=os.environ.get("ARM_SERIAL_PORT"))
        stack.callback(arm.close)
        bridge = arm_server("127.0.0.1", 0, arm_token, arm)
        stack.enter_context(serving(bridge))
        arm_url = f"http://127.0.0.1:{bridge.server_port}"
        source = CaptureSource(cameras, arm_url, arm_token)
        stack.callback(source.close)
        server = make_server(source, camera_token, endpoint.hostname, endpoint.port)
        stack.enter_context(serving(server))
        print("本机双相机采集：前视 D455、腕部 Aurora930，数据保存在本机。", flush=True)
        yield


if __name__ == "__main__":
    if sys.platform != "linux":
        sys.exit("请在连接机械臂和相机的 Linux 主机运行；Windows 可通过 ssh -t 登录该主机。")
    component = Path(__file__).resolve().parent
    local_control = component.parent / "local_control"
    sys.path[:0] = list(map(str, (component / "src", local_control / "src", local_control / "sdk")))
    # Match record_shoes.sh: dataset, config and token paths are relative to remote_control.
    os.chdir(component)
    from nexarm_act.resume_collection import main

    sys.exit(main(["--operator", getpass.getuser(), *sys.argv[1:]], device_session=local_devices))
