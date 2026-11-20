ROOT=__import__("pathlib").Path(__file__).resolve().parent/"fixtures"
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
import numpy as np
import pytest
from nexarm_act.factory_control import FactoryController, decode_observation
from nexarm_act.hardware import CameraFrame, HardwareError, SafetyError
from nexarm_act.local_deploy import DeploySource
from nexarm_act.factory_reset import InitialPoseReturn, load_initial_pose
from nexarm_act.policy_step import PolicyStepExecutor
from nexarm_act.policy_chunk import PolicyChunkExecutor
from nexarm_act import run_act_chunk as runner
from test_policy_chunk import Transport
def setup():
    config=json.loads((ROOT/'configs/deploy.factory.5hz.local.json').read_text())
    timer=[10.]
    transport=Transport(timer)
    controller=FactoryController(config,transport,allow_motion=True,leader_off=True,
                                 skip_commissioning=True,clock=lambda:timer[0])
    worker=PolicyChunkExecutor(controller,config['pi_control'],enabled=True)
    return config,timer,transport,controller,worker
