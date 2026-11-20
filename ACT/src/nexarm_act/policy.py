"""Official LeRobot ACT construction and hardware-independent chunk inference.

Importing this module does not import torch, torchvision, or LeRobot. No language
feature is configured. Outputs follow a Cartesian or servo-count contract.
"""
from __future__ import annotations

import importlib.metadata
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping

LEROBOT_VERSION = "0.3.3"
LEROBOT_COMMIT = "b883328e6c95681ca90a18b102e4ae5e1f91e2bf"
IMAGE_KEY = "observation.images.front"
WRIST_IMAGE_KEY = "observation.images.wrist"
STATE_KEY = "observation.state"
ACTION_NAMES = ("x_mm", "y_mm", "z_mm", "pitch_deg", "roll_deg", "claw_deg")
ACTION_UNITS = ("mm", "mm", "mm", "deg", "deg", "deg")
COUNT_NAMES = tuple(f"servo_{i}_count" for i in range(1, 7))
CONTROL_CONTRACTS = {
    "cartesian_pose": {
        "action_convention": "absolute_cartesian_pose",
        "state_convention": "measured_cartesian_pose",
        "coordinate_frame": "nexarm_controller_base",
        "state_action_names": list(ACTION_NAMES), "units": list(ACTION_UNITS)},
    "servo_counts": {
        "action_convention": "absolute_servo_counts",
        "state_convention": "measured_servo_counts",
        "coordinate_frame": "nexarm_servo_registers",
        "state_action_names": list(COUNT_NAMES), "units": ["raw_count"] * 6},
    "servo_counts_binary_gripper": {
        "action_convention": "absolute_servo_counts_with_binary_gripper",
        "state_convention": "measured_servo_counts",
        "coordinate_frame": "nexarm_servo_registers",
        "state_action_names": list(COUNT_NAMES), "units": ["raw_count"] * 6,
        "action_names": [*COUNT_NAMES[:5], "gripper_closed"],
        "state_names": list(COUNT_NAMES), "state_units": ["raw_count"] * 6,
        "action_units": ["raw_count"] * 5 + ["binary_open_closed"]},
}


def require_training_dependencies() -> None:
    """Fail clearly rather than silently using the incompatible v3 dataset API."""
    try:
        version = importlib.metadata.version("lerobot")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError("Training requires the isolated ACT environment: pip install -e '.[pipeline]'") from exc
    if version != LEROBOT_VERSION:
        raise RuntimeError(f"Expected lerobot=={LEROBOT_VERSION}, found {version}; dataset must remain v2.1")


def validate_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the recorded NexArm contract before training or inference."""
    result = dict(metadata)
    mode = result.get("control_mode", "cartesian_pose")
    if mode not in CONTROL_CONTRACTS:
        raise ValueError(f"Unsupported NexArm control_mode: {mode!r}")
    result["control_mode"] = mode
    camera_keys=result.get("camera_keys",[IMAGE_KEY])
    if (not isinstance(camera_keys,list) or not camera_keys or len(camera_keys)!=len(set(camera_keys))
            or any(key not in (IMAGE_KEY,WRIST_IMAGE_KEY) for key in camera_keys)):
        raise ValueError("camera_keys must list unique front/wrist observations")
    result["camera_keys"]=camera_keys
    expected = {
        "schema_version": 1,
        "lerobot_commit": LEROBOT_COMMIT,
        "dataset_version": "v2.1",
        "lerobot_version": LEROBOT_VERSION,
        **CONTROL_CONTRACTS[mode],
        "camera_key": IMAGE_KEY,
        "color_space": "RGB",
    }
    for key, value in expected.items():
        if key in ("action_names", "action_units") and mode != "servo_counts_binary_gripper":
            continue
        if result.get(key) != value:
            raise ValueError(f"NexArm metadata {key}: expected {value!r}, got {result.get(key)!r}")
    shape = result.get("image_shape")
    if not isinstance(shape, (list, tuple)) or len(shape) != 3 or shape[2] != 3:
        raise ValueError("image_shape must be [height, width, 3] RGB")
    if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in shape):
        raise ValueError("image_shape dimensions must be positive integers")
    fps = result.get("fps")
    if isinstance(fps, bool) or not isinstance(fps, (float, int)) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("metadata fps must be finite and positive")
    return result


def build_policy(policy_config: Mapping[str, Any], stats: Mapping[str, Any], *, initializing: bool = True):
    """Construct upstream ACTPolicy with official CVAE/L1/KL implementation.

    During reload we disable backbone downloads: checkpoint weights overwrite all
    parameters, and the original initialization choice remains in saved config.
    """
    require_training_dependencies()
    import numpy as np
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    options = dict(policy_config)
    image_shape = tuple(options.pop("image_shape"))
    camera_keys=options.pop("camera_keys",[IMAGE_KEY])
    if len(image_shape) != 3 or image_shape[0] != 3:
        raise ValueError("policy image_shape must be CHW with three channels")
    if not initializing:
        options["pretrained_backbone_weights"] = None
    options["input_features"] = {
        STATE_KEY: PolicyFeature(type=FeatureType.STATE, shape=(6,)),
        **{key:PolicyFeature(type=FeatureType.VISUAL, shape=image_shape) for key in camera_keys},
    }
    options["output_features"] = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))}
    converted = {key: {name: np.asarray(value, dtype=np.float32) for name, value in values.items()}
                 for key, values in stats.items()}
    return ACTPolicy(ACTConfig(**options), dataset_stats=converted)


class ACTInference:
    """Load a checkpoint and propose unnormalized [K, 6] mode-specific commands.

    This class never opens a device or sends motion. The caller must validate
    each proposed command with the local robot executor before using it.
    """

    def __init__(self, checkpoint_dir: str | Path, device: str = "cpu",
                 expected_fps: float | None = None,
                 expected_image_shape: tuple[int, int, int] | None = None,
                 cpu_threads: int = 4, expected_control_mode: str | None = None,
                 progress: Callable[[str], None] | None = None):
        report = progress or (lambda _: None)
        report('导入 PyTorch')
        require_training_dependencies()
        import torch
        self.checkpoint_dir = Path(checkpoint_dir).expanduser().resolve()
        self.metadata = validate_metadata(json.loads((self.checkpoint_dir / "metadata.json").read_text()))
        if expected_control_mode is not None and self.metadata["control_mode"] != expected_control_mode:
            raise ValueError("Runtime control mode differs from checkpoint control_mode")
        self.policy_config = json.loads((self.checkpoint_dir / "policy_config.json").read_text())
        stats = json.loads((self.checkpoint_dir / "normalization.json").read_text())
        if expected_fps is not None and not math.isclose(expected_fps, self.metadata["fps"], abs_tol=1e-9):
            raise ValueError(f"Runtime fps {expected_fps} differs from training fps {self.metadata['fps']}")
        if expected_image_shape is not None and tuple(expected_image_shape) != tuple(self.metadata["image_shape"]):
            raise ValueError("Runtime RGB image shape differs from checkpoint camera shape")
        self.device = torch.device(device)
        if isinstance(cpu_threads, bool) or not isinstance(cpu_threads, int) or cpu_threads < 1:
            raise ValueError("cpu_threads must be a positive integer")
        if self.device.type == "cpu":
            torch.set_num_threads(cpu_threads)
        report('构建 ACT 网络与视觉编码器')
        self.policy = build_policy({**self.policy_config, 'device': str(self.device)}, stats, initializing=False).to(self.device)
        report('读取 policy.pt 并加载参数')
        saved = torch.load(self.checkpoint_dir / "policy.pt", map_location=self.device, weights_only=True)
        if saved.get("checkpoint_schema") != 1:
            raise ValueError("Unsupported NexArm ACT checkpoint schema")
        self.policy.load_state_dict(saved["policy"], strict=True)
        # State dict contains normalization buffers too. Reject mixed files rather
        # than letting a mismatched state silently override the visible JSON.
        for key in (STATE_KEY, *self.metadata["camera_keys"]):
            buffers = getattr(self.policy.normalize_inputs, "buffer_" + key.replace(".", "_"))
            for name in ("mean", "std"):
                expected = torch.as_tensor(stats[key][name], dtype=torch.float32, device=self.device)
                if not torch.equal(buffers[name].detach(), expected):
                    raise ValueError(f"Checkpoint normalization buffer disagrees with JSON: {key}.{name}")
        for normalizer in (self.policy.normalize_targets, self.policy.unnormalize_outputs):
            buffers = normalizer.buffer_action
            for name in ("mean", "std"):
                expected = torch.as_tensor(stats["action"][name], dtype=torch.float32, device=self.device)
                if not torch.equal(buffers[name].detach(), expected):
                    raise ValueError(f"Checkpoint action normalization disagrees with JSON: {name}")
        report('权重与归一化参数校验完成')
        self.policy.eval()
        self.reset()

    def reset(self) -> None:
        self.policy.reset()

    def propose(self, observation: Mapping[str, Any]):
        """Return absolute commands in metadata units, never normalized values."""
        import numpy as np
        import torch
        import torch.nn.functional as F
        state = np.asarray(observation[STATE_KEY], dtype=np.float32)
        if state.shape != (6,) or not np.isfinite(state).all():
            raise ValueError(f"{STATE_KEY} must contain six finite values in the recorded control mode")
        target_hw = tuple(self.policy_config["image_shape"][1:])
        batch = {STATE_KEY: torch.from_numpy(state.copy()).unsqueeze(0).to(self.device)}
        for key in self.metadata["camera_keys"]:
            image=np.asarray(observation[key])
            if image.dtype != np.uint8 or tuple(image.shape) != tuple(self.metadata["image_shape"]):
                raise ValueError(f"{key} must be RGB uint8 HWC {self.metadata['image_shape']}")
            image_tensor=torch.from_numpy(image.copy()).permute(2,0,1).float().div_(255).unsqueeze(0)
            if tuple(image_tensor.shape[-2:])!=target_hw:
                image_tensor=F.interpolate(image_tensor,size=target_hw,mode="bilinear",align_corners=False,antialias=True)
            batch[key]=image_tensor.to(self.device)
        with torch.inference_mode():
            # Upstream predict_action_chunk applies saved input normalization and
            # output unnormalization; applying either a second time is incorrect.
            actions = self.policy.predict_action_chunk(batch)[0].cpu().numpy()
        if actions.shape != (self.policy_config["chunk_size"], 6) or not np.isfinite(actions).all():
            raise RuntimeError("ACT produced a malformed or non-finite action chunk")
        self.last_raw_action_chunk = actions.copy()
        if self.metadata['control_mode'] == 'servo_counts_binary_gripper':
            # Official ACT still learns an L1 regression score. The public
            # action contract is deterministic 0/1, not a calibrated probability.
            actions = actions.copy()
            actions[:,5] = (actions[:,5] >= .5).astype(np.float32)
        return actions.astype(np.float32, copy=False)
