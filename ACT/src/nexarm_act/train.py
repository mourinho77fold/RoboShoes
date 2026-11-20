"""Episode-held-out training of the pinned, official LeRobot ACT policy."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import time
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

from .policy import (IMAGE_KEY, WRIST_IMAGE_KEY, LEROBOT_VERSION, STATE_KEY,
                     build_policy, require_training_dependencies, validate_metadata)


@dataclass
class TrainConfig:
    dataset_root: str
    repo_id: str
    output_dir: str
    device: str = "cpu"
    steps: int = 20_000
    batch_size: int = 8
    learning_rate: float = 1e-5
    backbone_learning_rate: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip_norm: float = 10.0
    chunk_size: int = 20
    n_action_steps: int = 1
    image_size: tuple[int, int] = (224, 224)
    pretrained_backbone_weights: str | None = None
    freeze_backbone: bool = False
    overfit: bool = False
    cache_frames: bool = False
    mixed_precision: str = "no"
    validation_fraction: float = 0.1
    test_fraction: float = 0.1
    success_only: bool = True
    seed: int = 42
    num_workers: int = 0
    cpu_threads: int = 4
    eval_every: int = 500
    save_every: int = 1000
    log_every: int = 10
    video_backend: str = "pyav"
    resume: str | None = None
    init_from: str | None = None
    # Only architecture controls are accepted; loss/normalization/features remain
    # official and fixed. Small values enable a real CPU smoke test.
    architecture: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json(cls, path: str | Path) -> "TrainConfig":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def validate(self) -> None:
        if not isinstance(self.overfit, bool) or not isinstance(self.cache_frames, bool):
            raise ValueError("overfit and cache_frames must be booleans")
        if self.mixed_precision not in ("no", "bf16"):
            raise ValueError("mixed_precision must be no or bf16")
        for name in ("steps", "batch_size", "chunk_size", "n_action_steps", "cpu_threads",
                     "eval_every", "save_every", "log_every"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.num_workers < 0 or self.n_action_steps > self.chunk_size:
            raise ValueError("num_workers must be non-negative and n_action_steps <= chunk_size")
        if len(self.image_size) != 2 or any(not isinstance(x, int) or x < 32 for x in self.image_size):
            raise ValueError("image_size must be [height,width], each at least 32")
        if (not 0 < self.validation_fraction < 1 or not 0 < self.test_fraction < 1
                or self.validation_fraction + self.test_fraction >= 1):
            raise ValueError("validation/test fractions must be positive and sum to less than one")
        for name in ("learning_rate", "backbone_learning_rate", "grad_clip_norm"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative")
        allowed = {"vision_backbone", "dim_model", "n_heads", "dim_feedforward",
                   "n_encoder_layers", "n_decoder_layers", "latent_dim",
                   "n_vae_encoder_layers", "dropout", "kl_weight", "pre_norm"}
        unknown = set(self.architecture) - allowed
        if unknown:
            raise ValueError(f"Unsupported architecture options: {sorted(unknown)}")
        positive_ints = {"dim_model", "n_heads", "dim_feedforward", "n_encoder_layers",
                         "n_decoder_layers", "latent_dim", "n_vae_encoder_layers"}
        for name in positive_ints & self.architecture.keys():
            value = self.architecture[name]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"architecture.{name} must be a positive integer")
        dimension = self.architecture.get("dim_model", 512)
        heads = self.architecture.get("n_heads", 8)
        if dimension % heads or dimension % 4:
            raise ValueError("dim_model must be divisible by n_heads and 4 for ACT positional embeddings")
        dropout = self.architecture.get("dropout", .1)
        kl_weight = self.architecture.get("kl_weight", 10.)
        if not isinstance(dropout, (int, float)) or not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("architecture.dropout must be in [0,1)")
        if not isinstance(kl_weight, (int, float)) or not math.isfinite(kl_weight) or kl_weight <= 0:
            raise ValueError("architecture.kl_weight must be finite and positive")


def episode_split(episode_ids: list[int], validation_fraction: float = 0.1,
                  test_fraction: float = 0.1, seed: int = 42, *,
                  overfit: bool = False) -> dict[str, list[int]]:
    """Deterministic disjoint split; adjacent video frames never leak across it."""
    if overfit:
        if not episode_ids or len(set(episode_ids)) != len(episode_ids):
            raise ValueError("Overfit mode requires distinct eligible episodes")
        return {"train": sorted(episode_ids), "validation": [], "test": []}
    if len(set(episode_ids)) != len(episode_ids) or len(episode_ids) < 3:
        raise ValueError("At least three distinct eligible episodes are needed for train/validation/test")
    if not 0 < validation_fraction < 1 or not 0 < test_fraction < 1 or validation_fraction + test_fraction >= 1:
        raise ValueError("Invalid held-out split fractions")
    ids = sorted(episode_ids)
    random.Random(seed).shuffle(ids)
    nv = max(1, int(len(ids) * validation_fraction))
    nt = max(1, int(len(ids) * test_fraction))
    if nv + nt >= len(ids):
        raise ValueError("Split leaves no training episode")
    return {"train": sorted(ids[nv + nt:]), "validation": sorted(ids[:nv]), "test": sorted(ids[nv:nv + nt])}


def chunk_indices(index: int, episode_end: int, chunk_size: int) -> tuple[list[int], list[bool]]:
    """Right-pad with the episode's final action, marking every padded target."""
    if not 0 <= index < episode_end or chunk_size < 1:
        raise ValueError("Invalid action chunk bounds")
    return ([min(index + k, episode_end - 1) for k in range(chunk_size)],
            [index + k >= episode_end for k in range(chunk_size)])


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _eligible_episodes(root: Path, success_only: bool) -> list[int]:
    records = [json.loads(line) for line in (root / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]
    ids = []
    for record in records:
        idx = int(record["episode_index"])
        if success_only:
            audit_path = root / f"meta/nexarm/episode_{idx:06d}.json"
            if not audit_path.is_file():
                raise ValueError(f"Missing success audit {audit_path}; review the episode before training")
            if json.loads(audit_path.read_text()).get("success") is not True:
                continue
        ids.append(idx)
    return ids


def _dataset_fingerprint(root: Path, episode_ids: list[int]) -> str:
    """Hash source tables/videos as well as metadata to prevent stale resumes."""
    info = json.loads((root / "meta/info.json").read_text())
    chunk_size = int(info.get("chunks_size", 1000))
    paths = [root / "meta/info.json", root / "meta/tasks.jsonl", root / "meta/episodes.jsonl", root / "meta/episodes_stats.jsonl",
             root / "meta/nexarm/session.json"]
    for idx in sorted(episode_ids):
        options = {"episode_chunk": idx // chunk_size, "episode_index": idx}
        paths.append(root / info["data_path"].format(**options))
        for key,feature in info["features"].items():
            if key.startswith("observation.images.") and feature["dtype"]=="video":
                paths.append(root / info["video_path"].format(**options,video_key=key))
        audit = root / f"meta/nexarm/episode_{idx:06d}.json"
        if audit.is_file():
            paths.append(audit)
    digest = hashlib.sha256()
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Local dataset file missing (will not download): {path}")
        digest.update(str(path.relative_to(root)).encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


class ActionChunkDataset:
    """Use official v2.1 observations, own boundary-safe action slicing.

    The v0.3.3 delta-index implementation indexes selected episode bounds by the
    original id, which is unsafe for non-contiguous held-out episode subsets.
    We therefore leave delta_timestamps unset and slice only lightweight action
    columns ourselves, using observed episode boundaries in the selected table.
    """
    def __init__(self, base, chunk_size: int, image_size: tuple[int, int], *,
                 camera_keys=(IMAGE_KEY,),cache_frames: bool = False):
        import torch
        self.base = base
        self.chunk_size = chunk_size
        self.image_size = tuple(image_size)
        self.camera_keys=tuple(camera_keys)
        self.actions = torch.stack(list(base.hf_dataset["action"])).float()
        self.episode_ids = [int(x) for x in base.hf_dataset["episode_index"]]
        if self.actions.ndim != 2 or self.actions.shape[1] != 6 or not torch.isfinite(self.actions).all():
            raise ValueError("Dataset action must be finite [frames,6] commands")
        self.ends = [0] * len(self.episode_ids)
        start = 0
        seen = set()
        while start < len(self.ends):
            episode_id = self.episode_ids[start]
            if episode_id in seen:
                raise ValueError("Episode rows must be contiguous")
            seen.add(episode_id)
            end = start + 1
            while end < len(self.ends) and self.episode_ids[end] == episode_id:
                end += 1
            self.ends[start:end] = [end] * (end - start)
            start = end
        self.cached_images = None
        self.cached_states = None
        if cache_frames:
            self._cache_frames()

    def _cache_frames(self):
        """Decode each local video once, retaining the normal float resize path."""
        import av
        import torch
        import torch.nn.functional as F
        self.cached_images = {key:torch.empty((len(self),3,*self.image_size),dtype=torch.float32)
                              for key in self.camera_keys}
        self.cached_states = torch.stack(list(self.base.hf_dataset[STATE_KEY])).float()
        if self.cached_states.shape != (len(self), 6) or not torch.isfinite(self.cached_states).all():
            raise ValueError("Cached state must contain six finite measured values")
        timestamps = [float(x) for x in self.base.hf_dataset["timestamp"]]
        start = 0
        while start < len(self):
            end = self.ends[start]
            episode = self.episode_ids[start]
            for key in self.camera_keys:
                path=self.base.root/self.base.meta.get_video_file_path(episode,key)
                count=0
                with av.open(str(path)) as container:
                    for frame in container.decode(video=0):
                        if start+count>=end or frame.time is None or abs(frame.time-timestamps[start+count])>=self.base.tolerance_s:
                            raise ValueError(f"{key} video/cache timestamp mismatch in episode {episode}")
                        image=torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2,0,1).float().div_(255)
                        if tuple(image.shape[-2:])!=self.image_size:
                            image=F.interpolate(image.unsqueeze(0),size=self.image_size,mode="bilinear",
                                                align_corners=False,antialias=True).squeeze(0)
                        self.cached_images[key][start+count].copy_(image);count+=1
                if count!=end-start:raise ValueError(f"{key} video/cache frame count mismatch in episode {episode}")
            print(json.dumps({"cached_episode": episode, "frames": count}), flush=True)
            start = end

    def __len__(self):
        return len(self.actions)

    def get_batch(self,indices):
        """Gather already decoded immutable cache in one vectorized operation."""
        import torch
        if self.cached_images is None:
            return torch.utils.data.default_collate([self[i] for i in indices])
        index=torch.as_tensor(indices,dtype=torch.long)
        if index.ndim!=1 or index.numel()==0 or torch.any(index<0) or torch.any(index>=len(self)):
            raise ValueError('invalid cached batch indices')
        ends=torch.as_tensor(self.ends,dtype=torch.long)[index]
        targets=index[:,None]+torch.arange(self.chunk_size)[None,:]
        padding=targets>=ends[:,None]
        targets=torch.minimum(targets,ends[:,None]-1)
        return {**{key:torch.index_select(self.cached_images[key],0,index) for key in self.camera_keys},
                STATE_KEY:torch.index_select(self.cached_states,0,index),
                'action':self.actions[targets],'action_is_pad':padding}

    def __getitem__(self, index: int):
        import torch
        import torch.nn.functional as F
        item=(self.base[index] if self.cached_images is None else
              {**{key:self.cached_images[key][index] for key in self.camera_keys},STATE_KEY:self.cached_states[index]})
        images={}
        for key in self.camera_keys:
            image=item[key].float()
            if image.ndim!=3 or image.shape[0]!=3 or not torch.isfinite(image).all():
                raise ValueError(f"{key} must be finite CHW RGB")
            tolerance=1e-6 if self.cached_images is not None else 0.0
            if image.min() < -tolerance or image.max()>1+tolerance:raise ValueError(f"{key} must already be in [0,1]")
            if tuple(image.shape[-2:])!=self.image_size:
                image=F.interpolate(image.unsqueeze(0),size=self.image_size,mode="bilinear",
                                    align_corners=False,antialias=True).squeeze(0)
            images[key]=image
        indices, padding = chunk_indices(index, self.ends[index], self.chunk_size)
        state = item[STATE_KEY].float()
        if state.shape != (6,) or not torch.isfinite(state).all():
            raise ValueError("Dataset state must contain six finite measured values")
        return {**images,STATE_KEY: state, "action": self.actions[indices],
                "action_is_pad": torch.tensor(padding, dtype=torch.bool)}


def _train_only_stats(meta, training_ids: list[int],camera_keys=(IMAGE_KEY,)) -> dict[str, Any]:
    import numpy as np
    from lerobot.datasets.compute_stats import aggregate_stats
    selected = aggregate_stats([meta.episodes_stats[episode] for episode in training_ids])
    stats = {}
    for key in (STATE_KEY, *camera_keys, "action"):
        if key not in selected:
            raise ValueError(f"Missing training episode statistics for {key}")
        stats[key] = {name: np.asarray(value, dtype=np.float32).copy() for name, value in selected[key].items()}
        # Avoid extreme gains from constant channels/pose components in small pilots.
        stats[key]["std"] = np.maximum(stats[key]["std"], np.float32(1e-3))
        if not all(np.isfinite(v).all() for v in stats[key].values()):
            raise ValueError(f"Non-finite training statistics for {key}")
    return stats


def _to_json_stats(stats) -> dict:
    return {key: {name: value.tolist() for name, value in values.items()} for key, values in stats.items()}


def _validation(policy, loader, device, seed: int, mixed_precision="no") -> dict[str, float]:
    """Held-out official posterior CVAE objective and deterministic prior L1.

    Upstream ACTPolicy.forward uses a VAE posterior only when model.training is
    true; eval()+forward would produce None posterior parameters and fail. We
    enable only the ACT object's flag, with its dropout children left in eval.
    """
    import torch
    was_training = policy.training
    totals = {"loss": 0.0, "l1_loss": 0.0, "kld_loss": 0.0, "prior_l1": 0.0}
    count = 0
    cuda_devices = [device.index or 0] if device.type == "cuda" else []
    autocast=(torch.autocast(device_type="cuda",dtype=torch.bfloat16)
              if mixed_precision=="bf16" else nullcontext())
    with torch.random.fork_rng(devices=cuda_devices), torch.no_grad(), autocast:
        torch.manual_seed(seed)
        if cuda_devices:
            torch.cuda.manual_seed_all(seed)
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            policy.eval()
            policy.model.training = True
            loss, metrics = policy(batch)
            actions = policy.predict_action_chunk(batch)
            target = policy.normalize_targets({"action": batch["action"]})["action"]
            prediction = policy.normalize_targets({"action": actions})["action"]
            # Same masked mean denominator as upstream reconstruction objective.
            prior_l1 = ((target - prediction).abs() * ~batch["action_is_pad"].unsqueeze(-1)).mean()
            n = len(batch[STATE_KEY])
            totals["loss"] += float(loss) * n
            totals["prior_l1"] += float(prior_l1) * n
            for key in ("l1_loss", "kld_loss"):
                totals[key] += float(metrics.get(key, 0.0)) * n
            count += n
    policy.train(was_training)
    if not count or not all(math.isfinite(v) for v in totals.values()):
        raise RuntimeError("Validation produced no finite metrics")
    return {key: value / count for key, value in totals.items()}


def train(config: TrainConfig) -> dict[str, Any]:
    """Train locally without hardware or Hub writes; return reviewable artifacts."""
    config.validate()
    require_training_dependencies()
    import numpy as np
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    torch.set_num_threads(config.cpu_threads)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    root = Path(config.dataset_root).expanduser().resolve()
    output = Path(config.output_dir).expanduser().resolve()
    info = json.loads((root / "meta/info.json").read_text())
    if info.get("codebase_version") != "v2.1":
        raise ValueError("Only LeRobot dataset v2.1 is accepted")
    metadata = validate_metadata(json.loads((root / "meta/nexarm/session.json").read_text()))
    if metadata.get("repo_id") != config.repo_id:
        raise ValueError("repo_id must match the recorded local NexArm session")
    from .dataset import validate_dataset
    report = validate_dataset(root, deep=False)
    if not report["valid"]:
        raise ValueError("Local dataset validation failed: " + "; ".join(report["errors"]))
    if not math.isclose(float(info["fps"]), float(metadata["fps"]), abs_tol=1e-9):
        raise ValueError("LeRobot fps and NexArm session fps disagree")
    for key in (STATE_KEY, "action"):
        feature = info["features"].get(key, {})
        expected_names = (metadata.get("action_names", metadata["state_action_names"])
                          if key == "action" else metadata.get("state_names", metadata["state_action_names"]))
        if feature.get("shape") != [6] or feature.get("names") != expected_names:
            raise ValueError(f"{key} must have six fields matching the recorded control mode")
    camera_keys=metadata["camera_keys"]
    dataset_camera_keys=sorted(key for key,feature in info["features"].items()
                                if key.startswith("observation.images.") and feature.get("dtype") in ("video","image"))
    if sorted(camera_keys)!=dataset_camera_keys:
        raise ValueError(f"Dataset camera views {dataset_camera_keys} differ from recorded contract {camera_keys}")
    for key in camera_keys:
        camera=info["features"].get(key,{})
        if camera.get("dtype") not in ("video","image") or camera.get("shape")!=metadata["image_shape"]:
            raise ValueError(f"Dataset camera feature {key} differs from NexArm recording metadata")
    eligible = _eligible_episodes(root, config.success_only)
    split = episode_split(eligible, config.validation_fraction, config.test_fraction, config.seed, overfit=config.overfit)
    fingerprint = _dataset_fingerprint(root, eligible)
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if config.mixed_precision=="bf16" and (device.type!="cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("bf16 training requires a CUDA device supporting BF16")
    if device.type=="cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark=True
    policy_options = {"image_shape": [3, *config.image_size],
                      "chunk_size": config.chunk_size, "n_action_steps": config.n_action_steps,
                      "pretrained_backbone_weights": config.pretrained_backbone_weights,
                      "use_vae": True, "optimizer_lr": config.learning_rate,
                      "optimizer_lr_backbone": config.backbone_learning_rate,
                      "optimizer_weight_decay": config.weight_decay, **config.architecture}
    if len(camera_keys)>1:
        policy_options["camera_keys"]=camera_keys
    # Metadata constructor consumes only local files once mandatory files exist.
    meta = LeRobotDatasetMetadata(config.repo_id, root=root, revision="v2.1")
    stats = _train_only_stats(meta, split["train"],camera_keys)
    json_stats = _to_json_stats(stats)
    initialization = None
    normalization_source = "train_episode_statistics_only"
    initial_policy = None
    if config.init_from:
        # New demonstrations require a new run, not a resume with a weakened
        # dataset fingerprint check. Keep the old, training-only normalizers so
        # the transferred policy initially has exactly the same physical outputs.
        from .policy import ACTInference
        source = Path(config.init_from).expanduser().resolve()
        old_split = json.loads((source / "split.json").read_text())
        if not set(old_split["train"]).issubset(split["train"]):
            raise ValueError("Initialization training episodes must remain in the new training split; held-out leakage is forbidden")
        old_policy = json.loads((source / "policy_config.json").read_text())
        optimizer_keys = {"optimizer_lr", "optimizer_lr_backbone", "optimizer_weight_decay"}
        if ({k: v for k, v in old_policy.items() if k not in optimizer_keys}
                != {k: v for k, v in policy_options.items() if k not in optimizer_keys}):
            raise ValueError("Initialization must preserve the ACT architecture")
        old = ACTInference(source, device="cpu", expected_fps=metadata["fps"],
                           expected_image_shape=tuple(metadata["image_shape"]),
                           expected_control_mode=metadata["control_mode"])
        if old.metadata.get("provenance", {}).get("action_label") != metadata.get("provenance", {}).get("action_label"):
            raise ValueError("Initialization action-label semantics must match")
        json_stats = json.loads((source / "normalization.json").read_text())
        stats = {key: {name: np.asarray(value, dtype=np.float32) for name, value in values.items()}
                 for key, values in json_stats.items()}
        initial_policy = old.policy.state_dict()
        normalization_source = "initial_checkpoint_training_episode_statistics_only"
        initialization = {"checkpoint": str(source),
                          "checkpoint_sha256": hashlib.sha256((source / "policy.pt").read_bytes()).hexdigest(),
                          "source_training_episodes": old_split["train"],
                          "normalization_preserved": True, "optimizer_restored": False}
        del old
    saved = None
    if config.resume:
        resume = Path(config.resume).expanduser().resolve()
        if output != resume and output.exists() and any(output.iterdir()):
            raise FileExistsError("Resume output_dir must be its checkpoint directory or a new empty directory")
        previous_config = json.loads((resume / "train_config.json").read_text())
        previous_policy = json.loads((resume / "policy_config.json").read_text())
        previous_split = json.loads((resume / "split.json").read_text())
        previous_metadata = json.loads((resume / "metadata.json").read_text())
        if previous_policy != policy_options or previous_split != split:
            raise ValueError("Resume must use identical architecture and episode split")
        if previous_metadata.get("dataset_sha256") != fingerprint:
            raise ValueError("Dataset changed since checkpoint; create a new training run")
        if previous_config.get("batch_size") != config.batch_size or previous_config.get("freeze_backbone") != config.freeze_backbone:
            raise ValueError("Resume must preserve batch size and backbone freezing")
        if json.loads((resume / "normalization.json").read_text()) != json_stats:
            raise ValueError("Resume normalization differs from training-only statistics")
        saved = torch.load(resume / "policy.pt", map_location="cpu", weights_only=True)
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError("output_dir is not empty; choose a new run directory or use resume")
    policy = build_policy(policy_options, stats, initializing=saved is None).to(device)
    if initial_policy is not None and saved is None:
        policy.load_state_dict(initial_policy, strict=True)
    del initial_policy
    if config.freeze_backbone:
        for name, parameter in policy.named_parameters():
            if name.startswith("model.backbone"):
                parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=config.learning_rate, weight_decay=config.weight_decay,
                                  **({"fused":True} if device.type=="cuda" else {}))
    datasets = {}
    for name in (("train",) if config.overfit else ("train", "validation")):
        base = LeRobotDataset(config.repo_id, root=root, episodes=split[name], revision="v2.1",
                             video_backend=config.video_backend)
        datasets[name] = ActionChunkDataset(base, config.chunk_size, tuple(config.image_size),
                                            camera_keys=camera_keys,cache_frames=config.cache_frames)
    validation_loader = torch.utils.data.DataLoader(datasets["train" if config.overfit else "validation"], batch_size=config.batch_size,
                                                    shuffle=False, num_workers=config.num_workers)
    start_step = 0
    if saved is not None:
        if saved.get("checkpoint_schema") != 1:
            raise ValueError("Unsupported checkpoint schema")
        policy.load_state_dict(saved["policy"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        # Optimizer tensors loaded on CPU must follow model parameters.
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)
        start_step = int(saved["step"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda" and saved.get("cuda_rng"):
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        if start_step >= config.steps:
            raise ValueError("Resume steps must exceed the saved optimizer step")
    output.mkdir(parents=True, exist_ok=True)
    metadata = {**metadata, "dataset_sha256": fingerprint,
                "policy_image_shape": [3, *config.image_size],
                "normalization_source": normalization_source,
                "initialization": initialization,
                "training_mode": "overfit_all_eligible_episodes" if config.overfit else "episode_held_out",
                "model_selection": "training_prior_l1_no_held_out_set" if config.overfit else "validation_prior_l1",
                "normalization_std_floor": 0.001, "no_language_conditioning": True}
    _write_json(output / "metadata.json", metadata)
    _write_json(output / "policy_config.json", policy_options)
    _write_json(output / "train_config.json", asdict(config))
    _write_json(output / "split.json", split)
    _write_json(output / "normalization.json", json_stats)
    # Replacement sampling is stateless w.r.t. loader iterator and can resume
    # exactly from the saved generator + torch RNG with num_workers=0.
    generator = torch.Generator().manual_seed(config.seed + 1)
    if saved is not None:
        generator.set_state(saved["sampler_rng"])
    best_validation = float(saved["best_validation"]) if saved is not None else float("inf")
    metrics_path = output / "metrics.jsonl"
    last_validation = None
    if (config.overfit or config.init_from) and saved is None:
        initial = _validation(policy, validation_loader, device, config.seed + 2, config.mixed_precision)
        evaluation_split = "train" if config.overfit else "validation"
        _write_json(output / "initial_evaluation.json", {"step": 0, "evaluation_split": evaluation_split, **initial})
        print(json.dumps({"step": 0, "evaluation_split": evaluation_split, "initial_evaluation": initial}), flush=True)

    def checkpoint(step, validation, folder):
        folder.mkdir(parents=True, exist_ok=True)
        for filename in ("metadata.json", "policy_config.json", "train_config.json", "split.json", "normalization.json"):
            if folder != output:
                (folder / filename).write_bytes((output / filename).read_bytes())
        payload = {"checkpoint_schema": 1, "policy": policy.state_dict(),
                   "optimizer": optimizer.state_dict(), "step": step,
                   "best_validation": best_validation, "validation": validation,
                   "torch_rng": torch.get_rng_state(), "sampler_rng": generator.get_state(),
                   "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}
        temporary = folder / "policy.pt.tmp"
        torch.save(payload, temporary)
        temporary.replace(folder / "policy.pt")

    training_started=time.monotonic()
    for step in range(start_step + 1, config.steps + 1):
        indices = torch.randint(len(datasets["train"]), (config.batch_size,), generator=generator).tolist()
        batch = datasets["train"].get_batch(indices)
        batch = {key: value.to(device) for key, value in batch.items()}
        policy.train()
        optimizer.zero_grad(set_to_none=True)
        with (torch.autocast(device_type="cuda",dtype=torch.bfloat16)
              if config.mixed_precision=="bf16" else nullcontext()):
            loss, loss_metrics = policy(batch)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at optimizer step {step}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), config.grad_clip_norm, error_if_nonfinite=True)
        optimizer.step()
        record = {"step": step, "train_loss": float(loss.detach()),
                  "grad_norm": float(norm), "elapsed_s":time.monotonic()-training_started, **loss_metrics}
        if config.overfit:
            record["evaluation_split"] = "train"
        if step % config.eval_every == 0 or step == config.steps:
            last_validation = _validation(policy, validation_loader, device, config.seed + 2, config.mixed_precision)
            record["validation"] = last_validation
            if last_validation["prior_l1"] < best_validation:
                best_validation = last_validation["prior_l1"]
                checkpoint(step, last_validation, output / "best")
        if step % config.log_every == 0 or step == start_step + 1 or step == config.steps or "validation" in record:
            with metrics_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            print(json.dumps(record, allow_nan=False), flush=True)
        if step % config.save_every == 0 or step == config.steps:
            checkpoint(step, last_validation, output)
    result = {"output_dir": str(output), "checkpoint": str(output / "policy.pt"),
              "steps": config.steps, "split": split, "validation": last_validation,
              "evaluation_split": "train" if config.overfit else "validation",
              "test": ("No held-out set: all eligible episodes used for deliberate overfitting" if config.overfit else
                       "Held out; not used for training, normalization, or model selection"),
              "lerobot_version": LEROBOT_VERSION}
    _write_json(output / "result.json", result)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="TrainConfig JSON")
    args = parser.parse_args(argv)
    print(json.dumps(train(TrainConfig.from_json(args.config)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
