"""Official LeRobot Dataset v2.1 recording, with NexArm provenance sidecars.

Core Parquet/video/statistics files are always written by LeRobot itself.
This module never creates a look-alike implementation of the dataset format.
"""
from __future__ import annotations

import importlib
import json
import math
import shutil
import tempfile
from collections import deque
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

LEROBOT_VERSION = "0.3.3"
LEROBOT_COMMIT = "b883328e6c95681ca90a18b102e4ae5e1f91e2bf"
DATASET_VERSION = "v2.1"
CAMERA_KEY = "observation.images.front"
POSE_NAMES = ["x_mm", "y_mm", "z_mm", "pitch_deg", "roll_deg", "claw_deg"]
COUNT_NAMES = [f"servo_{index}_count" for index in range(1, 7)]
CONTROL_MODES = {
    "cartesian_pose": {
        "state_action_names": POSE_NAMES,
        "units": ["mm", "mm", "mm", "deg", "deg", "deg"],
        "action_convention": "absolute_cartesian_pose",
        "state_convention": "measured_cartesian_pose",
        "coordinate_frame": "nexarm_controller_base",
    },
    "servo_counts": {
        "state_action_names": COUNT_NAMES, "units": ["raw_count"] * 6,
        "action_convention": "absolute_servo_counts",
        "state_convention": "measured_servo_counts",
        "coordinate_frame": "nexarm_servo_registers",
    },
    "servo_counts_binary_gripper": {
        "state_action_names": COUNT_NAMES,
        "units": ["raw_count"] * 6,
        "state_names": COUNT_NAMES,
        "action_names": [*COUNT_NAMES[:5], "gripper_closed"],
        "state_units": ["raw_count"] * 6,
        "action_units": ["raw_count"] * 5 + ["binary_open_closed"],
        "action_convention": "absolute_servo_counts_with_binary_gripper",
        "state_convention": "measured_servo_counts",
        "coordinate_frame": "nexarm_servo_registers",
    },
}
SESSION_PATH = Path("meta/nexarm/session.json")


class DatasetError(RuntimeError):
    """A dataset is incompatible, incomplete, or cannot be safely recorded."""


class CheckedImageWriter:
    """LeRobot's image-writer interface with bounded work and raised errors.

    Only temporary PNG IO is parallelized. LeRobot still creates all frame
    tables, metadata, statistics and videos through its unchanged public API.
    """
    def __init__(self, threads):
        self.pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="act-png")
        self.pending = deque()
        self.stopped = False

    def save_image(self, image, fpath):
        while self.pending and self.pending[0].done():
            self.pending.popleft().result()
        if len(self.pending) >= 120:
            self.pending.popleft().result()
        self.pending.append(self.pool.submit(self._write, np.asarray(image).copy(), Path(fpath)))

    @staticmethod
    def _write(image, path):
        Image.fromarray(image).save(path, format="PNG", compress_level=1)

    def wait_until_done(self):
        while self.pending:
            self.pending.popleft().result()

    def stop(self):
        if not self.stopped:
            try:
                self.wait_until_done()
            finally:
                self.pool.shutdown(wait=True)
                self.stopped = True


def _load_lerobot():
    try:
        module = importlib.import_module("lerobot.datasets.lerobot_dataset")
    except (ImportError, OSError, RuntimeError) as exc:
        raise DatasetError(
            "LeRobot v2.1 runtime is unavailable or broken. Activate the ACT virtualenv "
            "and install this project's [pipeline] dependencies (lerobot==0.3.3). "
            f"Original import error: {exc}"
        ) from exc
    actual = getattr(module, "CODEBASE_VERSION", None)
    if actual != DATASET_VERSION:
        raise DatasetError(
            f"Expected official LeRobot CODEBASE_VERSION={DATASET_VERSION!r}; got {actual!r}. "
            "Install lerobot==0.3.3; newer LeRobot releases can write dataset v3."
        )
    return module


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def _json_copy(value: Any) -> Any:
    return json.loads(json.dumps(value, default=_json_value, allow_nan=False))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=_json_value, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DatasetError(f"Cannot read {path}: {exc}") from exc


def _read_jsonl(path: Path) -> list[dict]:
    try:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError) as exc:
        raise DatasetError(f"Cannot read {path}: {exc}") from exc


def _contract(control_mode: str) -> dict:
    if control_mode not in CONTROL_MODES:
        raise DatasetError(f"Unknown control_mode {control_mode!r}; expected one of {sorted(CONTROL_MODES)}")
    return CONTROL_MODES[control_mode]


def _feature_definitions(image_shape: tuple[int, int, int], control_mode: str = "cartesian_pose", camera_keys=None) -> dict:
    contract = _contract(control_mode)
    default_names = contract.get("state_action_names")
    state_names = list(contract.get("state_names", default_names))
    action_names = list(contract.get("action_names", default_names))
    return {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": state_names},
        "action": {"dtype": "float32", "shape": (6,), "names": action_names},
        **{key:{"dtype": "video", "shape": image_shape, "names": ["height", "width", "channels"]}
           for key in (camera_keys or [CAMERA_KEY])},
    }


def _pose(value: np.ndarray, name: str, control_mode: str = "cartesian_pose") -> np.ndarray:
    contract = _contract(control_mode)
    names = (contract.get("action_names") if name == "action" else contract.get("state_names"))
    names = names or contract["state_action_names"]
    if not isinstance(value, np.ndarray) or value.dtype != np.float32 or value.shape != (6,):
        raise ValueError(f"{name} must be a float32 NumPy array of shape (6,), ordered {names}")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite numbers")
    if control_mode in ("servo_counts", "servo_counts_binary_gripper") and name == "state" and (
        np.any(value < 0) or np.any(value > 4096) or np.any(value != np.rint(value))
    ):
        raise ValueError(f"{name} servo_counts must be integer-valued raw counts in [0, 4096]")
    if control_mode == "servo_counts" and name == "action" and (
        np.any(value < 0) or np.any(value > 4096) or np.any(value != np.rint(value))
    ):
        raise ValueError(f"{name} servo_counts must be integer-valued raw counts in [0, 4096]")
    if control_mode == "servo_counts_binary_gripper" and name == "action":
        if (np.any(value[:5] < 0) or np.any(value[:5] > 4096) or np.any(value[:5] != np.rint(value[:5]))
                or value[5] not in (0, 1)):
            raise ValueError("binary-gripper action requires five integer counts and gripper_closed in {0,1}")
    return value.copy()


def _check_resume_provenance(original: Mapping[str, Any], current: Mapping[str, Any],
                             control_mode: str) -> None:
    """Reject known physical-contract changes, preserving optional old metadata.

    Operator, scene, shoe, and session identifiers may vary intentionally.
    Absent legacy provenance cannot prove compatibility, so retain it without
    inventing missing values; new per-episode sidecars keep the current facts.
    """
    if not isinstance(original, Mapping):
        raise DatasetError("Original dataset provenance must be a JSON object")
    # Future feedback is a proxy label, distinct from an observed command.
    if original.get("action_label") != current.get("action_label"):
        raise DatasetError("Resume action_label differs; do not mix future-state and actual-command labels")
    for source in (original, current):
        if "simulation_only" in source and type(source["simulation_only"]) is not bool:
            raise DatasetError("provenance.simulation_only must be a boolean when present")
    if ("simulation_only" in original and "simulation_only" in current
            and original["simulation_only"] != current["simulation_only"]):
        raise DatasetError("Resume cannot mix simulated and real episodes (provenance.simulation_only differs)")
    if control_mode in ("servo_counts", "servo_counts_binary_gripper"):
        old_control, new_control = original.get("control"), current.get("control")
        if old_control is not None and new_control is not None and old_control != new_control:
            raise DatasetError("Resume raw-count control provenance differs; use a new dataset for changed speed/duration semantics")
    for key in ("calibration_id",):
        old, new = original.get(key), current.get(key)
        if old is not None and new is not None and old != new:
            raise DatasetError(f"Resume provenance.{key} differs; use a new dataset")
    old_camera, new_camera = original.get("camera"), current.get("camera")
    if old_camera is not None and not isinstance(old_camera, Mapping):
        raise DatasetError("Original provenance.camera must be a JSON object")
    if new_camera is not None and not isinstance(new_camera, Mapping):
        raise DatasetError("Current provenance.camera must be a JSON object")
    if old_camera is not None and new_camera is not None:
        for key in ("mount", "serial"):
            old, new = old_camera.get(key), new_camera.get(key)
            if old is not None and new is not None and old != new:
                raise DatasetError(f"Resume provenance.camera.{key} differs; use a new dataset")
    if original.get("cameras") != current.get("cameras"):
        raise DatasetError("Resume camera set/serial/mount differs; use a new dataset")


def inspect_dataset(root: str | Path, *, strict: bool = True) -> dict:
    """Read metadata locally without importing torch or downloading anything."""
    root = Path(root).expanduser().resolve()
    info = _read_json(root / "meta/info.json")
    if info.get("codebase_version") != DATASET_VERSION:
        raise DatasetError(f"{root} is not a LeRobot {DATASET_VERSION} dataset")
    total = info.get("total_episodes")
    if not isinstance(total, int) or isinstance(total, bool) or total < 0:
        raise DatasetError("meta/info.json total_episodes must be a nonnegative integer")
    episodes = _read_jsonl(root / "meta/episodes.jsonl") if total else []
    session = _read_json(root / SESSION_PATH) if (root / SESSION_PATH).is_file() else None
    if strict:
        if not isinstance(session, dict) or session.get("dataset_version") != DATASET_VERSION:
            raise DatasetError("Missing or incompatible NexArm session provenance")
        control_mode = session.get("control_mode", "cartesian_pose")
        contract = _contract(control_mode)
        for key, value in contract.items():
            if session.get(key) != value:
                raise DatasetError(f"Dataset {key} does not match {control_mode}: expected {value!r}")
        features = info.get("features", {})
        camera_keys=session.get("camera_keys",[CAMERA_KEY])
        if (not isinstance(camera_keys,list) or not camera_keys or len(set(camera_keys))!=len(camera_keys)
                or any(k not in (CAMERA_KEY,"observation.images.wrist") for k in camera_keys)):
            raise DatasetError("Invalid camera feature set")
        expected = _feature_definitions(tuple(session.get("image_shape", [])), control_mode,camera_keys)
        if {k for k,v in features.items() if v.get("dtype")=="video"}!=set(camera_keys):
            raise DatasetError("Dataset video feature set differs from session")
        for key, specification in expected.items():
            actual = features.get(key, {})
            if actual.get("dtype") != specification["dtype"] or list(actual.get("shape", [])) != list(specification["shape"]):
                raise DatasetError(f"Incompatible feature {key}: {actual}")
            if actual.get("names") != specification["names"]:
                raise DatasetError(f"Incompatible feature names for {key}")
        if session.get("fps") != info.get("fps"):
            raise DatasetError("Session fps disagrees with official dataset fps")
        if not isinstance(info.get("fps"), int) or isinstance(info["fps"], bool) or info["fps"] < 1:
            raise DatasetError("Dataset fps must be a positive integer")
        if not isinstance(info.get("chunks_size"), int) or info["chunks_size"] < 1:
            raise DatasetError("Dataset chunks_size must be a positive integer")
        if session.get("camera_key") != CAMERA_KEY or session.get("color_space") != "RGB":
            raise DatasetError("Dataset camera key/color space does not match the RGB contract")
        if [item.get("episode_index") for item in episodes] != list(range(total)):
            raise DatasetError("Episode indices must be contiguous and match total_episodes")
        if sum(item.get("length", 0) for item in episodes) != info.get("total_frames"):
            raise DatasetError("Episode lengths disagree with total_frames")
    return {"root": str(root), "info": info, "session": session, "episodes": episodes,
            "total_episodes": total, "total_frames": info.get("total_frames"), "fps": info.get("fps")}


def _contained_path(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root):
        raise DatasetError(f"Dataset metadata points outside its root: {relative}")
    return candidate


def validate_dataset(root: str | Path, *, deep: bool = False) -> dict:
    """Validate official files, provenance, and optionally every numeric/video row.

    ``deep=True`` requires pyarrow and PyAV from the training environment.
    The check is offline and does not silently fetch missing files from the Hub.
    """
    errors: list[str] = []
    warnings: list[str] = []
    try:
        summary = inspect_dataset(root, strict=True)
    except (DatasetError, TypeError, ValueError) as exc:
        return {"valid": False, "errors": [str(exc)], "warnings": [], "root": str(root)}
    root = Path(summary["root"])
    info = summary["info"]
    unfinished = list((root / "meta/nexarm").glob("*.pending.json")) + list((root / "meta/nexarm").glob("*.tmp"))
    if unfinished:
        errors.append("Incomplete recording artifacts: " + ", ".join(path.name for path in unfinished))
    fps = info["fps"]
    if not isinstance(fps, int) or isinstance(fps, bool) or fps < 1:
        errors.append("Official fps must be a positive integer")
    if info.get("total_episodes", 0) == 0:
        warnings.append("Dataset contains no saved episodes")
    else:
        for relative in ["meta/tasks.jsonl", "meta/episodes_stats.jsonl"]:
            if not (root / relative).is_file():
                errors.append(f"Missing {relative}")
    if (root / "meta/episodes_stats.jsonl").is_file():
        try:
            stats = _read_jsonl(root / "meta/episodes_stats.jsonl")
            if [x.get("episode_index") for x in stats] != list(range(info["total_episodes"])):
                errors.append("Episode statistics do not cover all episodes")
        except DatasetError as exc:
            errors.append(str(exc))
    parquet = av = None
    if deep:
        try:
            parquet = importlib.import_module("pyarrow.parquet")
            av = importlib.import_module("av")
        except ImportError as exc:
            errors.append(f"Deep validation requires pyarrow and av: {exc}")
    expected_index = 0
    for episode in summary["episodes"]:
        ep = episode["episode_index"]
        length = episode["length"]
        if length < 1:
            errors.append(f"episode {ep}: must contain at least one frame")
        try:
            chunk = ep // info["chunks_size"]
            data_path = _contained_path(root, info["data_path"].format(episode_chunk=chunk, episode_index=ep))
            video_paths = [_contained_path(root, info["video_path"].format(episode_chunk=chunk, episode_index=ep, video_key=key))
                           for key in summary["session"].get("camera_keys",[CAMERA_KEY])]
            for file in [data_path, *video_paths]:
                if not file.is_file() or file.stat().st_size == 0:
                    errors.append(f"episode {ep}: missing or empty {file.relative_to(root)}")
            sidecar = root / f"meta/nexarm/episode_{ep:06d}.json"
            audit_path = root / f"meta/nexarm/episode_{ep:06d}.timing.jsonl"
            provenance = _read_json(sidecar)
            if provenance.get("episode_index") != ep or provenance.get("length") != length:
                errors.append(f"episode {ep}: provenance length/index mismatch")
            if provenance.get("success") is not None and not isinstance(provenance.get("success"), bool):
                errors.append(f"episode {ep}: invalid success label")
            timing = _read_jsonl(audit_path)
            if len(timing) != length or [t.get("frame_index") for t in timing] != list(range(length)):
                errors.append(f"episode {ep}: timing audit rows do not match data")
            if not np.allclose([t.get("timestamp", np.nan) for t in timing], np.arange(length) / fps,
                               atol=1e-8, rtol=0):
                errors.append(f"episode {ep}: timing audit nominal timestamps do not match data")
            if deep and parquet is not None and av is not None and data_path.is_file() and all(p.is_file() for p in video_paths):
                table = parquet.read_table(data_path)
                if table.num_rows != length:
                    errors.append(f"episode {ep}: parquet row count mismatch")
                for key in ["observation.state", "action"]:
                    values = np.asarray(table[key].to_pylist(), dtype=np.float32)
                    if values.shape != (length, 6) or not np.isfinite(values).all():
                        errors.append(f"episode {ep}: invalid {key}")
                    mode = summary["session"].get("control_mode")
                    if mode in ("servo_counts", "servo_counts_binary_gripper"):
                        if key == "observation.state" or mode == "servo_counts":
                            invalid = np.any(values < 0) or np.any(values > 4096) or np.any(values != np.rint(values))
                        else:
                            invalid = (np.any(values[:, :5] < 0) or np.any(values[:, :5] > 4096)
                                       or np.any(values[:, :5] != np.rint(values[:, :5]))
                                       or not np.isin(values[:, 5], (0, 1)).all())
                        if invalid:
                            errors.append(f"episode {ep}: {key} violates {mode} action/state contract")
                timestamps = np.asarray(table["timestamp"].to_pylist()).reshape(-1)
                if not np.allclose(timestamps, np.arange(length) / fps, atol=1e-4, rtol=0):
                    errors.append(f"episode {ep}: timestamps are not frame_index/fps")
                for key, expected in [("frame_index", np.arange(length)),
                                      ("episode_index", np.full(length, ep)),
                                      ("index", np.arange(expected_index, expected_index + length))]:
                    if not np.array_equal(np.asarray(table[key].to_pylist()).reshape(-1), expected):
                        errors.append(f"episode {ep}: invalid {key} sequence")
                for video_path in video_paths:
                    with av.open(str(video_path)) as container:
                        count = 0
                        for decoded in container.decode(video=0):
                            count += 1
                            if (decoded.height, decoded.width, 3) != tuple(summary["session"]["image_shape"]):
                                raise DatasetError("Video dimensions do not match image_shape")
                        if count != length:
                            errors.append(f"episode {ep}: {video_path.name} decoded video frame count {count} != {length}")
        except Exception as exc:
            # Corrupted MP4/Parquet can raise library-specific exceptions.
            # Validation is a report API; do not turn invalid files into a crash.
            errors.append(f"episode {ep}: {exc}")
        expected_index += length
    return {"valid": not errors, "errors": errors, "warnings": warnings,
            "root": str(root), "total_episodes": info["total_episodes"],
            "total_frames": info["total_frames"], "codebase_version": info["codebase_version"]}


class V21Recorder:
    """Record absolute targets through official LeRobot v2.1.

    Active loops supply pre-command observations after successfully submitting
    an action. Passive loops explicitly declare future measured-state labels
    in provenance and supply pairing times. No hardware is contacted here.
    """

    def __init__(
        self, repo_id: str, root: str | Path, fps: int, *, robot_type: str = "nexarm",
        image_shape: tuple[int, int, int] = (480, 640, 3),
        task: str = "pick up the shoe", resume: bool = False,
        provenance: Mapping[str, Any] | None = None,
        control_mode: str = "cartesian_pose",
        image_writer_threads: int = 0,
        camera_keys: tuple[str, ...] | None = None,
    ):
        contract = _contract(control_mode)
        if type(image_writer_threads) is not int or not 0 <= image_writer_threads <= 16:
            raise ValueError("image_writer_threads must be an integer in [0,16]")
        if not isinstance(fps, int) or isinstance(fps, bool) or fps < 1:
            raise ValueError("fps must be a positive integer")
        image_shape = tuple(image_shape)
        if len(image_shape) != 3 or image_shape[2] != 3 or any(not isinstance(v, int) or v < 1 for v in image_shape):
            raise ValueError("image_shape must be (height, width, 3) with positive integer dimensions")
        if image_shape[0] % 2 or image_shape[1] % 2:
            raise ValueError("Video height/width must be even for the official yuv420p encoder")
        if min(image_shape[:2]) < 64:
            raise ValueError("Video height/width must be at least 64 for the official libsvtav1 encoder")
        if not isinstance(repo_id, str) or len(repo_id.split("/")) != 2 or not all(repo_id.split("/")):
            raise ValueError("repo_id must be namespace/dataset_name, even for local-only recording")
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a nonempty string")
        self.root = Path(root).expanduser().resolve()
        self.repo_id, self.fps, self.image_shape, self.task = repo_id, fps, image_shape, task
        self.control_mode = control_mode
        self.camera_keys=tuple(camera_keys or (CAMERA_KEY,))
        if (not self.camera_keys or len(set(self.camera_keys))!=len(self.camera_keys)
                or any(key not in (CAMERA_KEY,"observation.images.wrist") for key in self.camera_keys)):
            raise ValueError("invalid camera feature keys")
        self.provenance = _json_copy(dict(provenance or {}))
        self._timings: list[dict] = []
        self._closed = False
        module = _load_lerobot()
        if resume:
            report = validate_dataset(self.root)
            if not report["valid"]:
                raise DatasetError("Cannot resume incomplete dataset: " + "; ".join(report["errors"]))
            summary = inspect_dataset(self.root)
            session = summary["session"]
            if session.get("control_mode", "cartesian_pose") != control_mode:
                raise DatasetError("Resume control_mode must match the original dataset")
            if tuple(session.get("camera_keys",[CAMERA_KEY]))!=self.camera_keys:
                raise DatasetError("Resume camera feature set must match original dataset")
            if summary["fps"] != fps or tuple(session["image_shape"]) != image_shape:
                raise DatasetError("Resume fps/image_shape must match the original dataset")
            if session.get("repo_id") != repo_id or session.get("robot_type") != robot_type:
                raise DatasetError("Resume repo_id/robot_type must match the original dataset")
            _check_resume_provenance(session.get("provenance", {}), self.provenance, control_mode)
            if summary["total_episodes"] == 0:
                # The official loader needs saved Parquet and would try the Hub
                # for an empty dataset. Bootstrap its public recording factory
                # in a temporary directory, then bind the empty writer to the
                # existing root. Never replace the user's session or metadata.
                allowed = {Path("meta/info.json"), SESSION_PATH}
                leftovers = [p.relative_to(self.root) for p in self.root.rglob("*")
                             if p.is_file() and p.relative_to(self.root) not in allowed]
                if leftovers:
                    raise DatasetError("Cannot resume empty dataset with untracked artifacts: "
                                       + ", ".join(map(str, leftovers)))
                with tempfile.TemporaryDirectory(prefix=".act-empty-writer-", dir=self.root.parent) as temporary:
                    dataset = module.LeRobotDataset.create(
                        repo_id=repo_id, root=Path(temporary) / "dataset", fps=fps, robot_type=robot_type,
                        features=_feature_definitions(image_shape, control_mode, self.camera_keys),
                        use_videos=True, image_writer_processes=0, image_writer_threads=0,
                        video_backend="pyav", batch_encoding_size=1)
                    if _json_copy(dataset.meta.info) != _json_copy(summary["info"]):
                        dataset.stop_image_writer()
                        raise DatasetError("Empty dataset metadata differs from the official writer contract")
                    dataset.root = self.root
                    dataset.meta.root = self.root
                    self.dataset = dataset
            else:
                self.dataset = module.LeRobotDataset(repo_id=repo_id, root=self.root, video_backend="pyav", batch_encoding_size=1)
            self.dataset.episode_buffer = self.dataset.create_episode_buffer()
        else:
            if self.root.exists():
                raise FileExistsError(f"Dataset root already exists: {self.root}; use resume=True for a complete dataset")
            self.dataset = module.LeRobotDataset.create(
                repo_id=repo_id, root=self.root, fps=fps, robot_type=robot_type,
                features=_feature_definitions(image_shape, control_mode,self.camera_keys), use_videos=True,
                image_writer_processes=0, image_writer_threads=0,
                video_backend="pyav", batch_encoding_size=1,
            )
            session = {
                "schema_version": 1, "dataset_version": DATASET_VERSION, "lerobot_version": LEROBOT_VERSION,
                "lerobot_commit": LEROBOT_COMMIT, "repo_id": repo_id, "robot_type": robot_type,
                "control_mode": control_mode, **_json_copy(contract),
                "camera_key": CAMERA_KEY, "image_shape": list(image_shape), "color_space": "RGB",
                "camera_keys":list(self.camera_keys),
                "fps": fps, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "timestamp_convention": "nominal_frame_index_over_fps; actual_times_in_sidecar",
                "provenance": self.provenance,
            }
            _write_json(self.root / SESSION_PATH, session)
        if self.dataset.meta.info.get("codebase_version") != DATASET_VERSION:
            self.dataset.stop_image_writer()
            raise DatasetError("Official writer did not produce dataset v2.1")
        if image_writer_threads:
            self.dataset.image_writer = CheckedImageWriter(image_writer_threads)

    @property
    def pending_frames(self) -> int:
        return len(self._timings)

    @property
    def episode_index(self) -> int:
        return self.dataset.meta.total_episodes

    def _require_open(self) -> None:
        if self._closed:
            raise DatasetError("Recorder has already been finalized")

    def add_frame(self, state: np.ndarray, action: np.ndarray, image: np.ndarray, *,
                  timing: Mapping[str, Any] | None = None, task: str | None = None) -> None:
        self._require_open()
        state = _pose(state, "state", self.control_mode)
        action = _pose(action, "action", self.control_mode)
        images=image if isinstance(image,dict) else {CAMERA_KEY:image}
        if set(images)!=set(self.camera_keys):
            raise ValueError("image keys must exactly match configured cameras")
        for rgb in images.values():
            if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.shape != self.image_shape:
                raise ValueError(f"image must be an RGB uint8 NumPy array of shape {self.image_shape}")
        task = self.task if task is None else task
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a nonempty string")
        audit = _json_copy(dict(timing or {}))
        audit["frame_index"] = self.pending_frames
        audit["timestamp"] = self.pending_frames / self.fps
        self.dataset.add_frame(
            {"observation.state": state, "action": action,
             **{key:np.ascontiguousarray(rgb).copy() for key,rgb in images.items()}},
            task=task, timestamp=audit["timestamp"],
        )
        self._timings.append(audit)

    def save_episode(self, success: bool | None = True, outcome: str | None = None, *,
                     metadata: Mapping[str, Any] | None = None) -> int:
        self._require_open()
        if not self.pending_frames:
            raise DatasetError("Cannot save an empty episode")
        if success is not None and not isinstance(success, bool):
            raise ValueError("success must be True, False, or None")
        if outcome is not None and not isinstance(outcome, str):
            raise ValueError("outcome must be a string or None")
        index, length = self.episode_index, self.pending_frames
        details = {
            "episode_index": index, "length": length, "success": success,
            "outcome": outcome or ("success" if success is True else "failure" if success is False else "unlabeled"),
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "provenance": self.provenance, "metadata": _json_copy(dict(metadata or {})),
            "timestamp_convention": "nominal_frame_index_over_fps",
            "timing_summary": _timing_summary(self._timings, self.fps),
        }
        sidecar = self.root / f"meta/nexarm/episode_{index:06d}.json"
        pending = sidecar.with_suffix(".pending.json")
        _write_json(pending, details)
        audit_path = self.root / f"meta/nexarm/episode_{index:06d}.timing.jsonl"
        audit_tmp = audit_path.with_suffix(".jsonl.tmp")
        audit_tmp.write_text(
            "".join(json.dumps(t, ensure_ascii=False, allow_nan=False) + "\n" for t in self._timings), encoding="utf-8",
        )
        # LeRobot computes statistics, writes Parquet, and encodes MP4 before
        # finalizing official episode metadata. Never substitute local serializers.
        self.dataset.save_episode()
        audit_tmp.replace(audit_path)
        pending.replace(sidecar)
        self._timings.clear()
        return index

    def discard_episode(self) -> None:
        self._require_open()
        index = self.episode_index
        writer = getattr(self.dataset, "image_writer", None)
        if writer is not None:
            writer.wait_until_done()
        self.dataset.clear_episode_buffer()
        # Official v0.3.3 only removes PNGs here when an async image_writer is
        # present. Our synchronous writer needs explicit cleanup of this exact
        # unsaved episode so a shorter retry cannot inherit stale video frames.
        for key in self.camera_keys:
            image_dir = self.root / "images" / key / f"episode_{index:06d}"
            if image_dir.is_dir():
                shutil.rmtree(image_dir)
        self._timings.clear()

    discard = discard_episode

    def finalize(self, *, discard_pending: bool = False) -> None:
        if self._closed:
            return
        if self.pending_frames:
            if not discard_pending:
                raise DatasetError("Unsaved frames remain; save_episode() or discard_episode() before finalize()")
            self.discard_episode()
        self.dataset.stop_image_writer()
        self._closed = True

    def __enter__(self) -> "V21Recorder":
        self._require_open()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.finalize(discard_pending=exc_type is not None)


def _timing_summary(rows: list[dict], fps: int) -> dict:
    result: dict[str, Any] = {"nominal_fps": fps, "num_frames": len(rows), "actual_timing_available": False}
    # Support capture loop's monotonic timestamps. Host receipt is not camera
    # exposure time: the original per-frame records retain this distinction.
    for key, scale in [("loop_start_ns", 1e-9), ("capture_monotonic_ns", 1e-9),
                       ("loop_start_s", 1.0), ("monotonic_s", 1.0),
                       ("command_send_start_monotonic_s", 1.0)]:
        if all(isinstance(row.get(key), (int, float)) and math.isfinite(row[key]) for row in rows):
            values = np.asarray([row[key] for row in rows], dtype=np.float64) * scale
            if len(values) > 1:
                intervals = np.diff(values)
                result.update({"actual_timing_available": True, "source": key,
                               "interval_min_s": float(intervals.min()), "interval_max_s": float(intervals.max()),
                               "interval_mean_s": float(intervals.mean()),
                               "max_abs_interval_error_s": float(np.abs(intervals - 1 / fps).max()),
                               "nonmonotonic_intervals": int((intervals <= 0).sum())})
            break
    return result
