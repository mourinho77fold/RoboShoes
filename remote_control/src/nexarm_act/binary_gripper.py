"""Build immutable LeRobot v2.1 datasets with a binary future gripper label."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from .dataset import (CAMERA_KEY, DatasetError, V21Recorder, _read_json,
                      _read_jsonl, _write_json, inspect_dataset, validate_dataset)
from .passive import GRIPPER_CLOSED_THRESHOLD, action_label, label_gripper_closed


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_manifest(root: Path) -> dict[str, str]:
    return {str(path.relative_to(root)): sha256(path)
            for path in sorted(root.rglob("*")) if path.is_file()}


def convert(source: str | Path, destination: str | Path, *, threshold: int = GRIPPER_CLOSED_THRESHOLD) -> dict:
    import av
    import pyarrow.parquet as pq

    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists() or source == destination or source in destination.parents:
        raise DatasetError("Destination must be a new directory outside the immutable source dataset")
    if type(threshold) is not int or not 0 < threshold <= 4096:
        raise ValueError("threshold must be an integer count in [1,4096]")
    summary = inspect_dataset(source)
    checked = validate_dataset(source, deep=True)
    if not checked["valid"]:
        raise DatasetError("Source dataset failed deep validation: " + "; ".join(checked["errors"]))
    session, info = summary["session"], summary["info"]
    if session.get("control_mode") != "servo_counts":
        raise DatasetError("Source must be a raw six-servo-count dataset")
    expected_label = {"source": "future_measured_state", "offset_frames": 1,
                      "actual_controller_command_observed": False, "pairing": "within_episode_only"}
    if session.get("provenance", {}).get("action_label") != expected_label:
        raise DatasetError("Source action labels must be one-frame-ahead measured follower states")
    original_files = file_manifest(source)
    provenance = copy.deepcopy(session["provenance"])
    provenance["action_label"] = action_label(1, threshold)
    lineage = {"schema_version": 1, "operation": "binary_gripper_relabel_from_future_state",
        "source_root": str(source), "source_files_sha256": original_files,
        "source_episodes": summary["total_episodes"], "source_frames": summary["total_frames"],
        "source_fps": summary["fps"], "destination_fps": summary["fps"],
        "source_action_label": expected_label,
        "action_mapping": {"axes_1_to_5": "preserved future measured servo count",
            "axis_6": "future measured servo_6_count > threshold => 1 (closed); otherwise 0 (open)",
            "threshold_count": threshold},
        "state_mapping": "preserve six measured raw counts",
        "images": "decode source video to RGB and re-encode through pinned LeRobot v2.1 writer",
        "physical_gripper_open_close_count_mapping": None,
        "motion_commands_sent": 0, "hardware_synchronized": False}
    with V21Recorder(session["repo_id"], destination, summary["fps"], robot_type=session["robot_type"],
            image_shape=tuple(session["image_shape"]), control_mode="servo_counts_binary_gripper",
            provenance=provenance, image_writer_threads=4) as recorder:
        _write_json(destination / "meta/nexarm/binary_gripper_lineage.json", lineage)
        for episode in summary["episodes"]:
            ep = episode["episode_index"]
            options = {"episode_chunk": ep // info["chunks_size"], "episode_index": ep,
                       "video_key": CAMERA_KEY}
            table_path = source / info["data_path"].format(**options)
            video_path = source / info["video_path"].format(**options)
            table = pq.read_table(table_path)
            states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
            old_actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
            if (states.shape != (episode["length"], 6)
                    or not np.array_equal(old_actions[:-1], states[1:])):
                raise DatasetError(f"episode {ep}: original action labels do not match next sampled feedback")
            timings = _read_jsonl(source / f"meta/nexarm/episode_{ep:06d}.timing.jsonl")
            sidecar = _read_json(source / f"meta/nexarm/episode_{ep:06d}.json")
            tasks = {row["task_index"]: row["task"] for row in _read_jsonl(source / "meta/tasks.jsonl")}
            with av.open(str(video_path)) as container:
                decoded_frames = list(container.decode(video=0))
            if len(decoded_frames) != len(states) or len(timings) != len(states):
                raise DatasetError(f"episode {ep}: image, timing, and state row counts differ")
            for index, (state, future_state, decoded, timing) in enumerate(zip(states, old_actions, decoded_frames, timings)):
                image = decoded.to_ndarray(format="rgb24")
                action = future_state.copy()
                action[5] = label_gripper_closed(future_state[5], threshold)
                audit = {**timing, "frame_index": index, "gripper_closed_label": int(action[5]),
                         "gripper_label_source_count": float(future_state[5]),
                         "gripper_label_threshold_count": threshold,
                         "binary_gripper_relabel": True}
                task = tasks[table["task_index"][index].as_py()]
                recorder.add_frame(state.copy(), action, image, timing=audit, task=task)
            recorder.provenance = copy.deepcopy(sidecar["provenance"])
            recorder.provenance["action_label"] = action_label(1, threshold)
            recorder.save_episode(sidecar.get("success"), sidecar.get("outcome"),
                metadata={**sidecar.get("metadata", {}), "binary_gripper_relabel": {
                    "source_episode": ep, "threshold_count": threshold,
                    "labels": {"closed": 1, "open": 0}}})
            print(f"converted episode {ep}: {len(states)} frames", flush=True)
    if file_manifest(source) != original_files:
        raise DatasetError("Source dataset changed during conversion")
    destination_check = validate_dataset(destination, deep=True)
    if not destination_check["valid"]:
        raise DatasetError("Converted dataset failed deep validation: " + "; ".join(destination_check["errors"]))
    return verify(source, destination, threshold=threshold)


def verify(source: str | Path, destination: str | Path, *, threshold: int) -> dict:
    import av
    import pyarrow.parquet as pq

    source, destination = Path(source).resolve(), Path(destination).resolve()
    old, new = inspect_dataset(source), inspect_dataset(destination)
    if (old["total_episodes"], old["total_frames"], old["fps"]) != (
            new["total_episodes"], new["total_frames"], new["fps"]):
        raise DatasetError("Episode/frame counts or fps differ after conversion")
    lineage = _read_json(destination / "meta/nexarm/binary_gripper_lineage.json")
    if lineage["source_files_sha256"] != file_manifest(source):
        raise DatasetError("Source fingerprints differ from conversion lineage")
    report = {"valid": True, "source_root": str(source), "destination_root": str(destination),
        "total_episodes": new["total_episodes"], "total_frames": new["total_frames"],
        "fps": new["fps"], "threshold_count": threshold, "closed_label": 1, "open_label": 0,
        "state_counts_preserved": True, "first_five_future_actions_preserved": True,
        "source_immutable": True, "episodes": []}
    for episode in old["episodes"]:
        ep = episode["episode_index"]
        options = {"episode_chunk": ep // old["info"]["chunks_size"], "episode_index": ep,
                   "video_key": CAMERA_KEY}
        old_table = pq.read_table(source / old["info"]["data_path"].format(**options))
        new_table = pq.read_table(destination / new["info"]["data_path"].format(**options))
        states = np.asarray(old_table["observation.state"].to_pylist(), dtype=np.float32)
        old_actions = np.asarray(old_table["action"].to_pylist(), dtype=np.float32)
        new_states = np.asarray(new_table["observation.state"].to_pylist(), dtype=np.float32)
        new_actions = np.asarray(new_table["action"].to_pylist(), dtype=np.float32)
        expected = old_actions.copy()
        expected[:, 5] = (old_actions[:, 5] > threshold).astype(np.float32)
        if not np.array_equal(states, new_states) or not np.array_equal(old_actions[:, :5], new_actions[:, :5]):
            raise DatasetError(f"episode {ep}: states or first five action axes changed")
        if not np.array_equal(expected, new_actions) or not np.isin(new_actions[:, 5], (0, 1)).all():
            raise DatasetError(f"episode {ep}: binary gripper label mismatch")
        source_video = source / old["info"]["video_path"].format(**options)
        result_video = destination / new["info"]["video_path"].format(**options)
        max_rgb_mae = 0.0
        with av.open(str(source_video)) as left, av.open(str(result_video)) as right:
            left_frames, right_frames = list(left.decode(video=0)), list(right.decode(video=0))
            if len(left_frames) != len(right_frames) or len(left_frames) != len(states):
                raise DatasetError(f"episode {ep}: frame count changed")
            for a, b in zip(left_frames, right_frames):
                left_rgb = a.to_ndarray(format="rgb24").astype(np.int16)
                right_rgb = b.to_ndarray(format="rgb24").astype(np.int16)
                max_rgb_mae = max(max_rgb_mae, float(np.abs(left_rgb - right_rgb).mean()))
        if max_rgb_mae > 15:
            raise DatasetError(f"episode {ep}: video re-encode RGB MAE {max_rgb_mae:.2f} exceeds 15")
        row = {"episode_index": ep, "frames": len(states),
               "closed_labels": int(np.sum(new_actions[:, 5] == 1)),
               "open_labels": int(np.sum(new_actions[:, 5] == 0)),
               "video_rgb_frames_verified": len(left_frames), "decoded_rgb_mae_max": max_rgb_mae}
        report["episodes"].append(row)
    _write_json(destination / "meta/nexarm/binary_gripper_validation.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--threshold-count", type=int, default=GRIPPER_CLOSED_THRESHOLD)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    result = (verify(args.source, args.destination, threshold=args.threshold_count) if args.verify_only
              else convert(args.source, args.destination, threshold=args.threshold_count))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
