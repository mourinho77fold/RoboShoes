"""Offline first-action errors on complete held-out episodes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .policy import ACTInference, ACTION_NAMES, STATE_KEY


def evaluate(root, checkpoint, output, *, device="cpu", split="test"):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from .dataset import inspect_dataset, validate_dataset
    from .train import _dataset_fingerprint
    root, checkpoint, output = Path(root).resolve(), Path(checkpoint).resolve(), Path(output)
    if output.exists():
        raise FileExistsError(output)
    summary = inspect_dataset(root)
    validation = validate_dataset(root, deep=False)
    if not validation["valid"]:
        raise ValueError("Incomplete dataset: " + "; ".join(validation["errors"]))
    policy = ACTInference(checkpoint, device=device, expected_fps=summary["fps"],
                          expected_image_shape=tuple(summary["session"]["image_shape"]))
    splits = json.loads((checkpoint / "split.json").read_text())
    ids = splits[split]
    fingerprint = _dataset_fingerprint(root, sorted(i for values in splits.values() for i in values))
    if fingerprint != policy.metadata["dataset_sha256"]:
        raise ValueError("Evaluation dataset differs from checkpoint dataset fingerprint")
    dataset = LeRobotDataset(repo_id=summary["session"]["repo_id"], root=root,
                             episodes=ids, video_backend="pyav")
    absolute_errors, latencies, gripper_truth, gripper_predictions = [], [], [], []
    for i in range(len(dataset)):
        sample = dataset[i]
        observation={STATE_KEY:sample[STATE_KEY].numpy()}
        for key in policy.metadata["camera_keys"]:
            observation[key]=(sample[key].permute(1,2,0).numpy()*255).round().clip(0,255).astype(np.uint8)
        start = time.monotonic()
        prediction = policy.propose(observation)[0]
        latencies.append(time.monotonic() - start)
        absolute_errors.append(np.abs(prediction - sample["action"].numpy()))
        if policy.metadata['control_mode'] == 'servo_counts_binary_gripper':
            gripper_truth.append(int(sample['action'][5]))
            gripper_predictions.append(int(prediction[5]))
    if not absolute_errors:
        raise ValueError("Evaluation split is empty")
    errors = np.asarray(absolute_errors)
    report = {
        "split": split, "episodes": ids, "frames": len(errors),
        "control_mode": policy.metadata.get("control_mode", "cartesian_pose"),
        "units": policy.metadata.get('action_units', policy.metadata["units"]),
        "first_action_mae_native_units": dict(zip(policy.metadata.get("action_names", policy.metadata["state_action_names"]), errors.mean(0).tolist())),
        "first_action_p95_absolute_error": dict(zip(policy.metadata.get("action_names", policy.metadata["state_action_names"]), np.percentile(errors, 95, axis=0).tolist())),
        "inference_latency_s": {"p50": float(np.percentile(latencies, 50)),
                                  "p95": float(np.percentile(latencies, 95))},
        "checkpoint_sha256": hashlib.sha256((checkpoint / "policy.pt").read_bytes()).hexdigest(),
        "physical_grasp_success_rate": None,
        "note": "Offline action error and latency only; physical grasp success requires real robot trials",
    }
    if gripper_truth:
        truth, predicted = np.asarray(gripper_truth), np.asarray(gripper_predictions)
        report['gripper_classification'] = {
            'closed_value': 1, 'open_value': 0, 'score_threshold': .5,
            'accuracy': float((truth == predicted).mean()),
            'confusion_matrix_true_rows_predicted_columns': [
                [int(((truth==i)&(predicted==j)).sum()) for j in (0,1)] for i in (0,1)],
            'note': 'L1-regressed binary score thresholded at 0.5; not a contact detector'}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return report
