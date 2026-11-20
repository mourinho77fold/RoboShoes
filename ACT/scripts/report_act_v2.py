"""Export ACT v2 and compare v1/v2 on the same unseen episodes, offline."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def error_metrics(prediction, target, valid, episode_ids):
    error = np.abs(prediction - target).astype(np.float64)
    first = error[:, 0]
    counts = valid.sum(axis=0)
    horizon = (error * valid[..., None]).sum(axis=0) / counts[:, None]
    chunk = (error * valid[..., None]).sum(axis=(0, 1)) / valid.sum()
    per_episode = {}
    for episode in sorted(set(episode_ids.tolist())):
        mask = episode_ids == episode
        selected_valid = valid[mask]
        selected_error = error[mask]
        per_episode[str(episode)] = {
            "frames": int(mask.sum()),
            "first_action_mae_mean": float(first[mask].mean()),
            "chunk_mae_mean": float((selected_error * selected_valid[..., None]).sum() / (selected_valid.sum() * 6)),
        }
    return {
        "first_action_mae": first.mean(axis=0).tolist(),
        "first_action_mae_mean": float(first.mean()),
        "first_action_p95_error": np.percentile(first, 95, axis=0).tolist(),
        "chunk_mae": chunk.tolist(), "chunk_mae_mean": float(chunk.mean()),
        "horizon_mae": horizon.tolist(), "horizon_valid_samples": counts.tolist(),
        "valid_action_targets": int(valid.sum()), "per_episode": per_episode,
    }


def figures(run, destination, report, prediction_data):
    output = destination / "figures"
    output.mkdir(exist_ok=True)
    config = read(run / "train_config.json")
    root = Path(config["dataset_root"])
    info = read(root / "meta/info.json")
    episodes = [json.loads(line) for line in (root / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]
    records = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]
    initial = read(run / "initial_evaluation.json")
    steps = np.array([r["step"] for r in records])
    if not np.all(np.diff(steps) > 0):
        raise ValueError("Metrics must have strictly increasing steps")
    evaluation = [r for r in records if "validation" in r]
    val_steps = [0] + [r["step"] for r in evaluation]
    val_prior = [initial["prior_l1"]] + [r["validation"]["prior_l1"] for r in evaluation]
    colors = {"v1": "#94a3b8", "v2": "#2563eb", "hold": "#f59e0b"}
    labels = {"v1": "ACT v1", "v2": "ACT v2", "hold": "Hold current state"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": .18, "savefig.facecolor": "white"})

    def save(fig, name):
        for extension in ("png", "svg"):
            fig.savefig(output / f"{name}.{extension}", dpi=170, bbox_inches="tight")
        plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(13, 8.2), constrained_layout=True)
    fig.suptitle("ACT v2 | Fine-tuning loss and held-out validation", weight="bold", fontsize=16)
    for key, label, color in [("train_loss", "Total: L1 + 10 x KL", "#2563eb"),
                               ("l1_loss", "Reconstruction L1", "#16a085")]:
        axs[0, 0].plot(steps, [r[key] for r in records], label=label, color=color, lw=1.2)
    axs[0, 0].set(title="Training mini-batches (sampled log points)", yscale="log", ylabel="Normalized loss")
    axs[0, 0].legend(fontsize=9)
    axs[0, 1].plot(val_steps, val_prior, "o-", color="#8b5cf6", label="Validation prior L1 (zero latent)")
    chosen = report["best_optimizer_step"]
    selected = report["selected_validation"]["prior_l1"]
    axs[0, 1].scatter([chosen], [selected], marker="*", color="#dc2626", s=160, zorder=5, label=f"Exported: step {chosen:,}")
    axs[0, 1].set(title=f"5 unseen validation episodes | {val_prior[0]:.3f} -> {selected:.3f}", ylabel="Normalized prior L1")
    axs[0, 1].legend(fontsize=9)
    axs[1, 0].plot(steps, [10 * r["kld_loss"] for r in records], color="#e17828")
    axs[1, 0].set(title="Weighted CVAE regularizer: 10 x KL", ylabel="Weighted KL (log scale)", yscale="log")
    axs[1, 1].plot([r["step"] for r in evaluation], [r["validation"]["l1_loss"] for r in evaluation], "o-", label="Validation posterior L1", color="#16a085")
    axs[1, 1].plot(val_steps, val_prior, "o-", label="Validation prior L1", color="#8b5cf6")
    axs[1, 1].set(title="Posterior reconstruction vs. inference objective", ylabel="Normalized loss")
    axs[1, 1].legend(fontsize=9)
    for ax in axs.flat:
        ax.set_xlabel("Additional optimizer step after v1")
    save(fig, "01_loss_curves")

    fig, axs = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    fig.suptitle("Same held-out test set | 5 episodes, 1,938 frames | lower is better", weight="bold", fontsize=15)
    x = np.arange(6)
    for ax, metric, title in zip(axs, ["first_action_mae", "chunk_mae"],
                               ["First predicted action (~33 ms ahead)", "All valid actions in 30-step chunks (~1 s)"]):
        for offset, model in zip([-.25, 0, .25], ["v1", "v2", "hold"]):
            values = report["models"][model][metric]
            bars = ax.bar(x + offset, values, .24, color=colors[model], label=labels[model])
            ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=3)
        ymax = max(max(report["models"][m][metric]) for m in colors)
        ax.set(title=title, xticks=x, xticklabels=[f"Servo {i + 1}" for i in x], ylabel="MAE (raw servo counts)", ylim=(0, ymax * 1.23))
        ax.legend(fontsize=8)
        ax.grid(axis="x", visible=False)
    save(fig, "02_test_action_errors")

    fig, axs = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    fig.suptitle("Held-out prediction horizon and episode comparison", weight="bold", fontsize=15)
    for model in colors:
        values = np.array(report["models"][model]["horizon_mae"]).mean(axis=1)
        axs[0].plot(np.arange(1, len(values) + 1) / info["fps"], values, label=labels[model], color=colors[model], lw=2)
    axs[0].set(title="Error by prediction horizon (six-joint mean)", xlabel="Seconds into the future", ylabel="MAE (raw servo counts)")
    axs[0].legend()
    x = np.arange(len(report["test_episodes"]))
    for offset, model in zip([-.25, 0, .25], colors):
        values = [report["models"][model]["per_episode"][str(e)]["chunk_mae_mean"] for e in report["test_episodes"]]
        axs[1].bar(x + offset, values, .24, label=labels[model], color=colors[model])
    axs[1].set(title="Chunk error for each untouched test episode", xticks=x, xticklabels=[f"Ep {i}" for i in report["test_episodes"]], ylabel="MAE (raw servo counts)")
    axs[1].legend(fontsize=9)
    axs[1].grid(axis="x", visible=False)
    save(fig, "03_horizon_and_episodes")

    episode = report["test_episodes"][0]
    mask = prediction_data["episode_ids"] == episode
    time = np.arange(mask.sum()) / info["fps"]
    fig, axs = plt.subplots(3, 2, figsize=(13, 9), constrained_layout=True)
    fig.suptitle(f"Unseen episode {episode} | first-action predictions vs. measured next-state labels", weight="bold", fontsize=14)
    for joint, ax in enumerate(axs.flat):
        ax.plot(time, prediction_data["target"][mask, 0, joint], color="#111827", lw=1.5, label="Recorded next-state target")
        for model in ("v1", "v2"):
            ax.plot(time, prediction_data[model][mask, 0, joint], color=colors[model], lw=1.1, alpha=.9, label=labels[model])
        ax.set(title=f"Servo {joint + 1}", xlabel="Observation time within episode (s)", ylabel="Raw servo counts")
    axs[0, 0].legend(fontsize=8)
    save(fig, "04_test_trajectory")

    split_colors = {"train": "#2563eb", "validation": "#8b5cf6", "test": "#e17828"}
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    fig.suptitle(f"Dataset v2 | {len(episodes)} episodes | {info['total_frames']:,} frames | 30 Hz", weight="bold", fontsize=16)
    for name, ids in report["split"].items():
        selected_eps = [ep for ep in episodes if ep["episode_index"] in ids]
        axs[0].bar([ep["episode_index"] for ep in selected_eps], [ep["length"] / info["fps"] for ep in selected_eps], color=split_colors[name], label=name.title())
    axs[0].set(title="Saved duration by episode; no frame-level split", xlabel="Episode index", ylabel="Nominal seconds (frames / 30)")
    axs[0].legend()
    for i, (name, ids) in enumerate(report["split"].items()):
        value = report["split_frames"][name]
        axs[1].bar(i, value, color=split_colors[name])
        axs[1].text(i, value, f"{value:,} frames\n{len(ids)} episodes", ha="center", va="bottom", fontsize=10)
    axs[1].set(title="Training / validation / untouched test", xticks=range(3), xticklabels=[s.title() for s in report["split"]], ylabel="Frames")
    axs[1].set_ylim(0, max(report["split_frames"].values()) * 1.2)
    save(fig, "05_dataset_split")

    # Choose observations deterministically, without selecting favorable errors.
    import av
    video = root / info["video_path"].format(episode_chunk=episode // info["chunks_size"],
        episode_index=episode, video_key="observation.images.front")
    length = next(ep["length"] for ep in episodes if ep["episode_index"] == episode)
    selected_frames = [0, length // 2, length - 1]
    snapshots = {}
    with av.open(str(video)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index in selected_frames:
                snapshots[index] = frame.to_ndarray(format="rgb24")
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    fig.suptitle(f"Recorded camera observations | held-out episode {episode}", weight="bold", fontsize=15)
    for ax, index in zip(axs, selected_frames):
        ax.imshow(snapshots[index])
        ax.set_title(f"Frame {index} | t = {index / info['fps']:.2f} s")
        ax.axis("off")
    save(fig, "06_camera_observations")

    with (output / "loss_samples.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["additional_step", "batch_total_loss", "batch_l1", "batch_kl", "validation_prior_l1"])
        writer.writerow([0, "", "", "", initial["prior_l1"]])
        for r in records:
            writer.writerow([r["step"], r["train_loss"], r["l1_loss"], r["kld_loss"], r.get("validation", {}).get("prior_l1", "")])
    with (output / "test_horizon_errors.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["horizon_step", "seconds", "valid_samples", "v1_mean_mae", "v2_mean_mae", "hold_mean_mae"])
        for h in range(config["chunk_size"]):
            writer.writerow([h + 1, (h + 1) / info["fps"], report["models"]["v2"]["horizon_valid_samples"][h],
                             *[float(np.mean(report["models"][model]["horizon_mae"][h])) for model in colors]])
    with (output / "test_per_episode.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["episode_index", "model", "frames", "first_action_mae", "chunk_mae"])
        for episode in report["test_episodes"]:
            for model in colors:
                row = report["models"][model]["per_episode"][str(episode)]
                writer.writerow([episode, model, row["frames"], row["first_action_mae_mean"], row["chunk_mae_mean"]])
    return val_prior


def markdown(destination, run, report, val_prior):
    models = report["models"]
    gain = lambda key: 100 * (1 - models["v2"][key] / models["v1"][key])
    first_baseline = ("第二版第一步误差仍高于保持当前位置基线，短时控制预测尚有改进空间。"
                      if models["v2"]["first_action_mae_mean"] >= models["hold"]["first_action_mae_mean"]
                      else "第二版第一步误差低于保持当前位置基线。")
    chunk_baseline = ("第二版整段误差低于保持当前位置基线，说明在约 1 秒预测范围内学到了超过静止假设的动作信息。"
                      if models["v2"]["chunk_mae_mean"] < models["hold"]["chunk_mae_mean"]
                      else "第二版整段误差尚未优于保持当前位置基线，暂不能据此认为学到了有效的未来动作。")
    rows = "\n".join(f"| {name} | {models[model]['first_action_mae_mean']:.2f} | {models[model]['chunk_mae_mean']:.2f} |"
                       for model, name in [("v1", "ACT 第一版"), ("v2", "ACT 第二版"), ("hold", "保持当前从臂位置")])
    text = f"""# ACT 第二版训练与离线评估报告

生成时间：{report['generated_at_utc']}。推理权重：[policy.pt](policy.pt)。
加载时必须保留同目录的 metadata.json、normalization.json 和 policy_config.json。

## 本次使用的数据与训练方式

- 共 51 集、20,401 帧，30 Hz，约 11.33 分钟；在第一版 5 集基础上新增 46 集。
- 按完整 episode 划分：41 集训练（16,493 帧）、5 集验证（1,970 帧）、5 集测试（1,938 帧）。
- 测试集编号：{report['test_episodes']}；第一、二版均未使用这 5 集训练。验证集用于选择权重，测试集不参与选择。
- 从第一版 step 5,000 的权重初始化，新增训练 {report['additional_optimizer_steps']:,} 步；优化器重新建立。
- 保留第一版归一化参数；这些统计量只来自 0–4 集，且这 5 集均在第二版训练集中，未使用验证或测试数据统计。
- ResNet18 + ACT Transformer；RGB 从 640×480 缩放到 224×224；输入图像和六路从臂实测位置，不含语言。
- 每次预测 30 步（约 1 秒），配置执行步数为 1；batch 32，主网络学习率 5e-5，视觉骨干 2e-5。
- 动作标签是**下一帧从臂实测位置**，不是直接采集到的主臂命令。每个未来动作对应后续实测位置，episode 边界填充不计入误差。

## Loss 与选模

![Loss 曲线](figures/01_loss_curves.png)

验证集零潜变量推理的归一化 prior L1 从 **{val_prior[0]:.6f}** 降到最佳 **{report['selected_validation']['prior_l1']:.6f}**，
相对下降 **{100 * (1 - report['selected_validation']['prior_l1'] / val_prior[0]):.2f}%**。
导出的是新增训练 **step {report['best_optimizer_step']:,}** 的验证最优权重，最后一步为 {report['additional_optimizer_steps']:,}。
最后一步验证 prior L1 是 {val_prior[-1]:.6f}。后段训练损失下降时，验证指标有波动；因此依据验证集选模，不能仅凭训练损失下降判断泛化改善。
mini-batch 曲线只连接真实日志点，未平滑或补造；训练总目标是 L1 + 10×KL。
训练后验重建损失和零潜变量推理损失定义不同，不能当成同一指标直接比较。

## 同一独立测试集上的结果

单位均为原始舵机计数（raw_count），越小越好。六路等权平均，样本按有效帧/动作加权。

| 模型/基线 | 第一步 MAE（约 33 ms） | 整段 30 步 MAE（约 1 s） |
|---|---:|---:|
{rows}

第二版相对第一版：第一步误差降低 **{gain('first_action_mae_mean'):.2f}%**，整段动作误差降低 **{gain('chunk_mae_mean'):.2f}%**。

{first_baseline}{chunk_baseline}

![测试集六关节误差](figures/02_test_action_errors.png)

![不同预测时域与每集误差](figures/03_horizon_and_episodes.png)

保持当前位置基线把当前从臂状态重复作为未来预测。由于动作标签只领先一帧，短时运动连续，
第一步基线可能非常强；必须同时看 1 秒整段误差，不能只用训练 loss 宣称模型可抓取。

## 未见过的示范轨迹

![测试示范轨迹](figures/04_test_trajectory.png)

固定展示测试集编号最小的一集，没有按误差挑选。横轴是观测帧相对时间；目标是该观测对应的下一帧位置。
这是逐帧输入真实观测的离线预测，不是闭环机器人执行轨迹。

![数据划分](figures/05_dataset_split.png)

![实际相机观测](figures/06_camera_observations.png)

三张图取自同一测试 episode 的首帧、中帧和末帧，来自真实采集视频，不是模型生成图像。

## 适用范围与文件

- 测试是同一鞋子/场景记录中的 episode 留出；不代表换鞋、换光照、换场景的泛化。5 集测试也不足以支持稳定成功率估计。
- **没有执行实机抓取，实机成功率未知**。离线误差不包含闭环漂移、接触、失误恢复或动作跟踪误差。
- 采集并非硬件触发同步；30 Hz 是记录目标频率，真实时间保留在 timing sidecar 中。
- 输入与动作仍沿用原数据的原始舵机计数语义；本次训练和评估不连接机械臂。
- 推理导出：`{destination}`；继续训练用带优化器的 `{run}` 或其 `best` 子目录。
- 评估完整数值：`evaluation.json`；测试预测数组：`test_predictions.npz`。
- 图表均有 PNG / SVG，原始曲线和误差数值见 `figures/*.csv`。
- 固定数据副本：`{report['dataset_root']}`；SHA256：`{report['dataset_sha256']}`。
- v1 权重 SHA256：`{report['source_checkpoint_sha256']}`。
- v2 权重 SHA256：`{report['checkpoint_sha256']}`。

复现导出和评估（同名输出存在时会拒绝覆盖；可指定新的 --export）：

```bash
CUDA_VISIBLE_DEVICES=3 .venv-gpu/bin/python scripts/report_act_v2.py \
  --run outputs/act-shoes-v002 --baseline checkpoints/act-1 \
  --export checkpoints/act-2 --device cuda
```
"""
    (destination / "REPORT.md").write_text(text, encoding="utf-8")
    (destination / "README.md").write_text(
        "# ACT 第二版权重\n\n"
        "51 集示范，41 / 5 / 5 集训练 / 验证 / 测试；从第一版微调。\n\n"
        f"导出验证最优 step {report['best_optimizer_step']}，本次共新增训练 {report['additional_optimizer_steps']} 步。\n\n"
        "[图文报告](REPORT.md)；[评估数值](evaluation.json)。\n\n"
        "policy.pt 是推理权重，必须连同本目录 JSON 使用；不包含优化器。\n"
        "加载：ACTInference('checkpoints/act-2', expected_control_mode='servo_counts')。\n"
        "实机抓取成功率尚未测试。\n", encoding="utf-8")


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=project / "outputs/act-shoes-v002")
    parser.add_argument("--baseline", type=Path, default=project / "checkpoints/act-1")
    parser.add_argument("--export", type=Path, default=project / "checkpoints/act-2")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    import torch
    import av
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from nexarm_act.policy import ACTInference, IMAGE_KEY, STATE_KEY
    from nexarm_act.train import ActionChunkDataset, _dataset_fingerprint
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    run = args.run.resolve()
    destination = args.export.resolve()
    temporary = destination.with_name(destination.name + ".partial")
    if destination.exists() or temporary.exists():
        raise FileExistsError("Export or .partial exists; inspect it and choose a new destination")
    result = read(run / "result.json")
    config = read(run / "train_config.json")
    split = read(run / "split.json")
    if result["steps"] != config["steps"] or config["overfit"]:
        raise ValueError("Expected completed episode-held-out training")
    source = run / "best"
    saved = torch.load(source / "policy.pt", map_location="cpu", weights_only=True)
    metadata = read(source / "metadata.json")
    baseline_hash = digest(args.baseline / "policy.pt")
    if metadata["initialization"]["checkpoint_sha256"] != baseline_hash:
        raise ValueError("Baseline changed since initialization")
    old_split = read(args.baseline / "split.json")
    if set(old_split["train"]) & (set(split["validation"]) | set(split["test"])):
        raise ValueError("Baseline has seen validation/test episodes")
    root = Path(config["dataset_root"])
    fingerprint = _dataset_fingerprint(root, sorted(sum(split.values(), [])))
    if fingerprint != metadata["dataset_sha256"]:
        raise ValueError("Frozen dataset changed since training")
    temporary.mkdir(parents=True)
    for filename in ("metadata.json", "normalization.json", "policy_config.json", "train_config.json", "split.json"):
        shutil.copy2(source / filename, temporary / filename)
    for filename in ("metrics.jsonl", "initial_evaluation.json", "result.json", "run_manifest.json"):
        if (run / filename).is_file():
            shutil.copy2(run / filename, temporary / filename)
    torch.save({"checkpoint_schema": 1, "policy": saved["policy"], "step": saved["step"]}, temporary / "policy.pt")
    best_step, selected_validation = int(saved["step"]), saved["validation"]
    del saved
    print(json.dumps({"phase": "exported", "best_step": best_step}), flush=True)
    policies = {"v1": ACTInference(args.baseline, device=args.device, expected_fps=30, expected_image_shape=(480, 640, 3), expected_control_mode="servo_counts"),
                "v2": ACTInference(temporary, device=args.device, expected_fps=30, expected_image_shape=(480, 640, 3), expected_control_mode="servo_counts")}
    base = LeRobotDataset(config["repo_id"], root=root, episodes=split["test"], revision="v2.1", video_backend=config["video_backend"])
    dataset = ActionChunkDataset(base, config["chunk_size"], tuple(config["image_size"]), cache_frames=True)
    loader = torch.utils.data.DataLoader(dataset, batch_size=config["batch_size"], shuffle=False, num_workers=0)
    arrays = {key: [] for key in ("v1", "v2", "target", "valid", "state")}
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.to(args.device) for k, v in batch.items()}
            for name, policy in policies.items():
                prediction = policy.policy.predict_action_chunk(batch)
                if not torch.isfinite(prediction).all():
                    raise RuntimeError("Nonfinite model output")
                arrays[name].append(prediction.cpu().numpy())
            arrays["target"].append(batch["action"].cpu().numpy())
            arrays["valid"].append((~batch["action_is_pad"]).cpu().numpy())
            arrays["state"].append(batch[STATE_KEY].cpu().numpy())
    arrays = {key: np.concatenate(value) for key, value in arrays.items()}
    arrays["episode_ids"] = np.array(dataset.episode_ids)
    assert arrays["valid"][:, 0].all()
    arrays["hold"] = np.broadcast_to(arrays["state"][:, None], arrays["target"].shape)
    models = {model: error_metrics(arrays[model], arrays["target"], arrays["valid"], arrays["episode_ids"]) for model in ("v1", "v2", "hold")}
    np.savez_compressed(temporary / "test_predictions.npz", **{k: v for k, v in arrays.items() if k != "hold"})
    print(json.dumps({"phase": "evaluated", "test_frames": len(dataset), "mean_chunk_mae": {m: models[m]["chunk_mae_mean"] for m in models}}), flush=True)
    # Public CPU inference includes the full raw-image preprocessing path.
    cpu_policy = ACTInference(temporary, device="cpu", expected_fps=30, expected_image_shape=(480, 640, 3), expected_control_mode="servo_counts")
    video = root / base.meta.get_video_file_path(split["test"][0], IMAGE_KEY)
    with av.open(str(video)) as container:
        rgb = next(container.decode(video=0)).to_ndarray(format="rgb24")
    output = cpu_policy.propose({IMAGE_KEY: rgb, STATE_KEY: arrays["state"][0]})
    np.testing.assert_allclose(output, arrays["v2"][0], rtol=1e-3, atol=.15)
    episodes = [json.loads(line) for line in (root / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]
    split_frames = {name: sum(ep["length"] for ep in episodes if ep["episode_index"] in ids) for name, ids in split.items()}
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(destination), "checkpoint_sha256": digest(temporary / "policy.pt"),
        "source_checkpoint": str(args.baseline.resolve()), "source_checkpoint_sha256": baseline_hash,
        "dataset_root": str(root), "dataset_sha256": fingerprint,
        "evaluation_split": "test", "split": split, "split_frames": split_frames,
        "test_episodes": split["test"], "test_frames": len(dataset),
        "best_optimizer_step": best_step, "additional_optimizer_steps": config["steps"],
        "source_optimizer_steps": 5000, "selected_validation": selected_validation,
        "initial_validation": read(run / "initial_evaluation.json"),
        "state_action_names": metadata["state_action_names"], "units": "raw_count",
        "aggregation": "valid-target-weighted per-joint MAE; six-joint arithmetic mean; padded targets excluded",
        "models": models, "public_inference_shape": list(output.shape),
        "physical_grasp_success_rate": None,
        "limitations": ["same-shoe/session episode hold-out", "no physical closed-loop trial", "future measured state labels, not observed controller commands"],
    }
    write(temporary / "evaluation.json", report)
    val_prior = figures(run, temporary, report, arrays)
    markdown(temporary, run, report, val_prior)
    # Report generation occurs in staging; refer to the final export path.
    for filename in ("REPORT.md", "README.md"):
        path = temporary / filename
        path.write_text(path.read_text().replace(str(temporary), str(destination)))
    if digest(args.baseline / "policy.pt") != baseline_hash:
        raise RuntimeError("Baseline checkpoint changed during evaluation")
    write(temporary / "verification.json", {"fresh_cpu_load": True, "finite_public_prediction_shape": list(output.shape),
        "cpu_gpu_prediction_max_abs_difference": float(np.abs(output - arrays["v2"][0]).max()),
        "baseline_unchanged": True, "frozen_dataset_fingerprint_matches_training": True,
        "motion_commands_sent": 0})
    temporary.rename(destination)
    print(json.dumps({"checkpoint": str(destination), "best_step": best_step,
        "models": {m: {k: models[m][k] for k in ("first_action_mae_mean", "chunk_mae_mean")} for m in models}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
