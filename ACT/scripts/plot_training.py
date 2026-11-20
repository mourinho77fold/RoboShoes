"""Plot ACT metrics.jsonl without loading a model or opening hardware."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Training output directory')
    parser.add_argument('--output', type=Path, help='Defaults to RUN/training-curves.png')
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = {}
    for line in (args.run / 'metrics.jsonl').read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            rows[record['step']] = record
    ordered = [rows[step] for step in sorted(rows)]
    if not ordered:
        parser.error('metrics.jsonl contains no training steps')
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for key in ('train_loss', 'l1_loss', 'kld_loss'):
        points = [r for r in ordered if key in r]
        axes[0, 0].plot([r['step'] for r in points], [r[key] for r in points], label=key)
    axes[0, 0].set(title='Training loss', yscale='symlog')
    axes[0, 0].legend()
    validation = [r for r in ordered if 'prior_l1' in r.get('validation', {})]
    axes[0, 1].plot([r['step'] for r in validation],
                    [r['validation']['prior_l1'] for r in validation], 'o-')
    axes[0, 1].set_title('Held-out prior L1')
    for ax, key in ((axes[1, 0], 'grad_norm'), (axes[1, 1], 'step_s')):
        points = [r for r in ordered if key in r]
        ax.plot([r['step'] for r in points], [r[key] for r in points])
        ax.set_title(key if points else key + ' (not logged)')
    for ax in axes.flat:
        ax.set_xlabel('Optimizer step')
    output = args.output or args.run / 'training-curves.png'
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(output)


if __name__ == '__main__':
    main()
