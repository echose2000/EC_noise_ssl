"""保存单次扫描的记录和对比图。"""

import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .eval_fixed import METRIC_NAMES, cropped_magnitude

COLUMNS = (
    "timestamp", "git_commit", "method", "acceleration", "sigma", "slice_id", "steps",
    *METRIC_NAMES, "wall_sec", "status", "notes",
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
            capture_output=True, text=True, check=False,
        )
    except FileNotFoundError:
        return "unknown"
    return result.stdout.strip() if result.returncode == 0 else "unborn"


def _json_values(values: dict) -> dict:
    # JSON 使用 null 表示未定义或无穷值，TSV 保留指标原值。
    return {
        key: _json_values(value) if isinstance(value, dict) else (
            None if isinstance(value, float) and not math.isfinite(value) else value
        )
        for key, value in values.items()
    }


def _save_comparison(output_dir: Path, recon, zero_filled, x_eval, crop_size: int) -> None:
    zf, pred, target = [
        cropped_magnitude(image.detach(), crop_size).cpu().numpy()
        for image in (zero_filled, recon, x_eval)
    ]
    vmax = float(target.max())
    fig, axes = plt.subplots(1, 4, figsize=(12, 3), layout="constrained")
    try:
        for ax, title, image in zip(axes, ("ZF", "Recon", "Target", "Error"),
                                    (zf, pred, target, abs(pred - target))):
            cmap = "magma" if title == "Error" else "gray"
            ax.imshow(image, cmap=cmap, vmin=0, vmax=vmax)
            ax.set_title(title)
            ax.axis("off")
        fig.savefig(output_dir / "comparison.png", dpi=150)
    finally:
        plt.close(fig)


def write_result(
    results_path: Path,
    output_dir: Path,
    metadata: dict,
    metrics: dict,
    *,
    recon,
    zero_filled,
    x_eval,
    crop_size: int,
) -> None:
    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        **metadata,
        **metrics,
    }
    if results_path.exists() and results_path.stat().st_size:
        with results_path.open("r", encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream, delimiter="\t"))
        if tuple(header) != COLUMNS:
            raise ValueError(f"results.tsv 表头与实验协议不匹配: {results_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    _save_comparison(output_dir, recon, zero_filled, x_eval, crop_size)
    (output_dir / "summary.json").write_text(
        json.dumps(_json_values(summary), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with results_path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        if stream.tell() == 0:
            writer.writerow(COLUMNS)
        writer.writerow([summary[key] for key in COLUMNS])
