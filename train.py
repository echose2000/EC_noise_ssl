"""单扫描 MoDL 训练入口。"""

import argparse
from pathlib import Path
from time import perf_counter

import torch
import yaml

from src.dataset import FastMRISliceDataset
from src.eval_fixed import evaluate
from src.logger import PROJECT_ROOT, write_result
from src.methods import METHODS, ScanObjective
from src.model import build_model
from src.physics import MaskSampler, prepare_scan

RESULTS_PATH = PROJECT_ROOT / "results.tsv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="低 SNR 多线圈 MRI 单扫描重建")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/smoke_cpu.yaml")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data-file", type=Path)
    source.add_argument("--data-dir", type=Path)
    parser.add_argument("--slice-index", type=int)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--acceleration", type=float)
    parser.add_argument("--sigma", type=float)
    parser.add_argument("--r2r-alpha", type=float)
    parser.add_argument("--dynamic-r2r", action="store_true", default=None)
    parser.add_argument("--echo-warmup-start", type=int)
    parser.add_argument("--echo-warmup-end", type=int)
    parser.add_argument("--acs-loss-weight", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--device")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--note")
    parser.add_argument("--status")
    return parser.parse_args()


def data_paths(config: dict, args: argparse.Namespace) -> list[Path]:
    if args.data_file is not None:
        return [args.data_file]
    if args.data_dir is None and config.get("data_file"):
        return [Path(config["data_file"])]
    directory = args.data_dir or config.get("data_dir")
    if directory is None:
        raise ValueError("请用 --data-file 或 --data-dir 指定带 CSM 的 fastMRI 数据")
    root = Path(directory)
    paths = sorted((*root.glob("*.h5"), *root.glob("*.hdf5")))
    if not paths:
        raise FileNotFoundError(f"{root} 中找不到 .h5 或 .hdf5")
    return paths


def run_scan(path: Path, config: dict, output_dir: Path) -> dict:
    start = perf_counter()
    seed, steps = int(config["seed"]), int(config["steps"])
    method = config["method"]
    device = torch.device(config["device"])
    cg_iters = int(config.get("cg_iters", 25))
    if steps < 1 or cg_iters < 1:
        raise ValueError("steps 和 cg_iters 必须为正整数")

    torch.manual_seed(seed)
    dataset = FastMRISliceDataset(path, slice_indices=config.get("slice_index"))
    sample = dataset[len(dataset) // 2]
    acceleration, sigma = float(config["acceleration"]), float(config["sigma"])
    sampler = MaskSampler(
        sample["kspace"].shape[-2:], config["mask_type"], acceleration, config["center_fraction"],
    )
    scan, x_eval = prepare_scan(
        sample, sampler, sigma=sigma, seed=seed, device=device, cg_iters=cg_iters,
    )
    model = build_model(config, device)
    objective = ScanObjective(
        method, scan, sampler, seed=seed, cg_iters=cg_iters,
        split_ratio=config.get("split_ratio", 0.6),
        r2r_alpha=config.get("r2r_alpha", 1.0),
        dynamic_r2r=bool(config.get("dynamic_r2r", False)),
        echo_warmup_start=int(config.get("echo_warmup_start", 0)),
        echo_warmup_end=int(config.get("echo_warmup_end", 0)),
        acs_loss_weight=config.get("acs_loss_weight"),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    grad_clip = float(config.get("grad_clip", 1.0))
    print(f"{path.name} slice={sample['slice_index']} {method} R={acceleration:g} "
          f"sigma={sigma:g} device={device}", flush=True)

    model.train()
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        # 参考图只传给独立的全监督上限。
        loss = (
            objective.loss(model, x_sup=x_eval, step=step)
            if method == "sup"
            else objective.loss(model, step=step)
        )
        if not loss.isfinite().item():
            raise FloatingPointError(f"第 {step} 步损失非有限")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step == steps or step % 100 == 0:
            print(f"  step {step}/{steps} loss={loss.item():.6g}", flush=True)

    # 所有方法统一用完整的已采带噪 Ω 测量推理。
    model.eval()
    with torch.no_grad():
        recon = model(scan.y_norm, scan.physics)
    crop_size = int(config.get("crop_size", 320))
    metrics = evaluate(
        recon, scan.zero_filled, x_eval, sample["kspace"] / scan.scale,
        scan.full_physics, scan.mask, scan.acs, crop_size=crop_size,
    )
    write_result(
        RESULTS_PATH, output_dir,
        {
            "method": method, "acceleration": acceleration, "sigma": sigma,
            "slice_id": f"{path.name}:{sample['slice_index']}", "steps": steps,
            "wall_sec": perf_counter() - start, "status": config["status"],
            "notes": config["note"], "data_file": str(path.resolve()),
            "slice_index": sample["slice_index"], "scale": scan.scale,
            "sigma_eff": scan.sigma_eff, "seed": seed, "device": str(device),
            "mask_type": config["mask_type"], "center_fraction": config["center_fraction"],
            "actual_acceleration": scan.mask.numel() / scan.mask.sum().item(),
        },
        metrics, recon=recon, zero_filled=scan.zero_filled, x_eval=x_eval, crop_size=crop_size,
    )
    # 附加未采样复数 k 空间幅值比 r 与余弦相关 rho 诊断（不修改锁死的 eval_fixed.py）。
    with torch.no_grad():
        from deepinv.physics import MultiCoilMRI
        k_pred = scan.full_physics.A(recon)
        k_ref_ri = MultiCoilMRI.from_torch_complex(
            sample["kspace"].unsqueeze(0).to(device) / scan.scale
        )
        unacq = (~scan.mask).to(device)
        kp_u = k_pred[..., unacq]
        kr_u = k_ref_ri[..., unacq]
        norm_p = kp_u.square().sum().sqrt().item()
        norm_r = kr_u.square().sum().sqrt().item()
        r_ratio = norm_p / max(norm_r, 1e-12)
        rho_cos = (kp_u * kr_u).sum().item() / max(norm_p * norm_r, 1e-12)
    print(f"  unacq_periph_nrmse={metrics['unacq_periph_nrmse']:.6f} "
          f"edge_ratio={metrics['edge_ratio']:.6f} "
          f"r={r_ratio:.4f} rho={rho_cos:.4f} | {output_dir}", flush=True)
    return metrics


def main() -> None:
    args = parse_args()
    with args.config.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    for key in (
        "slice_index", "method", "acceleration", "sigma", "r2r_alpha",
        "dynamic_r2r", "echo_warmup_start", "echo_warmup_end", "acs_loss_weight",
        "seed", "steps", "device", "note", "status",
    ):
        value = getattr(args, key)
        if value is not None:
            config[key] = value

    paths = data_paths(config, args)
    if torch.device(config["device"]).type == "cpu":
        torch.set_num_threads(int(config.get("cpu_threads", 4)))
    output = args.output_dir or Path(config["output_dir"]) / config["method"]
    for path in paths:
        output_dir = output if len(paths) == 1 else output / path.name
        run_scan(path, config, output_dir)


if __name__ == "__main__":
    main()
