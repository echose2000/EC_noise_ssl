"""五种目标函数，输入物理算子始终使用该步的输入掩膜。"""

import math

import torch

from .physics import MaskSampler, Scan, build_physics, gaussian_like, seeded_generator

METHODS = ("ssdu", "echo", "robust_ssdu", "echo_noise", "sup")


def complex_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """对复数样本平均 |pred - target|²，实部和虚部的平方先相加。"""
    return (pred - target).square().sum(dim=1).mean()


class ScanObjective:
    def __init__(
        self,
        method: str,
        scan: Scan,
        sampler: MaskSampler,
        *,
        seed: int,
        cg_iters: int,
        split_ratio: float = 0.6,
        r2r_alpha: float = 1.0,
        dynamic_r2r: bool = False,
        echo_warmup_start: int = 0,
        echo_warmup_end: int = 0,
        acs_loss_weight: float | None = None,
    ) -> None:
        if method not in METHODS:
            raise ValueError(f"method 应为 {METHODS}")
        if not 0 < split_ratio < 1:
            raise ValueError("split_ratio 必须介于 0 和 1 之间")
        if not math.isfinite(r2r_alpha) or r2r_alpha <= 0:
            raise ValueError("r2r_alpha 必须为正且有限")
        if echo_warmup_start < 0 or echo_warmup_end < echo_warmup_start:
            raise ValueError("echo_warmup_start/end 必须满足 0 <= start <= end")
        if acs_loss_weight is not None and not (0.0 <= acs_loss_weight <= 1.0):
            raise ValueError("acs_loss_weight 必须介于 0 和 1 之间")
        self.method, self.scan, self.sampler = method, scan, sampler
        self.mixed = method in ("echo", "echo_noise")
        self.corrected = method in ("robust_ssdu", "echo_noise")
        self.cg_iters = cg_iters
        self.split_ratio = split_ratio
        self.r2r_alpha = r2r_alpha
        self.dynamic_r2r = dynamic_r2r
        self.echo_warmup_start = echo_warmup_start
        self.echo_warmup_end = echo_warmup_end
        self.acs_loss_weight = acs_loss_weight
        self.mask_rng = seeded_generator(seed, "training_mask")
        self.r2r_rng = seeded_generator(seed, "recorruption")
        self.warmup_rng = seeded_generator(seed, "echo_warmup")
        self.x_prev = scan.zero_filled.detach()
        self.input_view = self.target_view = scan.y_norm

        if self.corrected and scan.sigma_eff > 0 and not self.dynamic_r2r:
            # 在固定尺度的高斯模型中，y = s + n，z 与 n 独立同分布。
            # u = y + αz，v = y - z/α；交叉协方差 Cov(u, v) = 0，
            # 故两个噪声视图独立，E[v | u, s] = s（逐实、虚分量成立）。
            # 固定预测器时，E|f(u)-v|² = E|f(u)-s|² + 2σ_eff²(1+α⁻²)。
            self.input_view, self.target_view = self._sample_r2r_views()
            if self.mixed:
                # ECHO 校正分支从 u 的零填充启动，后续伪观测沿用同一输入视图。
                # 否则原始 y 经伪观测进入输入，会与监督视图 v 共享噪声。
                self.x_prev = scan.physics.A_adjoint(self.input_view).detach()

    def _sample_r2r_views(self) -> tuple[torch.Tensor, torch.Tensor]:
        scan = self.scan
        z = (
            scan.sigma_eff * gaussian_like(scan.y_norm, self.r2r_rng)
            * scan.mask.to(scan.y_norm.device)
        )
        u = scan.y_norm + self.r2r_alpha * z
        v = scan.y_norm - z / self.r2r_alpha
        return u, v

    def _use_mixed_this_step(self, step: int | None) -> bool:
        if not self.mixed:
            return False
        if self.echo_warmup_end <= 0 or step is None:
            return True
        if step <= self.echo_warmup_start:
            return False
        if step >= self.echo_warmup_end:
            return True
        prob = (step - self.echo_warmup_start) / (self.echo_warmup_end - self.echo_warmup_start)
        return float(torch.rand((), generator=self.warmup_rng).item()) < prob

    def _input_mask(self, *, use_mixed: bool) -> torch.Tensor:
        omega = self.scan.mask
        if use_mixed:
            # 同一采样分布、ACS 和采样总量。排除恰好等于 Ω 的抽样。
            for _ in range(64):
                mask = self.sampler.draw(self.mask_rng)
                if not torch.equal(mask, omega):
                    return mask
            raise RuntimeError("ECHO 未抽到带非空留出集的同加速掩膜")

        outside = self.sampler.sites(omega & ~self.scan.acs).nonzero(as_tuple=True)[0]
        count = max(1, round(len(outside) * (1 - self.split_ratio)))
        chosen = outside[torch.randperm(len(outside), generator=self.mask_rng)[:count]]
        theta = self.sampler.sites(omega).clone()
        theta[chosen] = False
        return self.sampler.expand_sites(theta)

    def loss(
        self,
        model: torch.nn.Module,
        *,
        x_sup: torch.Tensor | None = None,
        step: int | None = None,
    ) -> torch.Tensor:
        scan = self.scan
        if self.method == "sup":
            if x_sup is None:
                raise ValueError("sup 需要复数参考图")
            return complex_mse(model(scan.y_norm, scan.physics), x_sup)

        if self.corrected and scan.sigma_eff > 0 and self.dynamic_r2r:
            input_view, target_view = self._sample_r2r_views()
        else:
            input_view, target_view = self.input_view, self.target_view

        use_mixed = self._use_mixed_this_step(step)
        mask = self._input_mask(use_mixed=use_mixed)
        device = scan.y_norm.device
        theta = (scan.mask & mask).to(device)
        heldout = (scan.mask & ~mask).to(device)
        y_in = input_view * theta
        if use_mixed:
            with torch.no_grad():
                # ECHO §3：用当前权重对完整已采掩膜 Ω 做无梯度前向估计伪观测，
                # 与当步 input_view 严格配对，避免把子掩膜 M_in 的欠采伪影递推回灌。
                was_training = model.training
                model.eval()
                self.x_prev = model(input_view, scan.physics).detach()
                if was_training:
                    model.train()
                # 只在 M_in ∖ Ω 填伪观测，完全保留 Θ 上的实测视图。
                pseudo = scan.full_physics.A(self.x_prev)
                y_in = y_in + pseudo * (mask & ~scan.mask).to(device)

        physics_in = build_physics(scan.physics.coil_maps, mask, cg_iters=self.cg_iters)
        recon = model(y_in, physics_in)

        # 普通分支只监督 Λ。校正分支在 Θ 上做 R2R，并在 Λ 上用
        # 同一目标视图做交叉监督。
        support = (theta | heldout) if self.corrected else heldout
        pred = scan.full_physics.A(recon)
        if self.acs_loss_weight is not None and self.corrected:
            acs_sup = support & scan.acs.to(device)
            outer_sup = support & ~scan.acs.to(device)
            loss_acs = complex_mse(pred[..., acs_sup], target_view[..., acs_sup])
            loss_outer = complex_mse(pred[..., outer_sup], target_view[..., outer_sup])
            return self.acs_loss_weight * loss_acs + (1.0 - self.acs_loss_weight) * loss_outer
        return complex_mse(pred[..., support], target_view[..., support])
