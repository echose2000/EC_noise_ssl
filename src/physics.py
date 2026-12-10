"""生成固定单扫描观测和与各输入掩膜匹配的 MRI 算子。"""

from dataclasses import dataclass
from hashlib import blake2b
from math import isfinite

import torch
from deepinv.physics import MultiCoilMRI

MASK_TYPES = ("1d_gaussian", "1d_random", "2d_gaussian", "2d_random")


def seeded_generator(seed: int, *keys: str) -> torch.Generator:
    payload = "\0".join((str(seed), *keys)).encode("utf-8")
    digest = blake2b(payload, digest_size=8).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest, "little"))


class MaskSampler:
    """先保留 ACS，再无放回抽样，固定采样总量。所有掩膜在 CPU 生成。"""

    def __init__(
        self,
        shape: tuple[int, int],
        mask_type: str,
        acceleration: float,
        center_fraction: float,
    ) -> None:
        if mask_type not in MASK_TYPES:
            raise ValueError(f"mask_type 应为 {MASK_TYPES}")
        if not isfinite(acceleration) or acceleration <= 1:
            raise ValueError("acceleration 必须大于 1")
        if not 0 < center_fraction < 1:
            raise ValueError("center_fraction 必须介于 0 和 1 之间")

        height, width = self.shape = shape
        self.is_1d = mask_type.startswith("1d_")
        self.site_shape = (width,) if self.is_1d else shape
        acs_sites = torch.zeros(self.site_shape, dtype=torch.bool)
        # 以 fftshift 后的 DC 索引（n // 2）为中心。
        acs_w = max(1, round(width * center_fraction))
        acs_h = max(1, round(height * center_fraction))
        left, top = width // 2 - acs_w // 2, height // 2 - acs_h // 2
        if self.is_1d:
            acs_sites[left : left + acs_w] = True
        else:
            acs_sites[top : top + acs_h, left : left + acs_w] = True
        self.acs_sites = acs_sites.flatten()
        self.acs = self.expand_sites(self.acs_sites)

        count = acs_sites.numel()
        total = round(count / acceleration)
        self.outer_count = total - int(self.acs_sites.sum())
        if self.outer_count < 1 or total >= count:
            raise ValueError("该加速倍数和 ACS 尺寸须允许至少一个外周采样点及一个未采样点")
        self.available = (~self.acs_sites).nonzero(as_tuple=True)[0]
        self.weights = torch.ones(len(self.available))
        if mask_type.endswith("_gaussian"):
            x = (torch.arange(width) - width // 2) / max(1, width / 2)
            if self.is_1d:
                radius_sq = x.square()
            else:
                y = (torch.arange(height) - height // 2) / max(1, height / 2)
                radius_sq = y[:, None].square() + x[None, :].square()
            self.weights = torch.exp(-radius_sq.flatten()[self.available] / (2 * 0.45**2))

    def expand_sites(self, sites: torch.Tensor) -> torch.Tensor:
        return sites.reshape(self.site_shape).expand(self.shape)

    def sites(self, mask: torch.Tensor) -> torch.Tensor:
        return mask[0] if self.is_1d else mask.flatten()

    def draw(self, rng: torch.Generator) -> torch.Tensor:
        choice = torch.multinomial(self.weights, self.outer_count, generator=rng)
        mask = self.acs_sites.clone()
        mask[self.available[choice]] = True
        return self.expand_sites(mask)


@dataclass(frozen=True)
class Scan:
    y_norm: torch.Tensor
    scale: float
    sigma_eff: float
    mask: torch.Tensor
    acs: torch.Tensor
    physics: MultiCoilMRI
    full_physics: MultiCoilMRI
    zero_filled: torch.Tensor


def build_physics(csm: torch.Tensor, mask: torch.Tensor, *, cg_iters: int) -> MultiCoilMRI:
    return MultiCoilMRI(
        mask=mask.to(device=csm.device, dtype=csm.real.dtype),
        coil_maps=csm,
        img_size=csm.shape[-2:],
        device=csm.device,
        max_iter=cg_iters,
        implicit_backward_solver=cg_iters >= 20,
    )


def gaussian_like(y: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    """实部和虚部各独立采样 N(0, 1)，由 CPU RNG 决定。"""
    return torch.randn(y.shape, generator=rng, dtype=y.dtype, device="cpu").to(y.device)


@torch.no_grad()
def prepare_scan(
    sample: dict,
    sampler: MaskSampler,
    *,
    sigma: float,
    seed: int,
    device: torch.device,
    cg_iters: int,
) -> tuple[Scan, torch.Tensor]:
    """返回观测及外部评估参考 x_eval。sigma_eff 是归一化后每个实分量的标准差。"""
    if not isfinite(sigma) or sigma < 0:
        raise ValueError("sigma 必须为非负有限数")
    mask = sampler.draw(seeded_generator(seed, "acquisition_mask"))
    csm = sample["csm"].to(device)
    physics = build_physics(csm, mask, cg_iters=cg_iters)
    full_physics = build_physics(csm, torch.ones_like(mask), cg_iters=cg_iters)

    # 直接抽取原始线圈数据。参考图只在最后使用同一个观测尺度。
    acquired = torch.where(mask, sample["kspace"], 0).to(device)
    y_clean = MultiCoilMRI.from_torch_complex(acquired.unsqueeze(0))
    noise_rng = seeded_generator(
        seed, "measurement_noise", sample["path"].name, str(sample["slice_index"])
    )
    y_noisy = y_clean
    sigma_raw = 0.0
    if sigma:
        zf_clean = physics.A_adjoint(y_clean)
        sigma_raw = sigma * torch.linalg.vector_norm(zf_clean, dim=1).amax().item()
        y_noisy = y_clean + sigma_raw * gaussian_like(y_clean, noise_rng) * mask.to(device)

    zf = physics.A_adjoint(y_noisy)
    scale = torch.linalg.vector_norm(zf, dim=1).amax().item()
    if not isfinite(scale) or scale <= 0:
        raise ValueError("已采带噪数据的伴随重建峰值必须为正且有限")
    scan = Scan(
        y_noisy / scale, scale, sigma_raw / scale,
        mask, sampler.acs, physics, full_physics, zf / scale,
    )
    return scan, sample["x_raw"].unsqueeze(0).to(device) / scale
