"""锁死的评估协议。项目立项跑通后，本文件不再修改。

复数 k 空间以原始全采线圈数据除以采集尺度为参考，重建端用全采算子。
图像以复数参考的幅度为准，使用中心裁剪和参考图峰值作为 PSNR/SSIM
的动态范围。SSIM 用有效区域的 11×11 高斯窗（σ=1.5），锐度用有效
区域的平均 Sobel 梯度幅度。零填充与重建完全共用同一套评分。
"""

import torch
import torch.nn.functional as F

METRIC_NAMES = ("unacq_periph_nrmse", "unacq_all_nrmse", "psnr", "ssim", "edge_ratio")


def cropped_magnitude(image: torch.Tensor, size: int = 320) -> torch.Tensor:
    """取 (1, 2, H, W) 复数图的中心幅度，尺寸不足时保留可用范围。"""
    if size < 1:
        raise ValueError("crop_size 必须为正整数")
    height, width = image.shape[-2:]
    crop_h, crop_w = min(height, size), min(width, size)
    top, left = (height - crop_h) // 2, (width - crop_w) // 2
    crop = image[0, :, top : top + crop_h, left : left + crop_w]
    return torch.linalg.vector_norm(crop, dim=0)


def _nrmse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    pred, target = pred[..., mask], target[..., mask]
    return (torch.linalg.vector_norm(pred - target) / torch.linalg.vector_norm(target)).item()


def _ssim(pred: torch.Tensor, target: torch.Tensor, peak: torch.Tensor) -> float:
    size = min(11, *pred.shape)
    size -= 1 - size % 2
    coords = torch.arange(size, device=pred.device, dtype=pred.dtype) - size // 2
    gaussian = (-coords.square() / (2 * 1.5**2)).exp()
    gaussian = gaussian / gaussian.sum()
    window = torch.outer(gaussian, gaussian)[None, None]
    inputs = torch.stack((pred, target, pred.square(), target.square(), pred * target))
    mu_p, mu_t, mean_pp, mean_tt, mean_pt = F.conv2d(inputs[:, None], window)[:, 0]
    var_p = (mean_pp - mu_p.square()).clamp_min(0)
    var_t = (mean_tt - mu_t.square()).clamp_min(0)
    cov = mean_pt - mu_p * mu_t
    c1, c2 = (peak * 0.01).square(), (peak * 0.03).square()
    score = ((2 * mu_p * mu_t + c1) * (2 * cov + c2)) / (
        (mu_p.square() + mu_t.square() + c1) * (var_p + var_t + c2)
    )
    return score.mean().item()


def _sharpness(image: torch.Tensor) -> torch.Tensor:
    kernel_x = image.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    kernels = torch.stack((kernel_x, kernel_x.T))[:, None]
    image = image[None, None]
    if min(image.shape[-2:]) < 3:
        image = F.pad(image, (1, 1, 1, 1), mode="replicate")
    gradients = F.conv2d(image, kernels)
    return torch.linalg.vector_norm(gradients, dim=1).mean()


@torch.no_grad()
def evaluate(
    recon: torch.Tensor,
    zero_filled: torch.Tensor,
    x_eval: torch.Tensor,
    kspace_eval: torch.Tensor,
    full_physics,
    mask: torch.Tensor,
    acs: torch.Tensor,
    *,
    crop_size: int = 320,
) -> dict:
    """对单次扫描评分。kspace_eval 为 (C, H, W) 复数值。"""
    target = cropped_magnitude(x_eval, crop_size)
    peak = target.amax()
    target_edge = _sharpness(target)
    unacq = (~mask).to(recon.device)
    periph = unacq & ~acs.to(recon.device)
    kspace_eval = kspace_eval.to(recon.device)

    def score(image: torch.Tensor) -> dict[str, float]:
        pred = cropped_magnitude(image, crop_size)
        pred_kspace = full_physics.to_torch_complex(full_physics.A(image))[0]
        error = (pred - target).square().mean()
        return {
            "unacq_periph_nrmse": _nrmse(pred_kspace, kspace_eval, periph),
            "unacq_all_nrmse": _nrmse(pred_kspace, kspace_eval, unacq),
            "psnr": (10 * torch.log10(peak.square() / error)).item(),
            "ssim": _ssim(pred, target, peak),
            "edge_ratio": (_sharpness(pred) / target_edge).item(),
        }

    return {**score(recon), "zero_filled": score(zero_filled)}
