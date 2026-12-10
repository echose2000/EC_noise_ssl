"""基于 deepinv HQS 实现 MoDL，每级先去噪，再做数据一致性。"""

import deepinv as dinv
import torch


def build_model(config: dict, device: torch.device) -> torch.nn.Module:
    name = config.get("denoiser", "dncnn").lower()
    if name == "dncnn":
        depth = int(config.get("dncnn_depth", 5))
        if depth < 2:
            raise ValueError("dncnn_depth 必须至少为 2")
        denoiser = dinv.models.DnCNN(
            in_channels=2, out_channels=2, depth=depth,
            nf=int(config.get("dncnn_channels", 64)), pretrained=None,
        )
        # 残差去噪器末层零初始化：第 0 步为恒等映射，直接从正则化 SENSE/零填充起步，
        # 避免随机卷积噪声污染初始重建及 ECHO 早期伪观测。
        torch.nn.init.zeros_(denoiser.out_conv.weight)
        torch.nn.init.zeros_(denoiser.out_conv.bias)
    elif name == "unet":
        denoiser = dinv.models.UNet(in_channels=2, out_channels=2, scales=3)
    else:
        raise ValueError("denoiser 应为 dncnn 或 unet")

    num_iter = int(config.get("num_iter", 3))
    if num_iter < 1:
        raise ValueError("num_iter 必须为正整数")
    dc_stepsize = float(config.get("dc_stepsize", 1.0))
    if dc_stepsize <= 0:
        raise ValueError("dc_stepsize 必须为正数")
    return dinv.unfolded.unfolded_builder(
        "HQS",
        params_algo={
            "stepsize": [dc_stepsize] * num_iter,
            "g_param": [0.01] * num_iter,
            "lambda": [1.0] * num_iter,
        },
        # HQS 的 CG 近端要求正步长。固定为相同值以控制消融实验变量。
        trainable_params=[],
        data_fidelity=dinv.optim.data_fidelity.L2(),
        prior=dinv.optim.prior.PnP(denoiser=denoiser),
        max_iter=num_iter,
        g_first=True,
    ).to(device)
