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
    elif name == "unet":
        denoiser = dinv.models.UNet(in_channels=2, out_channels=2, scales=3)
    else:
        raise ValueError("denoiser 应为 dncnn 或 unet")

    num_iter = int(config.get("num_iter", 3))
    if num_iter < 1:
        raise ValueError("num_iter 必须为正整数")
    return dinv.unfolded.unfolded_builder(
        "HQS",
        params_algo={
            "stepsize": [10.0] * num_iter,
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
