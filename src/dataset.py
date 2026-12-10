"""按切片读取 fastMRI 原始 k 空间、CSM 和复数参考图。"""

from collections.abc import Sequence
from pathlib import Path

import h5py
import torch
from torch.utils.data import Dataset


class FastMRISliceDataset(Dataset):
    """支持一个或多个 HDF5 文件，以及单个、多个或全部切片。"""

    def __init__(
        self,
        files: str | Path | Sequence[str | Path],
        slice_indices: int | Sequence[int] | None = None,
    ) -> None:
        paths = [files] if isinstance(files, (str, Path)) else files
        self.samples: list[tuple[Path, int]] = []
        for filename in paths:
            path = Path(filename)
            with h5py.File(path, "r") as volume:
                shape = volume["kspace"].shape
                if len(shape) != 4 or volume["csm"].shape != shape:
                    raise ValueError(f"{path}: kspace 和 csm 应同为 (S, C, H, W)")
            indices = range(shape[0]) if slice_indices is None else slice_indices
            if isinstance(indices, int):
                indices = [indices]
            for index in indices:
                if not 0 <= index < shape[0]:
                    raise IndexError(f"{path}: 切片 {index} 超出 [0, {shape[0]})")
                self.samples.append((path, index))
        if not self.samples:
            raise ValueError("找不到可用切片")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        path, slice_index = self.samples[index]
        with h5py.File(path, "r") as volume:
            kspace = torch.from_numpy(volume["kspace"][slice_index]).to(torch.complex64)
            csm = torch.from_numpy(volume["csm"][slice_index]).to(torch.complex64)

        # 每个像素沿线圈维单位化。校准无效的位置保持为零。
        csm = torch.where(torch.isfinite(csm), csm, 0)
        coil_norm = torch.linalg.vector_norm(csm, dim=0, keepdim=True)
        denominator = torch.where(coil_norm > 0, coil_norm, 1)
        csm = csm / denominator

        # 复数参考图只做正交 IFFT 和伴随线圈合并，保留原始幅度。
        dims = (-2, -1)
        coil_images = torch.fft.fftshift(
            torch.fft.ifft2(torch.fft.ifftshift(kspace, dim=dims), norm="ortho"),
            dim=dims,
        )
        image = (coil_images * csm.conj()).sum(dim=0)
        return {
            "kspace": kspace,
            "csm": csm,
            "x_raw": torch.stack((image.real, image.imag)),
            "path": path,
            "slice_index": slice_index,
        }
