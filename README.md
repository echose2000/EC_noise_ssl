# EC_noise_ssl

用同一张多线圈 MRI 切片比较 SSDU、ECHO、Robust SSDU 和 ECHO + 噪声校正。四组共用 MoDL、固定采集掩膜和确定性复高斯噪声。可另跑 `sup` 获取该切片的全监督参考。

| 路径 | 用途 |
| --- | --- |
| `src/dataset.py`、`src/physics.py` | 读取 fastMRI 切片和 CSM，模拟固定采集并计算观测尺度 |
| `src/model.py`、`src/methods.py` | MoDL HQS、2×2 自监督消融和全监督对照 |
| `src/eval_fixed.py`、`src/logger.py` | 固定评估、零填充基线和实验记录 |
| `train.py`、`configs/` | 单扫描训练入口与 CPU/GPU 配置 |

## 本地 CPU

在项目根目录运行。默认用本地示例文件第 18 号切片，从 0 开始计数。

```powershell
& 'E:/anaconda/envs/ssl_mri/python.exe' train.py --config configs/smoke_cpu.yaml
```

## GPU 服务器

使用 deepinv 0.5.0，替换下面的文件路径。HDF5 的 `kspace` 和 `csm` 均为 `(切片, 线圈, 高, 宽)`。CSM 应来自本次保留的 ACS 或独立校准。默认 1D 掩膜沿宽度抽取整列，SSDU 也按列划分。省略 `--slice-index` 会选中间切片。用 `--data-dir` 可以逐文件独立运行，每个文件各写一条记录和一组图。

```bash
for method in ssdu echo robust_ssdu echo_noise; do
  python train.py --config configs/exp_r6_low_snr.yaml \
    --data-file /data/file1000108.h5 --slice-index 18 \
    --method "$method" --output-dir "outputs/r6/s18/$method"
done
```

## 观测与评分

`sigma` 乘以已采无噪零填充幅度峰值，得到加噪前每个实、虚分量的噪声标准差。训练尺度为已采带噪数据的伴随重建幅度峰值。观测、评估参考和噪声标准差使用这个尺度。

噪声校正方法使用一对高斯再污染视图。ECHO 校正的伪观测从输入视图的零填充开始递推，留出实测点和交集实测点使用配对目标视图做平方损失。高斯独立性推导采用固定尺度及固定预测器，带噪尺度和同扫描拟合仍可能影响统计独立性。四组在最终推理时统一输入完整已采带噪观测。

`results.tsv` 每次扫描追加一行。输出目录保存含 ZF 基线的 `summary.json` 与 `comparison.png`。按 [program.md](program.md) 比较 `unacq_periph_nrmse` 和 `edge_ratio`，把人工判定通过 `--status` 和 `--note` 写入实验记录。
