# 标准 FNO2d · U6G Task 3(a)

![标准 FNO2d 的预测流程与 Fourier 层](workflow.png)

## 模型

完整的 `fno2d.model.StandardFNO2d` 接收 `[N, 3, H, W]` 的 TX、Height 和目标配置 Beam。U6G 数据接口在 `256 × 256` 网格提供这三张图。预测为 `[N, 1, 256, 256]` 的归一化 Radio Map，乘 300 再减 300 可还原 dB。

| 操作 | 实现 |
|---|---|
| 坐标拼接和升维 | 参考实现生成两个 `[0, 1]` 坐标通道，逐像素 `Linear(5, 32)` |
| 零填充 | 两个空间轴的末端各补 9 像素，工作尺寸为 `32 × 265 × 265` |
| 四层 Fourier 算子 | `rFFT2` 后保留两块 `12 × 12` 模态窗，各自用复权重混合通道，再做 `irFFT2`。与同层并行的 `1 × 1` 卷积相加，前 3 层应用 GELU |
| 裁剪与投影 | 裁回 `256 × 256`，再按 `32 → 128 → 1` 投影，中间使用 GELU |

[参考模型与谱卷积](reference/fno2d.py)和[相对 L2 损失](reference/lp_loss.py)来自本地克隆的固定提交，保留 [MIT 许可](reference/LICENSE)。适配器修改输入升维和张量排布，Fourier 层由所引用的模型类执行。[克隆源代码](https://github.com/li-Pingan/fourier-neural-operator/tree/f01cf052de7899c642ba738b8a322bdd488d9d38)

## 数据和评估

沿用 [Task 3(a) 复现代码](../task3a/README.md)。Train、Dev、Test 分别使用 68、9、21 个配置，共用 800 个场景，对应 54,400、7,200、16,800 张 Radio Map。输入由现有 `QueryLoader` 统一构造。目标图的有效像素用于计算监督相对 L2 和评估指标。

## 输入消融

各组共用 Train、Dev、Test、全局批 128、训练步数、Dev 选模规则和指标。训练和评估从 U6G 数据接口提取该组所需的地图，`fc0` 的输入维度按实际通道数配置。

| 组别 | `--ablation` | 升维层输入 | `fc0` |
|---|---|---|---|
| 完整输入 | `full` | TX、Height、Beam、x、y | 5 → 32 |
| w/o Height | `no-height` | TX、Beam、x、y | 4 → 32 |
| w/o TX | `no-tx` | Height、Beam、x、y | 4 → 32 |
| w/o Grid | `no-grid` | TX、Height、Beam | 3 → 32 |

每组分别训练和选权重，并使用独立的训练和 Test 输出目录。评估自动采用检查点中记录的消融组别与通道布局。

Task 3(a) 中 TX 固定在像素 (127, 127)，同一发射配置的 Beam 在各场景间共享。因此 w/o Height 对同一配置的各场景收到相同输入。w/o TX 衡量固定 TX 协议下显式发射点图的贡献，w/o Grid 衡量显式坐标通道的贡献。

## 运行

在 FOMradio 根目录执行。归档实验使用 Python 3.10、PyTorch 2.5.1 和 NumPy。请按设备安装支持 CUDA 或 ROCm 的 PyTorch。下面的 Bash 命令按四组分别训练和评估。

```bash
set -e
DATASET=/path/to/MultiConfigRadiomap/raw/Dataset
OUT="$PWD/fno2d_runs"

python task3a/prepare.py --dataset "$DATASET" --out "$OUT/manifests" --masks "$OUT/los_masks.npz"

for arm in full no-height no-tx no-grid; do
  python -m fno2d.train --dataset "$DATASET" --manifest "$OUT/manifests/train.json" \
    --out "$OUT/train/$arm" --device cuda:0 --seed 42 --micro-batch 64 \
    --stop 5000 --ablation "$arm"

  python task3a/evaluate.py --dataset "$DATASET" --manifest "$OUT/manifests/test.json" \
    --masks "$OUT/los_masks.npz" --run "$OUT/train/$arm" --out "$OUT/test/$arm" \
    --device cuda:0 --batch 32 --save-examples --structure
done
```

归档训练的全局批为 128，由两个 64 张图的微批累计梯度，共 5,000 次更新，前 500 步预热。显存不足时，可将 `--micro-batch` 调小为 128 的正因数，保留全局批 128。训练自动读取与 `train.json` 同目录的 `dev.json`，按完整 Dev 的相对 L2 选权重，并记录 dB MAE。每 250 步和指定终点保存。续训使用同一输出目录与相同参数，提高 `--stop`。

Test 读取选中权重，每张图通过一次 FNO 前向预测，输出逐图与逐配置的 MAE、RMSE 和 LoS/NLoS 指标。`--structure` 额外统计亮带、强阴影和功率跳变。`--save-examples` 保存固定的 51 个配置样例。
