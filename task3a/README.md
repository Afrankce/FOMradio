# U6G Task 3(a) 实验复现

该目录包含六组训练实现、Dev 选权重后的 Test 评估、LoS/NLoS 与边界统计，以及报告的放大图册。数据和模型权重按独立归档管理。路径示例从仓库根目录运行，使用 Linux shell。

标准 FNO2d 的直接监督基线入口见 [fno2d](../fno2d/README.md)。评估脚本会按检查点中的模型标识选择一次前向预测。

## 环境与数据

归档训练使用 Python 3.10、PyTorch 2.5.1 和适配设备的 CUDA 或 ROCm 构建。安装对应的 PyTorch 后，运行下列命令。

```bash
python -m pip install -r task3a/requirements.txt
export PYTHONPATH="$PWD/task3a:$PWD/task3a/vendor"
export DATASET=/path/to/MultiConfigRadiomap/raw/Dataset
export OUT="$PWD/task3a_runs"
python task3a/prepare.py --dataset "$DATASET" --out "$OUT/manifests" --masks "$OUT/los_masks.npz"
```

原始数据目录含 `height_maps/`、`beam_maps/` 和 `radiomaps/`。数据来源为 [U6G XL-MIMO Multi-Config Radiomap](https://arxiv.org/abs/2603.06401v1)。`prepare.py` 根据 `task3a.py` 的配置表和本地数据生成下表中的清单。

| 划分 | 配置数 | 场景数 | 查询数 | 清单 SHA-256 前缀 |
|---|---:|---:|---:|---|
| Train | 68 | 800 | 54,400 | `48f5b70a3fc0` |
| Dev | 9 | 800 | 7,200 | `9778bcf307ab` |
| Test | 21 | 800 | 16,800 | `7803eabbdef4` |

场景编号按数字排序，按配置组织查询。三个划分使用同一批场景。Test 包含 6.7 GHz 的 8×8 八个角度、16×16 十二个角度和 16×32 零度配置。各配置的频率、角度和阵列形状见 [配置表实现](task3a.py)。

## 训练

窗口上的条件为 Tx、归一化高度和目标 Beam Map，AP 与 B 的兼容通道补零。设源场为 $Z$，归一化监督为 $\widetilde{Y}$，训练路径为 $X_t=(1-t)Z+t\widetilde{Y}$，以 $\widetilde{Y}-Z$ 为速度标签。AP、B 和两组 OT 使用零均值、单位边际方差的等权多尺度 Matérn 场，长度为 2、8、32 像素。AP 在 Fourier 卷积的保留模态上使用幅相门控。B 关闭门控并保留 Fourier 主干。

| 目录名 | 训练入口 | 选择参数 | Dev 选中步 |
|---|---|---|---:|
| `ap_independent` | `train_reference.py` | `--variant AP --pairing independent` | 5,000 |
| `b_independent` | `train_reference.py` | `--variant B --pairing independent` | 5,000 |
| `ap_ot` | `train_reference.py` | `--variant AP --pairing ot` | 5,000 |
| `ap_gradient_ot` | `train_gradient_ot.py` | `--variant AP --pairing ot --ot-gradient-weight 1` | 5,000 |
| `ap_beam` | `train_source_controls.py` | `--variant AP --source beam --pairing independent` | 4,000 |
| `radioflow_lite` | `train_source_controls.py` | `--variant radioflow --source white --pairing independent` | 5,000 |

原 AP、B、像素 OT 和梯度 OT 的归档训练使用两卡，两个源场系统对照使用单卡。所有组完成 5,000 个成功更新，全局批为 128，微批为 8。

```bash
torchrun --standalone --nproc_per_node=2 task3a/train_reference.py \
  --dataset "$DATASET" --manifest "$OUT/manifests/train.json" \
  --out "$OUT/runs/ap_independent" --stop 5000 --seed 42 --micro-batch 8 --cpu-inputs \
  --variant AP --pairing independent

torchrun --standalone --nproc_per_node=2 task3a/train_gradient_ot.py \
  --dataset "$DATASET" --manifest "$OUT/manifests/train.json" \
  --out "$OUT/runs/ap_gradient_ot" --stop 5000 --seed 42 --micro-batch 8 --cpu-inputs \
  --variant AP --pairing ot --ot-gradient-weight 1

torchrun --standalone --nproc_per_node=1 task3a/train_source_controls.py \
  --dataset "$DATASET" --manifest "$OUT/manifests/train.json" \
  --out "$OUT/runs/ap_beam" --stop 5000 --seed 42 --micro-batch 8 --cpu-inputs \
  --variant AP --source beam --pairing independent

torchrun --standalone --nproc_per_node=1 task3a/train_source_controls.py \
  --dataset "$DATASET" --manifest "$OUT/manifests/train.json" \
  --out "$OUT/runs/radioflow_lite" --stop 5000 --seed 42 --micro-batch 8 --cpu-inputs \
  --variant radioflow --source white --pairing independent \
  --radioflow-root "$PWD/task3a/vendor/RadioFlow"
```

**配对与源场。** [`ot_pair.py`](ot_pair.py) 在全局批内用精确 OT 将 $Z_i$ 配给固定的 $\widetilde{Y}_j$。像素代价为有效位置上平方差之和。梯度代价比较两端有效的水平和垂直差分，以有效像素数和边数的比值缩放，权重为 1。两组 OT 的 Dev 选择都采用像素配对。AP + Beam 以目标 Beam 通道为确定性初始场，同时保留该条件通道。RadioFlow-Lite 使用空间注意力 U-Net、独立高斯白噪声和掩码速度 MSE，保存 EMA 权重用于 Dev 和 Test。

RadioFlow-Lite 依赖的四个上游文件来自 [RadioFlow](https://github.com/Hxxxz0/RadioFlow/tree/8944e3160f6a7a85b5451ae58e337186a4d98771)，并保留其 [MIT 许可证](vendor/RadioFlow/LICENSE)。

## Test、结构统计与图册

Test 读取训练目录的 `selected_checkpoint.json`，从所选源场以 8 步 Euler 生成预测。QueryLoader 只读取推理条件，监督在预测后用于评分。LoS/NLoS 沿用 [RadioLSR](https://arxiv.org/abs/2609.11255v1) 式（17）–（18），对发射端到原生接收点的直射线取 512 个内部点。平均正遮挡深度的阈值为 $10^{-6}$ m。全图在 256 网格评分，原生区域评分将预测的 $2\times2$ 工作像素平均后与 $128\times128$ 标签比较。汇总为逐图误差的算术均值。

可将四个 Matérn 组的初始场冻结为同一文件，避免不同 GPU 的随机生成内核带来的逐图差异。该文件约 4.2 GiB。

```bash
python task3a/prepare_fields.py --manifest "$OUT/manifests/test.json" --out "$OUT/matern_fields.npy"
python task3a/evaluate.py --dataset "$DATASET" --manifest "$OUT/manifests/test.json" \
  --masks "$OUT/los_masks.npz" --run "$OUT/runs/ap_gradient_ot" --out "$OUT/eval/ap_gradient_ot" \
  --initial-fields "$OUT/matern_fields.npy" --save-examples --structure
```

每组使用对应的 `--run` 与 `--out` 目录名重跑评估。只在原 AP、B、像素 OT 和梯度 OT 使用 `--initial-fields`。`--structure` 输出亮带、强阴影和陡边指标。`boundary_statistics.py` 读取同一份 Test 清单和 LoS 掩码，可复算遮挡、建筑距离、Beam 与 GT 的定位统计。

```bash
python task3a/boundary_statistics.py --dataset "$DATASET" --manifest "$OUT/manifests/test.json" \
  --masks "$OUT/los_masks.npz" --out "$OUT/boundary_statistics.json"
python task3a/report/atlas.py --dataset "$DATASET" --manifest "$OUT/manifests/test.json" \
  --masks "$OUT/los_masks.npz" --evaluations "$OUT/eval" --out "$OUT/atlas.pdf"
(cd task3a/report && tectonic --outdir "$OUT" report.tex)
python task3a/report/assemble.py --body "$OUT/report.pdf" --atlas "$OUT/atlas.pdf" \
  --out "$OUT/U6G_Task3a_Integrated_Report_Full_Scenes.pdf"
```

图册保持 11 个场景、51 个配置样例的旧版次序。功率采用 `viridis`（−170 至 −70 dB），绝对误差采用 `magma`（0 至 25 dB）。TeX 正文引用随仓库提供的归档统计，编译使用 Times New Roman 和系统中文字体。按本地环境修改 `report.tex` 的字体设置即可。

[逐配置表](results/per_configuration.csv)与[汇总及权重标识](results/report_data.json)对应归档的 16,800 张 Test 图。使用新训练权重时，应按新评估产出的指标更新正文表格。
