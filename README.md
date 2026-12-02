# FOMRadio · U6G Task 3(a) 无线电地图生成

条件流匹配实验比较六种零目标观测的模型。所有方法以发射机标记、建筑高度和目标 Beam Map 为条件，在同一套 **16,800 张 Test 图** 上评估。实验改变 Fourier 幅相门控、源场、批内 OT 代价或速度网络。

## 全量 Test

| 方法 | 256 网格全图 MAE ↓ | 原生 LoS MAE ↓ | 原生 NLoS MAE ↓ |
|---|---:|---:|---:|
| 原 AP + Matérn | 5.473 | 5.331 | 10.710 |
| B + 独立配对 | **5.349** | **5.219** | 10.665 |
| AP + 像素 OT | 5.565 | 5.329 | **10.564** |
| AP + 梯度 OT | 5.582 | 5.331 | 10.624 |
| AP + Beam | 7.978 | 8.156 | 11.844 |
| RadioFlow-Lite | 10.497 | 10.189 | 23.747 |

单位为 dB。Task 3(a) 按天线配置划分，Train、Dev、Test 分别包含 68、9、21 个配置，每个配置共享 800 个场景。Test 配置均为 6.7 GHz，结果对应 seed 42 的同场景、同频率跨配置评估。B 沿用 Fourier 主干并移除幅相门控。RadioFlow-Lite 同时调整主干、源场和训练损失，作为系统对照。

梯度 OT 相对像素 OT 将亮带中心 MAE 降低 0.081 dB，同时使全图和 NLoS MAE 增加 0.017 和 0.060 dB。NLoS 平均比 Beam 低 14.64 dB，几何分界覆盖全部功率跳变的 3.96% 和强阴影边缘的 11.78%。遮挡分区提供衰减信息，局部传播结构的精确位置仍需从图上判断。

## 代码与图册

- [运行说明和公式](task3a/README.md) 包含三类训练入口、数据划分、LoS/NLoS 划分及检查点选择。
- [21 个配置的结果](task3a/results/per_configuration.csv)、[边界定位统计](task3a/results/boundary_statistics.json)和[亮带、强阴影与陡边指标](task3a/results/structure_summary.json)。
- [报告及图册代码](task3a/report/)按旧版顺序排版 11 个场景、51 个配置样例。每个场景两张横版页，展示预测功率和绝对误差，并标注全图、LoS、NLoS 的 MAE。

## 标准 FNO2d 与输入消融

[标准 FNO2d](fno2d/README.md)在同一套 Task 3(a) 划分上直接预测 Radio Map，包含完整输入、去 Height、去 TX 和去 Grid 四组。运行说明列出模型结构、数据准备、训练、Dev 选模及全量 Test 命令。

## 早期实验

[原始 T3](t3/README.md)涉及源配置的辅助无线电图。[Beam–Matérn 四组实验](docs/beam_matern_method.md)和 [Beam 配置响应诊断](docs/beam_response_diagnostic.md)使用不同的场景划分，保留各自的代码、输入契约及结果。
