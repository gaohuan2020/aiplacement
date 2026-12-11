# AI Placement：预算受限的芯片布局扩散模型

结合 [Circuit Training](https://github.com/google-research/circuit_training) 和 Lee 等人的 [Chip Placement with Diffusion Models（ICML 2025）](https://arxiv.org/abs/2407.12282)，研究在**单次模型输入最多 32 / 64 / 128 个节点**的条件下，通过聚类、分层布局和展开处理更大的网表。

当前版本使用**条件 DDPM 的噪声预测训练、作者的 AttGNN 去噪网络和 DDIM 采样**。论文第 3.3 节同样采用 DDPM。当前这批累计 6,000 步的训练权重和下文指标均属于该实现；旧版 DiT + Flow Matching 源码保存在 [legacy/dit_flow](legacy/dit_flow)，其权重与实验结果不可混用。

**项目状态：已完成 GPU 训练、独立测试集对照、预算约束验证，以及原生 CT 分组 / DREAMPlace / 兼容 PLC 的闭环集成。当前结果属于初步工程实验，尚未复现论文最终性能，也未证明真实电路的布线后 PPA 改善。**

## 目录

- [模型架构与训练方法](#模型架构与训练方法)
- [聚类与分层展开](#聚类与分层展开)
- [RocketTile 全芯片流程](#rockettile-全芯片流程)
- [数据表示与构建](#数据表示与构建)
- [评测方法](#评测方法)
- [初步实验指标](#初步实验指标)
- [环境配置](#环境配置)
- [如何运行](#如何运行)
- [大规模 GPU 训练](#大规模-gpu-训练)
- [Circuit Training 原生集成](#circuit-training-原生集成)
- [作者原始实现入口](#作者原始实现入口)
- [测试与目录结构](#测试与目录结构)
- [限制与后续工作](#限制与后续工作)
- [参考与版本](#参考与版本)

## 模型架构与训练方法

### 整体流程

```mermaid
flowchart LR
    A[CT / Bookshelf / 合成网表] --> B[规范物理网表与完整超边]
    B --> C[连接聚类与固定对象上下文]
    C --> D[至多 32 / 64 / 128 节点的局部图]
    D --> E[AttGNN 条件扩散采样]
    E --> F[面积分配与递归展开]
    F --> G[MaxRects 合法化与可选 HPWL 细化]
    G --> H[原始网表上的几何与线长评测]
    G --> I[可选 CT / DREAMPlace 单元重放置]
    I --> J[最终合法化与兼容 PLC 评分]
```

CT 提供网表、分组与放置后端；本项目没有训练 CT 的强化学习策略。扩散模型同时预测一张局部图内所有可移动对象的二维坐标。谱布局和随机布局作为独立初始化基线保留。

### 图条件与输入输出

物理坐标按画布宽高归一化到 `[-1, 1]`。模型输入是带噪坐标 `X_t ∈ R[B,N,2]`、扩散时间 `t`、图连接与静态条件，输出形状相同的噪声预测 `εθ(X_t,t,G)`。

| 条件 | 基础版本 | `--conditioning-v2` |
| --- | --- | --- |
| 节点特征 | 归一化宽、高，共 2 维 | 宽、高、硬宏标记、软宏/标准单元标记、`log(W/H)`、利用率，共 6 维 |
| 边特征 | 源端和目的端 pin offset，共 4 维 | 上述 4 维加 `log1p(net_weight)`，共 5 维 |
| 固定对象 | 在加噪、采样与引导更新中锁定 | 同时将固定 mask 输入作者的编码层 |
| 超边表示 | 从驱动 pin 向其他 pin 建立双向星形边 | 同左；原始完整超边另外保留用于精确评测 |

固定 mask 是额外输入，不计入表中的 6 维节点特征。硬宏方向与 pin offset 在导入时处理；当前模型优化位置，不学习旋转方向。

### AttGNN 去噪网络

直接导入固定版本作者代码中的 `AttGNN`，本项目的封装位于 [diffusion.py](src/ai_placement/diffusion.py)。网络交替使用局部图消息传递和全局注意力：

```mermaid
flowchart TD
    X[带噪坐标 + 节点条件 + 固定 mask] --> ENC[线性编码 + 正弦位置编码]
    T[时间 t 的 32 维正弦编码] --> FILM[FiLM 时间条件]
    ENC --> RES[残差 GATv2 图卷积块]
    FILM --> RES
    RES --> MLP1[残差 MLP]
    MLP1 --> ATT[GATv2 + 多头全局注意力块]
    FILM --> ATT
    ATT --> MLP2[残差 MLP]
    MLP2 --> NEXT[按模型规模重复上述阶段]
    NEXT --> OUT[线性解码与残差路径]
    OUT --> EPS[每个节点的二维噪声预测]
```

| 规模 | 主隐藏维度 | 残差图块宽度 | 注意力图块宽度 |
| --- | ---: | --- | --- |
| Small | 64 | `[64,64]` | `[32,32]` |
| Medium | 128 | `[256,256]` | `[32,32]` |
| Large | 256 | `[256,256,256]` | `[256,256,256]` |

默认使用 4 个注意力头，每个残差图块包含 2 层图卷积，空间输入编码维度参数为 32。Small 基础版本有 **233,410** 个参数，增强条件版本有 **244,034** 个参数。当前训练前后对照使用后者。

### DDPM 训练与 DDIM 采样

训练采用 cosine 噪声调度，共 1,000 个离散时间步：

$$
X_t=\sqrt{\bar\alpha_t}X_0+\sqrt{1-\bar\alpha_t}\epsilon,
\qquad \epsilon\sim\mathcal N(0,I).
$$

$$
\mathcal L=\mathbb E\left[\|\epsilon_\theta(X_t,t,G)-\epsilon\|^2_{\text{movable}}\right].
$$

只在可移动对象上计算损失。固定端口和固定宏在加噪后恢复原位置。优化器为 Adam，默认学习率 `2e-4`，梯度范数裁剪上限为 `1.0`。每次更新随机选取一张训练图，`batch-size` 表示这张图的多组独立噪声与时间步，不表示同批中包含相应数量的不同电路。

**这不是 Flow Matching：训练目标是噪声，而非速度场；当前采样器也不是 Flow Matching 的 ODE 求解器。** 作者完整训练路径与本项目预算扩展路径分开保留，见下文。

采样使用 DDIM，默认 50 步，支持 `none`、`legality`、`joint` 三种引导。引导在预测的干净布局上优化重叠、边界势能；`joint` 进一步加入物理尺度一致的加权 HPWL 势能。每次内部梯度更新重新锁定固定对象。软势能无法保证严格合法，因此还需要后处理。

支持 `--no-attention`、`--no-encodings`、`--no-mlp` 消融。加载权重时严格核对网络结构；恢复训练还核对数据 manifest，并恢复优化器、PyTorch、CUDA 和 NumPy 随机状态。

## 聚类与分层展开

节点预算限制的是**每一次实际送入模型的完整局部图**，包括可移动对象、簇节点和上下文锚点，不是整张原始网表的节点数。

1. 保留原始对象尺寸、方向、pin offset、固定状态、完整超边和权重。
2. 在当前区域中为最多 8 个上下文锚点预留预算，其余槽位用于对象或簇。硬宏数量允许时保持每个硬宏独立；数量过多时可以暂时组成上层簇，最终恢复原对象。
3. 默认通过面积约束的重边合并形成簇；`random` 提供面积平衡的随机分组对照。`hmetis` 可通过外部 `shmetis` 接入，但本机尚未验证。
4. 构建局部粗图，使用谱布局、随机初始化或扩散采样得到相对位置。
5. 根据预测顺序和簇面积划分子区域，递归展开。外部连接锚点来自固定端口和父层预测，不读取可移动对象的参考坐标。
6. 最后在原始对象尺寸上执行 MaxRects 合法化。可选坐标下降细化只接受保持合法且降低原始加权 HPWL 的移动。

实现见 [hierarchy.py](src/ai_placement/hierarchy.py)、[clustering.py](src/ai_placement/clustering.py)、[legalize.py](src/ai_placement/legalize.py)。`hierarchy.json` 保存每层成员映射、区域、实际输入节点数和耗时，可以检查 `max_input_nodes <= budget`。

簇中心 pin、合并上下文和面积切分属于近似。单个宏未必能装入分给它的局部区域，因此最终合法化允许跨区域移动。预算检查通过不等于布局一定可行；装箱失败会明确记录失败节点。少于 32 个节点的图可以直接处理，无需填充虚构对象。

## RocketTile 全芯片流程

本节描述 RocketTile 全芯片路径：同一套扩散采样器在分层局部图上推理，再由严格行/站点合法化输出。**当前结论只覆盖工程正确性与可复现性，没有真实 RocketTile 的签核、布线后 PPA 或工艺级 DRC 结论。**

### 一致分层与 Frame 语义

`consistent_hierarchy.py` 用同一套规则生成训练帧和推理帧，避免“训练在紧凑区域、推理在拉伸区域”的错配：

1. 在参考布局上做平衡 kd 切分，再按 net 亲和度做带空间门限和簇大小上限的标签传播；`levels=0` 时按容量递归。
2. 每条记录的子 Frame 由 `box_regions()` 以预测组中心为中心、按该组在父区域中的面积份额生成，而不是全局 guillotine 切片。
3. **Frame 允许重叠，这是有意的上下文重叠。** 最终所有权不是几何的：树形划分保证每个可移动单元只属于一条记录的成员组；单元素组（叶子）是唯一写出坐标的位置。锚点是局部图的固定输入，永不写入最终 placement。
4. 推理时 `_replay_shard` 把采样器的局部坐标一次性加上当前 Frame 原点；`assemble()` 统一检查跨 shard 重复、shard 内重复、越界索引、固定节点写入以及缺失/重复覆盖。

因此，Frame 重叠不会产生重复或冲突的最终坐标；它可能产生物理重叠，由后续合法化消除。测试 `test_frame_contract.py`、`test_hierarchical_inference.py` 分别验证“每个可移动单元恰好一个叶子所有者”和“重叠 Frame 下装配仍唯一”。

训练数据由同一条模拟父链生成（`_frame_plan`），按 depth-1 子树划分 train/val/test，根节点 copy 0 参与训练、其余 copy 只作验证诊断；验证选择按唯一记录、深度/子树/节点规模覆盖，不把同一记录的多份噪声副本当作独立样本。

### Strict Legalization

`ai-placement legalize-rows --strict` 在行装箱之上强制站点对齐和 core 包含，并由独立的 `verify_rows(strict=True)` 复核后再返回成功。**实际检查的内容**：

| 检查 | Strict | Default |
| --- | --- | --- |
| 行归属（base 落在合法行） | 是 | 是 |
| 可移动-可移动重叠 | 是 | 是 |
| 可移动-固定对象/障碍重叠 | 是 | 是 |
| 固定对象位置保持不变 | 是 | 是 |
| 装箱成功（不允许静默丢单元） | 是 | 是 |
| 站点对齐（推断或显式 site pitch/origin） | 是 | 否 |
| core 包含（推断或显式 core） | 是 | 否 |

**未建立的内容**：完整 foundry DRC、track 对齐、power rail 兼容性、基于 LEF/DEF 的物理签核。站点网格来自数据推断或显式参数；通过 strict verifier 不等于设计可签核。输出 JSON 的 `scope` 字段会同时记录 `implemented` 与 `not_established`。严格模式失败时返回非零退出码，不会降级为 default 模式。

### Global Abacus（实验性）

`global_abacus.py` 是独立的候选合法化器，**仍标记为 experimental**，不替代默认/严格合法化器：

1. 以 `(row, x-band)` 为候选箱做整单元行分配，行容量与 band 容量都是硬约束；固定对象和 Macro 障碍先从未占用站点中扣除。
2. 在障碍切出的 free-site segment 上做 Abacus 簇/中位数装箱；行内放不下的单元在真实 free segment 上做有界修复。
3. 任何无法放置的单元进入 `unplaced`，`packing_success=false`；最终结果再由 `verify_rows(strict=True)` 独立检查。
4. 报告区分 Stage A 的行/band 记账与装箱后的 `final_rows`；两者不混用。

该实现是确定性有界贪心，**不声称全局最优或 HPWL 最优**。脚本 `scripts/run_global_abacus.py` 在非法结果上返回退出码 2，metrics 中写入 `status: experimental` 和 `optimality_claim: none`。

```bash
uv run --no-sync python scripts/run_global_abacus.py \
  data/processed/rockettile.json results/my-inference/placement.npz \
  --output results/my-abacus --bands 4
```

### 流水线配置与运行

编排入口 `operations/run_corrected_pipeline.py` 只保留可复用流水线逻辑：机器路径、实验目录、完整性阈值（graph/trace SHA、样本数、split、baseline HPWL）与运行预算（seeds、steps、patience、workers、threads）在 `operations/configs/rockettile-phase1-1530.yaml`；batch size、学习率、采样步数与验证频率等算法超参数仍是代码常量。相对路径按 `root` 解析，`root` 默认取仓库上两级目录，也可显式覆盖：

```bash
# 查看最终解析结果，不触碰实验目录
uv run --no-sync python operations/run_corrected_pipeline.py --config operations/configs/my-machine.yaml --print-config

# 校验输入、设备与各阶段命令；不写实验/checkpoint 目录
uv run --no-sync python operations/run_corrected_pipeline.py --config operations/configs/my-machine.yaml --plan

# 只检查显式请求的设备
uv run --no-sync python operations/run_corrected_pipeline.py --config operations/configs/my-machine.yaml --check-device

# 正式运行（阶段可恢复）
uv run --no-sync python operations/run_corrected_pipeline.py --config operations/configs/my-machine.yaml
```

配置优先级为 CLI > `RKT_*` 环境变量 > 配置文件 > 内置默认值。Graph SHA、trace SHA、样本数、split 计数、唯一验证记录数和 baseline HPWL 都是显式完整性检查：换了数据或层级就必须更新配置，而不是静默放宽。常用覆盖项：`--root`、`--experiment`、`--checkpoint`、`--dataset`、`--hierarchy`、`--graph`、`--warm-start`、`--ai-placement`、`--python`、`--device`、`--steps`、`--workers`、`--threads`。

## 数据表示与构建

### 规范网表

[netlist.py](src/ai_placement/netlist.py) 定义 JSON 数据格式：

| 字段 | 含义 |
| --- | --- |
| `width`, `height` | 矩形画布的物理尺寸 |
| `nodes` | 名称、宽高、中心坐标、类型、方向、固定标记 |
| `nets[].pins` | 对象索引与相对该对象中心的物理 pin offset |
| `nets[].weight` | 超边的正权重 |
| `blockages` | 矩形障碍 `[x0,y0,x1,y1]` |
| `metadata` | 数据来源、原始索引、生成参数与适配信息 |

支持 CT `netlist.pb.txt + initial.plc` 和 Bookshelf `.aux/.nodes/.nets/.pl/.scl`。CT 索引映射区分物理对象、pin 和元数据节点。Bookshelf 默认尊重 terminal 与 `/FIXED`，需要移动宏时显式指定 `--unfix-macros`。当前只支持规则矩形 core；不保证不规则行、row/site 对齐或工艺级详细放置。

### 三种合成数据路径

| 路径 | 用途与标签来源 | 与论文的关系 |
| --- | --- | --- |
| `dataset --generator tiling` | 递归矩形切分，缩小并在各区域内放置对象，保证参考标签合法；按距离生成连接 | 本项目的快速验证生成器 |
| `dataset --generator matched` | 在合法切分上增加固定端口、长宽比、密度、软硬宏、加权多端 net 的变化 | 针对目标分布的工程扩展，非论文原始数据 |
| `scripts/generate_author_data.py` | 调用作者的 V2 生成算法和 v0/v1/v2 配置，转换为规范超图 | 为预算扩展训练修改 `max_instance`；保留作者生成逻辑 |

`matched` 默认分布：

- 总节点数为 32、64 或 128，**包含** 2–8 个固定端口。
- 利用率在 55%–85%，画布长宽比按对数均匀分布覆盖 0.4–2.5。
- 非端口对象混合硬宏与软宏；软宏采用中心 pin，硬宏 pin 在矩形内部采样。
- net 数量约为节点数的 2–50 倍；每个 net 含一个源 pin 与 1–6 个目的 pin。
- 连接概率随归一化距离衰减，距离尺度覆盖稀疏局部连接与更广的连接；权重从 `1/2/4/8/16` 中采样。

这些标签不读取真实测试电路的目标位置，也不保证是全局最优布局。生成连接会依赖合成参考位置，因此其生成分布本身也是模型需要泛化的假设。

### 当前实验规模与划分

当前 `matched-v2` 共 **78 张图**：

| 节点数 | train | val | test |
| --- | ---: | ---: | ---: |
| 32 | 20 | 3 | 3 |
| 64 | 20 | 3 | 3 |
| 128 | 20 | 3 | 3 |
| 合计 | 60 | 9 | 9 |

manifest 保存生成器版本、随机种子、每张图的路径、节点数、`parent_id` 和结构指纹。训练检查 train/val 的指纹及父电路是否重叠；训练前后对照还检查 test 与 train 的分离和 test 文件是否被修改。结构指纹不含可移动对象的标签位置，包含固定对象坐标。

后续若从同一真实电路切出多个子图，应让它们使用同一个父电路 ID，并按父电路划分，不能将同一电路的子图随机分散到训练和测试集。

## 评测方法

### 指标定义

| 指标 | 定义与解释 |
| --- | --- |
| 加权 HPWL ↓ | 在原始完整超边上计算各 pin 的物理坐标包围盒宽度加高度，再乘 net 权重求和；不以星形图的两两边长代替 |
| HPWL ratio ↓ | 生成布局 HPWL / 同一张图参考布局 HPWL；1 表示相等，参考布局不是已知最优解 |
| 面积 legality ↑ | 画布内所有对象矩形并集的面积 / 各对象面积之和；接近 1 仍需检查严格几何约束 |
| 严格 `legal` | 无重叠、无越界、无固定位置违反、无障碍违反；几何容差默认为 `1e-7` 个输入物理单位 |
| 最终合法率 ↑ | 通过严格检查的布局数 / 总布局数，分母包含所有失败结果 |
| 预算 | 所有层局部图的最大节点数，包含上下文锚点 |
| 拥塞与密度 | 独立报告本项目 RUDY 代理值或明确标记后端的 PLC 评分，两者不可混用 |
| 运行资源 | 采样、合法化耗时；PyTorch 峰值张量分配显存；进程 RSS 等诊断值 |

面积 legality 不检查固定点或障碍，不能单独代替 `legal`。RUDY 和 TILOS 兼容 PLC 拥塞分数也不等于真实布线拥塞。不同电路的绝对 HPWL 不直接混合平均。

### 训练前后对照协议

[scripts/compare_training.py](scripts/compare_training.py) 使用同一架构的未训练诊断基线、3,000 步和 6,000 步权重：

1. 固定同一份 9 张 test 图，32/64/128 节点各 3 张；每张图使用种子 0、1、2，各阶段评测 27 个图/种子组合。
2. 所有阶段均使用 50 步 DDIM、`joint` 引导和同一个 MaxRects 合法化器，GPU 为 GB10。未训练基线由训练种子 0 重新初始化，未保留原始第 0 步权重。
3. 分开保存原始采样 `raw`、最终布局 `final`、装箱状态、HPWL 和失败原因。未训练基线也经过相同的引导与合法化，不能当作纯随机坐标基线。
4. 验证去噪 MSE 使用前 8 张独立验证图、固定 `t=500` 和固定验证噪声；它只用于训练诊断，不等于布局性能。
5. 合法率在全部结果上计算；比较线长时取各阶段都合法的相同图/种子交集。全部样本的线长仍保存在 JSON 中，但其中非法布局的短线长不能用于质量结论。
6. CUDA 预热后同步计时，分别记录采样和合法化耗时，排除评分、绘图和文件写入。

3 个采样种子不等于 3 次独立训练，也不等于 27 张独立电路。CUDA 图聚合可能出现数值差异；不要将不同代码版本或不同批次的旧结果混合后计算改进率。

## 初步实验指标

下表来自本地完成的 GPU 训练与评测，快照日期为 **2026-11-11**。精简的原始 JSON、逐样本记录、数据 manifest 和图表已保存在 [docs/experiments/2026-11-11](docs/experiments/2026-11-11)，便于在不下载权重的情况下核查。

### 合成测试集：训练前后

Small 增强条件模型，训练种子为 0，优化器 Adam；前 3,000 步使用 batch size 4，后续 3,000 步使用 batch size 8。因此这是同一训练轨迹的前后对照，不是严格控制所有训练超参数的独立消融。

| 指标 | 未训练诊断基线 | 3,000 步 | 6,000 步 |
| --- | ---: | ---: | ---: |
| 验证去噪 MSE ↓ | 0.4260 | 0.08178 | 0.06025 |
| 原始采样面积 legality ↑ | 0.6929 | 0.8530 | 0.8606 |
| 原始采样严格合法布局数 ↑ | 0/27 | 0/27 | 0/27 |
| 最终合法布局数 ↑ | 18/27 | 11/27 | 9/27 |
| 最终合法率 ↑ | 66.7% | 40.7% | 33.3% |
| 三者共同合法的 8 个组合：平均 HPWL ratio ↓ | 1.1104 | 1.0228 | 0.9858 |
| 单图采样 + 合法化平均耗时，秒（约） | 0.68 | 0.59 | 0.65 |

6,000 步相对 3,000 步：验证损失下降 **26.3%**，共同合法组合的平均线长比下降 **3.6%**，最终合法率下降 **7.4 个百分点**。**局部线长改善没有转化为整体可用率提升；当前主要瓶颈是布局可行性。**

按规模分解最终合法结果，每个单元格均为 3 张图 × 3 个种子：

| 总节点数 | 未训练基线 | 3,000 步 | 6,000 步 |
| --- | ---: | ---: | ---: |
| 32 | 8/9 | 6/9 | 5/9 |
| 64 | 3/9 | 2/9 | 1/9 |
| 128 | 7/9 | 3/9 | 3/9 |

![验证损失、最终合法率和共同合法样本线长对比](docs/experiments/2026-11-11/training-comparison.png)

本次从 3,000 步续训至 6,000 步约耗时 **110 秒**，PyTorch 峰值分配显存约 **896 MiB**，训练设备为 `NVIDIA GB10 / CUDA 13.0`。显存数字不含 CUDA 上下文和其他进程；上述耗时用于工程诊断，不是论文速度基准。

证据：[完整汇总](docs/experiments/2026-11-11/training-comparison.json)、[81 次逐样本评测](docs/experiments/2026-11-11/training-comparison-runs.json)、[训练设备摘要](docs/experiments/2026-11-11/gpu-training.json)、[数据 manifest](docs/experiments/2026-11-11/dataset-manifest.json)。

### CT / DREAMPlace 集成验证

| 验证 | 实际结果 | 结论边界 |
| --- | --- | --- |
| toy 原生 CT 分组 | 26 个物理节点变为 16 个，12 个标准单元汇总为 2 个软宏；标准单元面积 24 在利用率 0.7 下膨胀为约 34.286 | 原生固定逻辑分组生效；默认分区标签仍来自本项目 |
| toy 兼容 PLC 评分 | TILOS HPWL = 829，与独立 pin HPWL 一致 | 验证 API 适配与 pin 位置；不是 Google 原始 PLC 分数 |
| toy 完整闭环 | 预算 32/64/128 均通过，实际最大局部图 10 节点；12 个原始标准单元重放置，最终合法，硬宏位置保持 | 小规模原始标准单元展开验证 |
| Ariane 完整闭环 | 预算 128，实际最大输入 122；133 个硬宏保持，最终零重叠对、零越界、零固定位置违反 | 输入已有 799 个软宏簇，不是百万原始标准单元实验 |
| Ariane 合法初始化 → 最终布局 | HPWL 约 2,850,383 → 2,777,620，降低约 2.55%；TILOS 拥塞代价约 1.3090 → 1.2341 | 该闭环使用谱初始化，不能归因于扩散模型 |

DREAMPlace 原始全局结果会另存；其低线长可能伴随大量重叠。上述 Ariane 线长比较使用两个合法端点，不能把中途非法结果约 814,239 的 HPWL 当作可用质量。参考输入本身也存在几何不可行情况，未将其作为合法最优基准。

证据：[toy 闭环](docs/experiments/2026-11-11/ct-toy-pipeline.json)、[Ariane 闭环](docs/experiments/2026-11-11/ct-ariane-pipeline.json)。

## 环境配置

### 已验证环境

| 项目 | 版本或配置 |
| --- | --- |
| OS / 架构 | Ubuntu 24.04 / Linux aarch64 |
| GPU | NVIDIA GB10 |
| Python | 3.12，项目内 `.venv` |
| PyTorch | 2.9.1 + cu130，CUDA runtime 13.0 |
| Python 管理器 | uv，依赖由 `uv.lock` 固定 |
| 主图学习库 | PyTorch Geometric |
| 可选 CT 运行时 | 独立 uv 项目，TensorFlow 2.21.0 |
| 可选 DREAMPlace | 固定 fork，当前已验证 ARM / CPU 源码构建 |

GB10 的设备能力为 12.1，此 PyTorch 版本可能提示其声明上限为 12.0。本机已实际通过 CUDA 矩阵计算、反向传播、AttGNN 训练和采样验证；跨设备复现应先运行 `doctor`。需要可用的 NVIDIA 驱动，安装 Python CUDA wheel 不会替代系统驱动。

### 主环境

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 后，在项目根目录运行：

```bash
git clone https://github.com/gaohuan2020/aiplacement.git ai_placement
cd ai_placement

uv sync --locked --group dev --group upstream
uv run --no-sync python scripts/fetch_upstreams.py
uv run --no-sync ai-placement doctor
```

`.python-version`、`pyproject.toml` 和 `uv.lock` 固定 Python 与依赖；不使用系统 pip 或 conda。`upstream` 组用于作者的数据生成和完整训练入口。首次同步需要联网下载依赖和固定版本上游源码；之后使用 `--no-sync`，避免并发实验同时修改环境。

**训练默认使用 CUDA，CUDA 不可用时直接报错。** 只有明确指定 `--device cpu` 才进行 CPU 训练测试。checkpoint 记录实际训练设备、GPU 名称、PyTorch / CUDA 版本与峰值分配显存。DREAMPlace 的 CPU 放置后端与 GPU 扩散训练相互独立。

## 如何运行

下面命令均相对于项目根目录。示例使用 `my-*` 输出目录；复跑时换一个新目录。训练、数据与批量实验部分入口拒绝覆盖已有产物，不能假定所有命令都具备覆盖保护。

### 1. 导入示例数据与检查预算

```bash
uv run --no-sync python scripts/prepare_smoke.py

# 谱初始化基线，无需模型权重
uv run --no-sync ai-placement place data/processed/ariane.json \
  --budget 128 --initializer spectral --refinement-passes 3 \
  --output results/my-ariane-spectral

# 三种预算、三个种子、连接聚类与随机分区对照
uv run --no-sync ai-placement experiment configs/smoke.yaml
uv run --no-sync ai-placement experiment configs/ariane.yaml
```

`place` 输出 `placement.npy`、`placed-netlist.json`、`placement.png`、`metrics.json`、`hierarchy.json`；CT 输入还输出 `placement.plc`。检查 `metrics.json` 中的 `legal`、`packing_success` 和 `max_input_nodes`，不能只看布局图。

YAML 中的 `output` 目录若已存在实验记录，需要复制配置并修改路径。`configs/ariane-diffusion.yaml` 还提供真实电路的谱布局 / 扩散对照入口，运行前需把 `checkpoint` 指向自己训练的权重。

### 2. 构建当前小规模数据集

```bash
# 每个规模各 20/3/3 张，共 60 train + 9 val + 9 test
uv run --no-sync ai-placement dataset --generator matched \
  --counts 32 64 128 --train 20 --val 3 --test 3 --seed 0 \
  --output data/processed/my-matched
```

扩大实验时可增加 `--train`、`--val`、`--test`；这些数量是**每个节点规模**的数量。生成器、种子或代码发生变化时，使用新目录并保留新 manifest。

### 3. 在 GPU 上训练与恢复

```bash
uv run --no-sync ai-placement train data/processed/my-matched \
  --conditioning-v2 --size small --seed 0 --lr 2e-4 \
  --device cuda --steps 3000 --batch-size 4 \
  --output results/my-train-3000

# --steps 表示额外更新步数：从 3000 继续到累计 6000
uv run --no-sync ai-placement train data/processed/my-matched \
  --conditioning-v2 --size small --seed 0 --device cuda \
  --resume results/my-train-3000/latest.pt \
  --steps 3000 --batch-size 8 --output results/my-train-6000
```

输出包括 `latest.pt` 和 `history.json`；训练日志写入标准输出，需要留档时由 shell 重定向。每 50 步及本次首尾更新写入验证记录与最新 checkpoint。增强条件权重恢复时继续传入 `--conditioning-v2`，保持相同模型配置和数据 manifest。

代码仓库不包含训练权重和完整生成数据。文档中的本机权重 `results/train-gpu-6000/latest.pt` 仅说明已有实验来源；新克隆应先按上述步骤构建数据与训练，不能直接假定这些文件存在。

训练器按需加载数据，默认只缓存最多 128 张图的设备条件张量；验证条件另行保留。`--cache-size`、`--validation-every`、`--validation-samples` 可以控制资源与评测频率，`--validation-balanced` 让验证样本覆盖各节点规模。普通 JSON 数据在首次加载时校验结构指纹；下述大数据路径还支持预处理张量的 SHA-256 校验。

### 4. 独立测试与训练前后比较

```bash
# 单模型：保存原始采样和合法化后指标
uv run --no-sync python scripts/evaluate_model.py data/processed/my-matched \
  results/my-train-6000/latest.pt --split test --limit 9 --samples 3 \
  --steps 50 --guidance joint --output results/my-holdout

# 同架构的未训练 / 3000 / 6000 步对照，需要 CUDA
uv run --no-sync python scripts/compare_training.py data/processed/my-matched \
  results/my-train-3000/latest.pt results/my-train-6000/latest.pt \
  --samples 3 --steps 50 --output results/my-training-comparison
```

`compare_training.py` 输出 `summary.json`、`runs.json`、各布局 `.npy`、诊断用未训练权重和 `comparison.png`，记录 checkpoint SHA-256。当前脚本的阶段名与图例按 3,000 / 6,000 步组织，复现本表请使用对应步数。

### 5. 用扩散模型布局大于预算的网表

```bash
uv run --no-sync ai-placement place data/processed/ariane.json \
  --budget 128 --initializer diffusion --device cuda \
  --checkpoint results/my-train-6000/latest.pt \
  --sampling-steps 50 --guidance joint --refinement-passes 3 \
  --output results/my-ariane-diffusion
```

该命令会通过递归聚类保证每次模型输入不超过预算；在当前模型质量下，最终布局可能不合法，应以输出指标判断成功与否。

### 6. 外部数据与已有布局评分

```bash
uv run --no-sync ai-placement import-ct path/netlist.pb.txt \
  --plc path/initial.plc --output data/processed/my-design.json

uv run --no-sync ai-placement import-bookshelf path/design.aux \
  --output data/processed/my-bookshelf.json

uv run --no-sync ai-placement evaluate data/processed/my-design.json \
  path/placement.npy --output results/my-evaluation.json
```

`placement.npy` 的行顺序必须与规范网表的 `nodes` 顺序一致。`placed-netlist.json` 可作为后续 CT 硬宏位置交接文件。

## 大规模 GPU 训练

第一轮大规模配置见 [train-large-matched.yaml](configs/train-large-matched.yaml)。它与前述已完成的 6,000 步实验分开保存；**运行中的任务尚无最终性能结论**。

| 项目 | 配置 |
| --- | --- |
| 数据 | 30,000 train + 900 val + 900 test；各规模数量相同 |
| 节点规模 | 32 / 64 / 128，总数包含固定端口 |
| 模型 | Medium AttGNN，增强条件，1,249,026 个参数 |
| 训练 | 从头训练，目标 100,000 步，batch size 16，Adam，学习率 `2e-4`，种子 0 |
| 数据种子 | 从 100,000 开始，与早期小数据实验分离 |
| 缓存 | 最多 128 张训练图的 GPU 条件张量，不预加载整套数据到 GPU |
| 去噪验证 | 每 1,000 步，30 张验证图，各规模 10 张，固定噪声 |
| 布局验证 | 第 1,000 步与每 10,000 步；固定 30 张验证图 × 3 个种子，50 步 DDIM + joint 引导 |
| 模型选择 | 优先最大化验证集严格合法数量；数量相同时比较合法结果的平均 HPWL ratio |
| 最终测试 | 只在训练和模型选择结束后，对所选模型评测 900 张 test 图 × 3 个种子 |

训练仍以 DDPM 噪声预测 MSE 为目标，尚未新增可行性损失或更改合法化算法。模型选择的合法结果均值可能受样本选择影响；进一步报告线长改善时，仍应比较相同且共同合法的图/种子组合。更大规模本身不保证合法率或线长改善。

启动快照与第 1,000 步中间验证见 [large-training-launch.json](docs/experiments/2026-11-11/large-training-launch.json)：90 个验证图/种子组合中 40 个最终合法（44.4%）。新实验的电路、模型规模与早期小数据实验不同，该数值不能直接用来计算相对改进。

### 数据准备

```bash
uv run --no-sync python scripts/generate_large_dataset.py \
  --train 10000 --val 300 --test 300 --seed 100000 --workers 8 \
  --output data/processed/matched-large-30k
```

数量仍按每个节点规模计算，总计 31,800 张图。本机实际生成约耗时 320 秒，压缩数据约 3.3 GiB。生成器使用多进程、进度 journal 与原子文件交接；中断后用相同命令继续。数据计划和源码哈希不一致时拒绝混用。

每张图保留 `.json.gz` 完整规范网表用于物理评测，同时写入 `.npz` 条件张量用于训练。manifest 记录张量 SHA-256，加载时检查；张量数值已与原训练条件构建逐字段对照。最终 manifest 仅在全部样本生成并检查结构指纹唯一后发布。

### 启动、查看与恢复

```bash
mkdir -p results/large-matched-medium-100k
uv run --no-sync python scripts/run_large_training.py \
  --config configs/train-large-matched.yaml \
  > results/large-matched-medium-100k/runner.log 2>&1
```

命令会持续运行数小时，实际耗时取决于图连接密度、GPU 和验证开销。任务会拒绝同一输出目录的重复运行。当前本机任务以独立后台进程启动，关掉本次对话不会停止；重启机器后需要显式恢复。

```bash
# 阶段状态与最近一次保存的训练进度
cat results/large-matched-medium-100k/status.json
cat results/large-matched-medium-100k/progress.json
tail -n 30 results/large-matched-medium-100k/runner.log

# 仅在原任务已经停止后恢复
uv run --no-sync python scripts/run_large_training.py \
  --config configs/train-large-matched.yaml --resume \
  >> results/large-matched-medium-100k/runner.log 2>&1
```

`latest.pt` 每次去噪验证后保存；`step-*.pt` 保留里程碑权重。`best-denoising.pt` 对应最低去噪验证损失，`best-layout.pt` 对应上述布局验证标准，二者可能不同。`layout-validation.json` 和 `best-layout-selection.json` 记录选择依据；最终测试位于 `test-best-layout/summary.json`。恢复时要求配置、训练源码、数据 manifest 和模型结构一致，优化器和随机状态一起恢复。

## Circuit Training 原生集成

### 复用范围

| 组件 | 当前实现 |
| --- | --- |
| CT 数据接口 | 读取 protobuf 文本网表与 PLC，保留原始索引、固定状态和 pin 信息 |
| CT 分组 | 调用 `read_netlist`、`Grouping.setup_fixed_groups`、METIS 输入/固定分组文件输出和 `write_grouped_netlist` |
| 分区标签 | 默认本项目的连接聚类；可选外部 hMETIS，尚未在本机验证 |
| CT 放置后端 | 调用 `dreamplace_core.optimize_using_dreamplace`、`PlacedbPlc`、`SoftMacroPlacer` |
| PLC 评分 | Google 二进制入口保留；已验证的是显式选择的 TILOS API 兼容实现 |
| RL 训练 | 未复用 CT 的强化学习训练器 |

Google PLC 二进制在本次环境中下载返回 HTTP 403，因此**尚未验证 Google 原始 PLC 分数**。`--backend tilos` 会在结果中记录兼容实现版本与适配内容，没有静默替换。TILOS 适配使用共享放置/拥塞网格，并将原始标准单元表示为保持原尺寸的单节点软宏及中心 pin。

### 独立 uv 运行时与源码构建

```bash
uv run --no-sync python scripts/fetch_upstreams.py --ct-tools
uv sync --locked --project runtimes/ct --group dreamplace

# 此依赖配置针对 Ubuntu 24.04 aarch64；仅下载解包，不执行 apt install
uv run --no-sync python scripts/prepare_ct_build_deps.py
uv run --no-sync python scripts/build_dreamplace.py --jobs 4
```

本机还需要 `git`、CMake、C/C++ 编译器和 Ubuntu 的 `apt-get` / `dpkg-deb` 等构建工具。该构建脚本的 Boost 库路径针对 aarch64；其他平台需调整构建配置，不能视为已验证的一键安装。

TensorFlow 与主训练环境分开管理。DREAMPlace 的 C++17、现代 pybind11、宏冲突和 `zero_grad` 兼容修改保存在 [dreamplace-compat.patch](runtimes/ct/dreamplace-compat.patch)，由构建脚本应用。CT 与 ChipDiffusion 本身的受版本控制源码保持原样。`runtimes/ct/dreamplace-build.json` 是本机构建生成的诊断文件，不随代码发布。

### 分组、评分和完整闭环

```bash
uv run --no-sync ai-placement group-ct \
  vendor/circuit_training/circuit_training/environment/test_data/toy_macro_stdcell/netlist.pb.txt \
  vendor/circuit_training/circuit_training/environment/test_data/toy_macro_stdcell/initial.plc \
  --soft-clusters 12 --utilization 0.7 --output results/my-ct-group

uv run --no-sync ai-placement evaluate-ct \
  results/my-ct-group/netlist.pb.txt results/my-ct-group/initial.plc \
  --backend tilos --output results/my-ct-eval

uv run --no-sync python scripts/run_ct_pipeline.py \
  vendor/circuit_training/circuit_training/environment/test_data/toy_macro_stdcell/netlist.pb.txt \
  vendor/circuit_training/circuit_training/environment/test_data/toy_macro_stdcell/initial.plc \
  --backend tilos --dreamplace-root vendor/dreamplace-install \
  --soft-clusters 12 --budgets 32 64 128 --iterations 100 \
  --output results/my-ct-pipeline
```

`--soft-clusters` 是受固定逻辑分组约束的目标上限，不保证输出恰好等于该数量；违反固定分组下限时会报错。已有软宏不当作原始标准单元重复聚类。可选 `--breakup` 调用 CT 的簇拆分/合并。模型节点预算由后续 `HierarchicalPlacer` 独立约束。

完整闭环默认使用谱初始化；追加 `--checkpoint results/my-train-6000/latest.pt` 可切换扩散初始化。Ariane 可替换为同目录 `test_data/ariane` 的输入并指定 `--budgets 128`。硬宏位置按名称映射回原网表，保持硬宏不动，重放置标准单元或已有软宏。

交接加入 `1e-6 × max(W,H)` 的物理间距，避免 float32 与十进制尺寸转换引起贴边重叠。全局放置与最终 MaxRects 合法化分别评分；若合法化失败而初始化可行，可回退并明确标记。若冻结的硬宏本身重叠或越界，必须先提供可行宏布局。该流程仍不保证 row/site 详细放置。

如已具备 Google 的 `plc_wrapper_main`，使用 `evaluate-ct --backend google --binary /path/to/plc_wrapper_main`；旧的 `evaluate-plc` 桥接入口也保留。缺少二进制时会明确失败。

## 作者原始实现入口

预算扩展模型与作者完整训练流程属于两条路径，不能混用 checkpoint：

| 路径 | 入口 | 用途 |
| --- | --- | --- |
| 本项目预算扩展 | `ai-placement train/place` | 离散 DDPM 训练、DDIM 采样、固定对象和增强条件、递归预算布局 |
| 作者原始流程 | `scripts/run_author.py` | 原始生成器、连续时间扩散实现、作者训练和评估配置 |

作者代码中的 `continuous_diffusion` 指连续时间的扩散实现，不代表 Flow Matching。论文 §3.3 明确以 DDPM 噪声预测为建模框架。

```bash
# 作者算法生成预算内数据；v0/v1/v2 可选
uv run --no-sync python scripts/generate_author_data.py --version v1 \
  --max-nodes 128 --train 160 --val 20 --test 20 \
  --output data/processed/my-author128

# 作者原始数据生成入口，下面只是接口验证规模
uv run --no-sync python scripts/run_author.py generate -- \
  versions@_global_=v1 num_train_samples=10 num_val_samples=2 print_every=2

# 将规范数据导出为作者数据格式
uv run --no-sync python scripts/export_author_dataset.py \
  data/processed/my-author128 --name budget128

# 作者训练入口：20 步只验证接口
uv run --no-sync python scripts/run_author.py train -- task=budget128 \
  model/size@model.backbone_params=small train_steps=20 print_every=20 \
  batch_size=4 val_batch_size=4 eval_every=0 model.max_diffusion_steps=20 \
  log_dir=../../results/my-author-reference
```

`run_author.py eval --checkpoint <作者格式权重> -- <Hydra overrides>` 提供评估入口。封装默认关闭 W&B，并使用标准注意力实现适配 GB10；严格加载权重，避免上游在加载失败时继续用随机权重。作者路径的相对 `log_dir` 从 `vendor/chipdiffusion` 计算，其他本项目命令从项目根目录计算。

论文级复现仍需要作者原始数据分布、大规模训练和 IBM/ISPD 评测。作者 README 提供 3M 更新预训练与 250k 更新微调的运行方案；本项目 6,000 步工程实验不能与该结果直接比较。IBM DEF/LEF 转换和 512 簇预处理还依赖相应数据、hMETIS 及作者预处理流程，本机尚未跑通整套基准。

## 测试与目录结构

```bash
uv run --no-sync pytest -q
uv run --no-sync ruff check src scripts tests
uv lock --check
uv lock --check --project runtimes/ct
```

本机最近一次完整回归为 **131 passed, 5 skipped**（CPU）。覆盖八种 pin 方向、多端加权 HPWL、固定点、障碍、边界、格式与索引、簇成员、节点预算、参考坐标隔离、不可行装箱、严格权重加载、断点恢复、流水线配置解析、RocketTile 一致分层/Frame 所有权、分层装配坐标提升、严格行/站点合法化、Global Abacus 容量与障碍子行，以及已安装后端的原生 CT / TILOS / DREAMPlace 集成。5 个跳过项都来自可选运行时未安装（CT uv runtime、原生 DREAMPlace、上游 fixtues），不是 GPU 资源缺失。缺少可选运行时或源码时，相关集成测试会跳过，因此新环境的通过/跳过数可能不同。

```text
src/ai_placement/               规范网表、导入导出、聚类、分层、扩散、合法化、细化、指标、CLI
scripts/                       上游版本获取、数据生成、训练对照、作者流程、CT worker 与构建
configs/                       多预算、多种子的实验配置
operations/                    RocketTile 修正流水线编排；operations/configs/ 存放机器/实验配置
runtimes/ct/                   独立 uv 项目、锁文件、DREAMPlace 兼容补丁
tests/                         正确性与原生集成测试
docs/experiments/2026-11-11/    纳入 Git 的精简实验快照与图表
legacy/dit_flow/                迁移前 main 的 DiT / Flow Matching 源码快照
vendor/                        脚本下载的外部源码和构建产物（不纳入 Git）
data/processed/                生成数据、导入网表与 manifest（不纳入 Git）
results/                       模型权重、完整布局、日志与实验产物（不纳入 Git）
```

实验快照是已有运行的证据，不会自动下载 checkpoint 或重建所有产物。修改代码后应生成新快照，保留 checkpoint、manifest 和源码哈希，避免将新配置和旧结果混用。

## 限制与后续工作

- **可行性仍是首要问题。** 当前增强条件模型的原始严格合法率为 0，后处理合法率随续训下降；去噪损失不足以选择最终布局模型。
- 训练数据只有 60 张合成图，测试只有 9 张；尚无多次独立训练、置信区间或完整分布外泛化结论。
- 应先改进重叠/边界引导与高密度合法化，再扩大数据规模，并联合合法率、共同合法样本线长选择 checkpoint。
- 分层簇形状、区域分配和外部连接都是近似；扩散引导尚未完整表示所有固定宏矩形障碍。
- 本地几何与合法化适合几百到几千个布局对象；未验证百万标准单元的直接处理、工艺级详细放置或布线后时序与功耗。
- hMETIS、Google 原始 PLC 和完整 IBM/ISPD 基准尚未在本机验证。TILOS 分数、RUDY 代理和 Google PLC 分数需要分别报告。
- **Global Abacus 仍是实验性候选合法化器**，只表示有界贪心行分配 + Abacus 装箱，不表示全局最优或 HPWL 最优；需要真实 RocketTile 的端到端验证后才能提升结论。
- 一致分层允许 Frame 重叠（有意的上下文重叠）；最终所有权唯一，但物理重叠依赖后续严格合法化消除，尚无形式化的重叠上界保证。
- Strict Legalization 只检查站点对齐、core 包含、行/固定对象重叠和装箱成功；站点网格来自数据推断或显式参数。它不覆盖 foundry DRC、track/power-rail 或 LEF/DEF 签核。
- RocketTile 流水线的完整性阈值（SHA、样本数、split、baseline HPWL）是实验配置的一部分；更换数据或层级时必须显式更新配置，不能沿用旧值。

## 参考与版本

| 上游 | 固定 commit | 作用 |
| --- | --- | --- |
| [google-research/circuit_training](https://github.com/google-research/circuit_training) | `c417a3a13f40867b649c719c03daaf1b39a909bc` | 数据接口、原生分组、DREAMPlace 桥接 |
| [vint-1/chipdiffusion](https://github.com/vint-1/chipdiffusion) | `6973e90ee1afc345b56da486bbf7dc9772ada1a4` | AttGNN、原始生成器和完整训练入口 |
| [TILOS MacroPlacement](https://github.com/TILOS-AI-Institute/MacroPlacement) | `20eddb6b35232e86e6008b9deec8da77633a2f07` | 公开的兼容 PLC 实现 |
| [esonghori/DREAMPlace](https://github.com/esonghori/DREAMPlace) | `2835324ee0c23460cf0d5db3aa8927edd2a00887` | CT 使用的放置 fork |

外部源码由 [fetch_upstreams.py](scripts/fetch_upstreams.py) 获取并核对版本，保留各自许可证，不将第三方源码和论文 PDF 重新打包到本仓库。

论文方法见 [§3.3 Diffusion Models](https://arxiv.org/html/2407.12282v3#S3.SS3)、[§4 Methods](https://arxiv.org/html/2407.12282v3#S4) 和 [作者实现](https://github.com/vint-1/chipdiffusion)。

```bibtex
@inproceedings{lee2025chipdiffusion,
  title={Chip Placement with Diffusion Models},
  author={Vint Lee and Minh Nguyen and Leena Elzeiny and Chun Deng and Pieter Abbeel and John Wawrzynek},
  booktitle={Proceedings of the 42nd International Conference on Machine Learning},
  year={2025},
  url={https://arxiv.org/abs/2407.12282}
}
```
