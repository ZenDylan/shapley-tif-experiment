# Claude Code 指令：Shapley Value vs TIF 偏好数据估值对比实验

## 执行策略

**请先只执行阶段一和阶段二。** 创建所有代码文件并实际运行阶段一（数据准备 + SFT 训练）和阶段二（TIF / LossDiff / IRM 计算）。阶段三和阶段四的代码也请一并创建好，但不要运行——我会在前两个阶段确认无误后手动启动。

## 背景

我正在复现和扩展论文《Towards Understanding Valuable Preference Data for LLM Alignment》的实验。该论文使用 Truncated Influence Function (TIF) 衡量偏好数据对 LLM 对齐训练的价值，发现"中等 IF 值的数据最有价值"。

我想用 Shapley Value（通过 Stratified SVARM 算法近似）来替代 IF 做数据估值，然后对比两种方法的排序结果。

## 硬件环境（非常重要，请严格遵守）

- GPU: NVIDIA RTX 4060 (8GB VRAM)
- CPU RAM: **16GB**（这是硬约束，影响整个实验设计）
- 因为显存和内存都有限，以下优化是**必须的**，不是可选的：
  - 所有训练和梯度计算**必须使用 LoRA**（rank=16, alpha=32），绝不对全部模型参数做梯度计算
  - bf16 精度，gradient_checkpointing=True，batch_size=1
  - TIF 阶段的梯度只对 LoRA 可训练参数计算（约200万参数 × 4字节 = 8MB/条），不对全部4.1亿参数计算（否则 1.6GB/条，内存会爆）
  - 任何中间结果算完立刻存磁盘、释放内存，不要在 Python 进程里积累大数组
  - Shapley 阶段每次 value function 评估完立刻 `del model; torch.cuda.empty_cache(); gc.collect()`
  - 运行实验时关闭浏览器和其他占内存的程序

## 实验总体结构

整个项目分为 4 个阶段，请为每个阶段建立清晰的文件结构：

```
project/
├── stage1_setup/          # 环境搭建和数据准备
├── stage2_tif/            # 计算 TIF 分数
├── stage3_shapley/        # 计算 Shapley Value
├── stage4_analysis/       # 对比分析和可视化
├── configs/               # 配置文件
├── utils/                 # 共用工具函数
└── README.md
```

---

## 阶段一：环境搭建与数据准备

### 1.1 依赖安装

```
torch (with CUDA)
transformers
datasets
accelerate
trl (HuggingFace TRL, 用于 DPO 训练)
peft (LoRA, 用于减少显存)
scipy
numpy
matplotlib
seaborn
tqdm          # 进度条（必须）
psutil        # 内存监控（必须）
```

### 1.2 模型选择

使用 **Pythia-410M** (`EleutherAI/pythia-410m`)，这是论文中用到的最小模型，RTX 4060 8GB 可以跑得动。

### 1.3 数据准备

需要两个数据集：

1. **SFT 数据**: `HuggingFaceH4/ultrachat_200k`，用于 Supervised Fine-Tuning
2. **偏好数据**: `HuggingFaceH4/ultrafeedback_binarized`，用于 DPO 对齐训练

由于 Shapley Value 计算需要反复训练模型，我们必须大幅缩小数据规模：

- 从 ultrafeedback_binarized 中随机采样 **200 条**偏好对作为训练集（`D_train`）
- 采样 **100 条**作为验证集（`D_val`）
- 采样 **100 条**作为测试集（`D_test`）
- 采样时要按 GPT-4 score margin 做分层采样（stratified sampling），确保高质量和低质量的偏好对都有覆盖

请写一个 `stage1_setup/prepare_data.py` 完成：
- 下载数据集
- 做分层采样
- 保存为本地文件（JSON 格式），方便后续加载
- 打印数据集统计信息（prompt 长度分布、chosen/rejected 长度分布等）

### 1.4 SFT 训练

写一个 `stage1_setup/train_sft.py`：
- 在 ultrachat_200k 的一个小子集（约 10k 条）上做 1 epoch SFT
- 使用 LoRA (rank=16, alpha=32) 以适应 RTX 4060 的显存
- batch_size=1, gradient_accumulation_steps=8
- 启用 gradient_checkpointing
- bf16 精度
- 保存 SFT checkpoint 作为后续 DPO 训练的起点和 reference model（π_ref）
- 使用 `tqdm` 或 HuggingFace Trainer 自带的进度条显示训练进度，包含 loss、learning rate、RAM/VRAM 使用量

---

## 阶段二：计算 TIF 分数

参考论文的方法（Section 3, Eq. 4-7），以及论文的开源代码：https://github.com/tmlr-group/TIF_LossDiff-IRM

### 2.1 核心公式

Influence Function for DPO:

```
IF(d; π_θ; D_val) = (1/|D_val| * Σ_i ∇_θ ℓ(θ; d_val_i))^T · ∇_θ ℓ(θ; d)
```

即：验证集所有数据的梯度平均（作为"参考方向"），与训练数据 d 的梯度做内积。

TIF 则是在 IF 基础上做截断：只保留 IF 值在中间区间的数据。

### 2.2 实现要求

写一个 `stage2_tif/compute_tif.py`：

1. 加载 SFT checkpoint，在 200 条训练数据上做 1 epoch DPO 训练，得到 DPO checkpoint
2. 在该 checkpoint 上，逐条计算验证集 100 条数据的 DPO loss 梯度，求平均，得到 `val_gradient`
3. 逐条计算训练集 200 条数据的 DPO loss 梯度
4. 对每条训练数据，计算 IF = dot(val_gradient, train_gradient_i)
5. 保存每条数据的 IF 分数到 JSON 文件

**进度条要求（必须实现）**：使用 `tqdm` 显示详细进度，格式如下：

```python
from tqdm import tqdm
import time, psutil, torch

# 验证集梯度计算
with tqdm(total=len(val_data), desc="[TIF] 验证集梯度", unit="条",
          bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]') as pbar:
    for i, sample in enumerate(val_data):
        # ... 计算梯度 ...
        # 每条完成后更新进度条，显示内存信息
        ram_gb = psutil.Process().memory_info().rss / 1024**3
        vram_gb = torch.cuda.memory_allocated() / 1024**3
        pbar.set_postfix(RAM=f"{ram_gb:.1f}GB", VRAM=f"{vram_gb:.1f}GB")
        pbar.update(1)

# 训练集 IF 计算
with tqdm(total=len(train_data), desc="[TIF] 训练集IF分数", unit="条",
          bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]') as pbar:
    for i, sample in enumerate(train_data):
        # ... 计算梯度并做点积 ...
        pbar.set_postfix(IF=f"{if_score:.4f}", RAM=f"{ram_gb:.1f}GB")
        pbar.update(1)
```

每个进度条必须显示：已完成数/总数、经过时间、预计剩余时间、速率、当前 RAM 和 VRAM 使用量。

**显存和内存优化（关键！16GB RAM 硬约束）**：

TIF 梯度计算的内存预算分析：
- Pythia-410M 全参数梯度 = 4.1亿 × 4字节 = **1.6GB/条**，200条 = 320GB → 完全不可行
- LoRA (rank=16) 可训练参数 ≈ 200万 × 4字节 = **8MB/条**，200条 = 1.6GB → 可行
- 验证集平均梯度 = 8MB → 可忽略

因此必须严格遵守以下规则：
- **只对 LoRA 参数计算梯度**。加载模型后用 `model.named_parameters()` 筛选 `requires_grad=True` 的参数，只提取这些参数的梯度
- 逐条计算：每次只喂入一条数据，做 forward + backward，提取 LoRA 梯度，flatten 成一维向量，存到 CPU 上的列表或直接写文件
- 每算完一条，清空 GPU：`model.zero_grad(); torch.cuda.empty_cache()`
- 验证集梯度：逐条计算 100 条验证数据的梯度，在 CPU 上累加求平均（100 × 8MB = 800MB，可以放内存里）
- 训练集梯度：逐条计算 200 条的梯度，和验证集平均梯度做点积后，**立刻丢弃该条梯度**，只保留标量 IF 分数。这样内存中最多只有 1 个验证集平均梯度（8MB）+ 1 条当前训练数据梯度（8MB）= 16MB
- 如果即使这样内存仍然紧张，用 **分批处理**：先计算并保存验证集平均梯度到磁盘（一个 .pt 文件），清空内存，然后重新加载模型和验证集平均梯度，逐条计算训练集 IF

### 2.3 同时计算 LossDiff 和 IRM

作为额外对比，也请计算论文提出的两个轻量级指标：

**LossDiff(d)** = ℓ(θ; d) - ℓ(θ_val; d)
- 需要额外在验证集上做 1 epoch DPO 训练，得到 θ_val
- 然后计算每条训练数据在 θ 和 θ_val 上的 DPO loss 之差
- 只需要前向传播，不需要梯度

**IRM(d)** = β * log(π_θ(y_w|x) / π_ref(y_w|x)) - β * log(π_θ(y_l|x) / π_ref(y_l|x))
- 只需要前向传播，计算 chosen 和 rejected 的 log probability

写一个 `stage2_tif/compute_lossdiff_irm.py` 完成这两个指标的计算。同样必须使用 `tqdm` 进度条，分别显示 LossDiff 和 IRM 的计算进度，包含 RAM/VRAM 监控。

---

## 阶段三：计算 Shapley Value

### 3.1 SVARM 代码仓库

克隆这个仓库：https://github.com/ZenDylan/Approximating-the-Shapley-Value-without-Marginal-Contributions

这是 Stratified SVARM 的官方实现。请先阅读其代码结构，理解：
- `Game` 类的接口（需要实现 `__call__(coalition)` 方法）
- `StratifiedSVARM` 的调用方式和参数
- 如果仓库结构不适合直接用，就参考其算法逻辑自行实现

### 3.2 定义 Value Function

这是整个实验最关键的部分。需要定义一个 `PreferenceDPOGame` 类，实现：

```python
class PreferenceDPOGame:
    """
    cooperative game for preference data valuation.
    
    Players: 200 条训练偏好对 (indices 0-199)
    Value function v(S): 
        1. 从 SFT checkpoint 开始
        2. 用子集 S 中的数据做 1 epoch DPO 训练
        3. 在验证集上计算 DPO loss
        4. 返回 -loss（因为 loss 越小越好）
    """
    
    def __call__(self, coalition: set) -> float:
        # 加载 SFT checkpoint
        # 用 coalition 对应的数据子集做 DPO 训练
        # 计算验证集 loss
        # 返回 -loss
        pass
```

**关键实现细节（16GB RAM 约束）**：
- 每次调用 value function 都需要从 SFT checkpoint 重新开始 DPO 训练（不能复用之前的参数）
- 使用 LoRA 训练以加速（RTX 4060 上单次训练约 3-8 分钟取决于子集大小）
- 空集合返回 0（或者 SFT 模型在验证集上的 baseline loss 的负值）
- **内存管理至关重要**：每次 value function 评估完毕后，必须执行完整的内存清理：
  ```python
  del model, trainer, optimizer
  torch.cuda.empty_cache()
  gc.collect()
  ```
  否则多次评估后 Python 进程内存会持续增长直到被 OS kill
- **缓存机制**：把 coalition（排序后转成 tuple）作为 key，value function 结果作为 value，每次评估完立即追加写入一个 JSONL 文件。重启时先加载该文件恢复缓存。不要用 dict 缓存太多条目在内存里——写文件、读文件。
- **子进程隔离（推荐）**：为了彻底避免内存泄漏，考虑将每次 value function 评估放在一个子进程里运行（用 `multiprocessing` 或 `subprocess`），子进程结束后 OS 自动回收所有内存。主进程只负责调度和保存结果。这是在 16GB RAM 上跑长时间实验的最安全方式。

### 3.3 运行 Stratified SVARM

写一个 `stage3_shapley/compute_shapley.py`：

1. 实例化 PreferenceDPOGame
2. 调用 Stratified SVARM 算法计算 200 条数据的 Shapley Value
3. 设定合理的计算预算（budget）——考虑到 RTX 4060 的速度，建议先用较小的 budget（如 500-1000 次 value function 评估）测试，再根据时间决定是否增加
4. 保存每条数据的 Shapley Value 到 JSON 文件

**进度条要求（必须实现）**：Shapley 计算耗时极长（数十小时），进度条是必须的。

```python
from tqdm import tqdm
import time, psutil, torch

class PreferenceDPOGame:
    def __init__(self, ...):
        self.eval_count = 0
        self.total_budget = budget
        self.start_time = time.time()
        # 在 __init__ 中创建 tqdm 进度条
        self.pbar = tqdm(
            total=self.total_budget,
            desc="[Shapley] Value Function 评估",
            unit="次",
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
        )

    def __call__(self, coalition):
        # ... 实际计算 ...
        result = self._evaluate(coalition)
        
        self.eval_count += 1
        elapsed = time.time() - self.start_time
        avg_time = elapsed / self.eval_count
        ram_gb = psutil.Process().memory_info().rss / 1024**3
        
        self.pbar.set_postfix(
            avg=f"{avg_time:.1f}s/次",
            RAM=f"{ram_gb:.1f}GB",
            subset=f"{len(coalition)}条"
        )
        self.pbar.update(1)
        
        return result
```

进度条必须显示：已评估次数/总预算、经过时间、预计剩余时间、平均每次评估耗时、当前 RAM 使用量、当前 coalition 大小。

**计算时间估算（RTX 4060 + 16GB RAM）**：

| 项目 | 估算 |
|------|------|
| 单次 DPO 训练（200条数据子集，1 epoch，Pythia-410M + LoRA，RTX 4060） | ~3-8 分钟 |
| 单次 DPO 训练（较小子集 ~50条） | ~1-3 分钟 |
| 如果用子进程隔离（推荐），每次额外开销 | ~30秒（模型加载） |
| Stratified SVARM 500 次评估 | ~25-70 小时 |
| Stratified SVARM 200 次评估（快速测试） | ~10-28 小时 |

> **建议策略**：先用 budget=50（约 3-7 小时）做一轮快速测试，确认代码完全正确、不崩溃、不内存泄漏。然后再跑 budget=200（挂一个周末）。如果结果已经有趋势了就可以分析，不一定要跑到 1000。

### 3.4 断点续传

由于实验时间很长，必须支持断点续传：
- 每次 value function 评估结果都立即写入磁盘（JSON lines 格式）
- 重启脚本时，先读取已有结果，跳过已计算的 coalition
- SVARM 算法的内部状态也需要定期 checkpoint

---

## 阶段四：对比分析

写一个 `stage4_analysis/compare.py`：

### 4.1 加载两组分数

从 stage2 和 stage3 的输出中加载：
- IF scores (200 个值)
- Shapley Values (200 个值)
- LossDiff scores (200 个值)
- IRM scores (200 个值)

### 4.2 排序相关性分析

- 计算 IF vs Shapley 的 Spearman 和 Pearson 相关系数
- 计算 LossDiff vs Shapley、IRM vs Shapley 的相关系数
- 生成散点图（IF vs Shapley），用颜色标注数据所属的 IF 分组（small/medium/large）

### 4.3 分组训练效果对比

- 按 IF 排序，将 200 条数据分成 small/medium/large 三组（各约 67 条）
- 按 Shapley 排序，同样分成三组
- 分别用每组数据做 DPO 训练
- 在测试集上计算 DPO loss 和 reward margin
- 生成对比图表

### 4.4 不一致数据分析

- 找出 IF 和 Shapley 排序差异最大的 Top-20 条数据
- 打印这些数据的 prompt、chosen response、rejected response
- 分析它们的特征（长度、主题、chosen/rejected 差异程度等）

### 4.5 输出

所有图表保存为 PNG，所有数值结果保存为 JSON，并生成一份 Markdown 格式的实验报告。

---

## 重要注意事项

1. **内存管理是第一优先级（16GB RAM 是硬约束）**。
   - TIF 阶段：只对 LoRA 参数算梯度（8MB/条 vs 1.6GB/条），用"逐条计算、即算即丢"策略
   - Shapley 阶段：每次 value function 评估后做完整内存清理，强烈推荐用子进程隔离
   - 全程监控内存：在关键步骤打印 `psutil.Process().memory_info().rss / 1024**3` 和 `torch.cuda.memory_allocated() / 1024**3`
   - 如果发现 RAM 使用超过 13GB，立刻停下来排查泄漏

2. **显存管理是第二优先级**。RTX 4060 只有 8GB VRAM，Pythia-410M + LoRA 在 bf16 下约 3-4GB（含 optimizer），留 4GB 给激活值和梯度。batch_size 必须为 1，用 gradient_accumulation 补偿。

3. **代码必须模块化**。stage2 和 stage3 的计算都很耗时，每个阶段应该能独立运行，中间结果保存到文件。

4. **所有随机种子要固定**。`torch.manual_seed(42)`, `np.random.seed(42)`, `random.seed(42)`，确保可复现。

5. **先做 smoke test**。每个阶段先用极小规模（比如 10 条数据、budget=5）跑通整个流程，确认代码正确且不会内存泄漏后再放大规模。**特别注意**：smoke test 要跑至少 20 次 value function 评估来确认内存没有持续增长。

6. **日志和进度条要详细**。所有耗时操作（梯度计算、value function 评估、训练循环）**必须有 tqdm 进度条**，每个进度条必须显示：已完成/总数、经过时间、预计剩余时间、速率。同时在进度条的 `postfix` 中显示 CPU RAM（`psutil`）和 GPU VRAM（`torch.cuda.memory_allocated`）的实时使用量。这不是可选的美化，而是在 16GB 机器上调试内存问题的必要工具。

7. **SVARM 仓库**：https://github.com/ZenDylan/Approximating-the-Shapley-Value-without-Marginal-Contributions 请先克隆并阅读其代码。如果其 Game 接口不兼容我们的 DPO 场景，就参考论文算法自行实现 Stratified SVARM。核心算法不复杂——关键是分层采样和不依赖边际贡献的 Shapley 表示。

8. **论文代码参考**：https://github.com/tmlr-group/TIF_LossDiff-IRM 用于 stage2 的 TIF/LossDiff/IRM 计算逻辑参考。

9. **磁盘空间**：SFT checkpoint ~1.5GB，每次 DPO 训练不需要保存（只取 loss 后丢弃），缓存文件 ~几十 MB。总计需要约 5-10GB 磁盘空间。