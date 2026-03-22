# 项目完整上下文文档

本文档为 Claude Code 提供完整的项目上下文，确保代码生成不需要猜测任何信息。

---

## 1. 项目目标（一句话）

在 200 条偏好数据上，对比 Influence Function (IF) 和 Shapley Value (通过 Stratified SVARM) 两种数据估值方法对每条数据的价值排序，验证"中等价值数据最优"的发现。

---

## 2. 硬件约束（严格遵守）

| 资源 | 规格 | 影响 |
|------|------|------|
| GPU | RTX 4060, 8GB VRAM | 必须用 LoRA + bf16 + batch_size=1 |
| RAM | 16GB | 梯度只能对 LoRA 参数算；每步完成后必须释放内存 |
| 磁盘 | 充足 | 中间结果全部写磁盘 |

---

## 3. 模型与数据

### 3.1 模型

使用 `EleutherAI/pythia-410m`（4.1亿参数）。

这个模型是 GPT-NeoX 架构的 causal language model。HuggingFace 加载方式：

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "EleutherAI/pythia-410m"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16)

# Pythia 没有默认的 pad_token，必须设置
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id
```

### 3.2 LoRA 配置

所有训练（SFT 和 DPO）都必须使用 LoRA，不做全参数微调：

```python
from peft import LoraConfig, get_peft_model, TaskType

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,                      # rank
    lora_alpha=32,             # alpha
    lora_dropout=0.05,
    target_modules=["query_key_value"],  # Pythia 的注意力层名称
    bias="none",
)
model = get_peft_model(model, lora_config)
# 可训练参数约 200 万（vs 全量 4.1 亿）
```

**注意**：Pythia 模型的注意力层名字是 `query_key_value`（一个合并的 QKV 投影），不是像 Llama 那样分开的 `q_proj`, `k_proj`, `v_proj`。如果 `target_modules=["query_key_value"]` 报错，用以下方式查找正确的名字：

```python
for name, param in model.named_parameters():
    if param.requires_grad:
        print(name)
# 或者直接用 target_modules="all-linear" 让 peft 自动匹配
```

### 3.3 数据集

**SFT 数据**：`HuggingFaceH4/ultrachat_200k`

```python
from datasets import load_dataset
sft_dataset = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
# 只取前 10000 条用于 SFT
sft_subset = sft_dataset.select(range(10000))
```

该数据集中每条记录的格式是一个 `messages` 字段，包含多轮对话：
```json
{
  "messages": [
    {"role": "user", "content": "What is photosynthesis?"},
    {"role": "assistant", "content": "Photosynthesis is the process..."}
  ]
}
```

SFT 训练时，需要将 messages 格式化为纯文本。最简单的方式是用 tokenizer 的 `apply_chat_template`，但 Pythia 没有内置 chat template，所以用简单拼接：

```python
def format_sft_sample(example):
    text = ""
    for msg in example["messages"]:
        if msg["role"] == "user":
            text += f"User: {msg['content']}\n"
        elif msg["role"] == "assistant":
            text += f"Assistant: {msg['content']}\n"
    return {"text": text}
```

**偏好数据**：`HuggingFaceH4/ultrafeedback_binarized`

```python
pref_dataset = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")
```

每条记录的格式：
```json
{
  "prompt": "Explain quantum computing",
  "chosen": [
    {"role": "user", "content": "Explain quantum computing"},
    {"role": "assistant", "content": "Quantum computing uses..."}
  ],
  "rejected": [
    {"role": "user", "content": "Explain quantum computing"},
    {"role": "assistant", "content": "Quantum computing is..."}
  ],
  "score_chosen": 8.5,
  "score_rejected": 4.2
}
```

从中采样 200 条训练集、100 条验证集、100 条测试集。

**DPO 训练需要的数据格式**（HuggingFace TRL 的 DPOTrainer 接口要求）：

```python
# DPOTrainer 需要 Dataset 有三个字段：prompt, chosen, rejected
# chosen 和 rejected 是完整的文本（不是 messages 列表）
def format_dpo_sample(example):
    prompt = f"User: {example['prompt']}\nAssistant: "
    chosen_text = example["chosen"][-1]["content"]  # assistant 的回复
    rejected_text = example["rejected"][-1]["content"]
    return {
        "prompt": prompt,
        "chosen": chosen_text,
        "rejected": rejected_text,
    }
```

**重要**：`ultrafeedback_binarized` 的 `chosen` 和 `rejected` 字段是 messages 列表（不是纯字符串）。必须提取最后一个 assistant message 的 content 作为 response 文本。

---

## 4. 训练流程详解

### 4.1 SFT（Supervised Fine-Tuning）

目的：让预训练模型学会基本的指令跟随能力。

```python
from transformers import TrainingArguments, Trainer

training_args = TrainingArguments(
    output_dir="./checkpoints/sft",
    num_train_epochs=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    bf16=True,
    gradient_checkpointing=True,
    logging_steps=50,
    save_strategy="epoch",
    seed=42,
    dataloader_num_workers=0,  # 16GB RAM 下不要用多线程加载
)
```

SFT 完成后，保存 LoRA adapter 和 tokenizer。这个 checkpoint 将作为：
- DPO 训练的起点（policy model 初始化）
- DPO 训练的 reference model（π_ref）

### 4.2 DPO（Direct Preference Optimization）

DPO 是本项目的核心训练方法。HuggingFace TRL 提供了 `DPOTrainer`：

```python
from trl import DPOTrainer, DPOConfig

dpo_config = DPOConfig(
    output_dir="./checkpoints/dpo",
    num_train_epochs=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=5e-5,
    beta=0.1,                    # DPO 的 KL 惩罚系数
    bf16=True,
    gradient_checkpointing=True,
    logging_steps=10,
    save_strategy="epoch",
    seed=42,
    max_length=512,              # 限制序列长度以节省显存
    max_prompt_length=256,
    remove_unused_columns=False,
    dataloader_num_workers=0,
)

trainer = DPOTrainer(
    model=policy_model,          # 从 SFT checkpoint 加载的 LoRA 模型
    ref_model=None,              # 设为 None 时 TRL 会自动用初始权重作为 ref
    args=dpo_config,
    train_dataset=train_dataset, # 格式化后的偏好数据（有 prompt, chosen, rejected 字段）
    tokenizer=tokenizer,
)
trainer.train()
```

**关于 ref_model**：DPO 需要一个 reference model π_ref 来计算 log ratio。当使用 LoRA 时，`DPOTrainer` 设 `ref_model=None` 即可——它会自动用 LoRA 关闭时的 base model 输出作为 reference。这样不需要在显存里同时放两个模型。

### 4.3 DPO Loss 的手动计算

在计算 IF 和 LossDiff 时，需要手动计算单条数据的 DPO loss（不通过 Trainer）。以下是完整的实现：

```python
import torch
import torch.nn.functional as F

def compute_dpo_loss_single(model, ref_model, tokenizer, sample, beta=0.1):
    """
    计算单条偏好数据的 DPO loss。
    
    参数:
        model: 当前 policy model (π_θ)
        ref_model: reference model (π_ref)，如果用 LoRA 可以是同一个模型关闭 adapter
        tokenizer: tokenizer
        sample: dict with keys "prompt", "chosen", "rejected"
        beta: KL 惩罚系数
    
    返回:
        loss: 标量 tensor（带梯度）
        irm: 隐式奖励边际（标量，detached）
    """
    device = next(model.parameters()).device
    
    # 拼接 prompt + response
    chosen_text = sample["prompt"] + sample["chosen"]
    rejected_text = sample["prompt"] + sample["rejected"]
    
    # Tokenize
    chosen_ids = tokenizer(chosen_text, return_tensors="pt", 
                           truncation=True, max_length=512).to(device)
    rejected_ids = tokenizer(rejected_text, return_tensors="pt",
                             truncation=True, max_length=512).to(device)
    prompt_ids = tokenizer(sample["prompt"], return_tensors="pt",
                           truncation=True, max_length=256).to(device)
    prompt_len = prompt_ids["input_ids"].shape[1]
    
    # 计算 policy model 的 log probabilities
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        chosen_logits = model(**chosen_ids).logits
        rejected_logits = model(**rejected_ids).logits
    
    # 只对 response 部分计算 log prob（跳过 prompt 部分）
    chosen_logps = get_log_probs(chosen_logits, chosen_ids["input_ids"], prompt_len)
    rejected_logps = get_log_probs(rejected_logits, rejected_ids["input_ids"], prompt_len)
    
    # 计算 reference model 的 log probabilities
    if ref_model is not None:
        with torch.no_grad():
            ref_chosen_logits = ref_model(**chosen_ids).logits
            ref_rejected_logits = ref_model(**rejected_ids).logits
        ref_chosen_logps = get_log_probs(ref_chosen_logits, chosen_ids["input_ids"], prompt_len)
        ref_rejected_logps = get_log_probs(ref_rejected_logits, rejected_ids["input_ids"], prompt_len)
    else:
        # 如果用 LoRA，关闭 adapter 来得到 ref 输出
        model.disable_adapter_layers()
        with torch.no_grad():
            ref_chosen_logits = model(**chosen_ids).logits
            ref_rejected_logits = model(**rejected_ids).logits
        ref_chosen_logps = get_log_probs(ref_chosen_logits, chosen_ids["input_ids"], prompt_len)
        ref_rejected_logps = get_log_probs(ref_rejected_logits, rejected_ids["input_ids"], prompt_len)
        model.enable_adapter_layers()
    
    # 计算 IRM（隐式奖励边际）
    # IRM = beta * (log π_θ(y_w|x) / π_ref(y_w|x)) - beta * (log π_θ(y_l|x) / π_ref(y_l|x))
    chosen_reward = beta * (chosen_logps - ref_chosen_logps)
    rejected_reward = beta * (rejected_logps - ref_rejected_logps)
    irm = (chosen_reward - rejected_reward).detach()
    
    # DPO loss = -log(sigmoid(IRM))
    loss = -F.logsigmoid(chosen_reward - rejected_reward)
    
    return loss, irm.item()


def get_log_probs(logits, input_ids, prompt_len):
    """
    计算 response 部分的总 log probability。
    
    logits: (1, seq_len, vocab_size)
    input_ids: (1, seq_len)
    prompt_len: prompt 的 token 数量，response 从这里开始
    """
    # Shift：logits[t] 预测 input_ids[t+1]
    shift_logits = logits[:, prompt_len-1:-1, :]  # 从 prompt 最后一个 token 开始
    shift_labels = input_ids[:, prompt_len:]       # response 的 token ids
    
    log_probs = F.log_softmax(shift_logits, dim=-1)
    # 取出每个位置上实际 token 的 log prob
    token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(2)).squeeze(2)
    # 求和得到整个 response 的 log prob
    return token_log_probs.sum()
```

---

## 5. 需要计算的四个指标

### 5.1 IF（Influence Function）

**公式**：
```
IF(d) = val_gradient · train_gradient_d
```
其中：
- `val_gradient` = 验证集所有数据的 DPO loss 梯度的平均（只对 LoRA 参数）
- `train_gradient_d` = 训练数据 d 的 DPO loss 梯度（只对 LoRA 参数）
- `·` = 向量点积（dot product）

**计算步骤**：
1. 加载 DPO checkpoint（已在训练集上训练 1 epoch 的模型）
2. 逐条遍历验证集 100 条数据，每条：
   - 算 DPO loss → backward → 提取 LoRA 参数的梯度 → flatten 成一维向量 → 加到 CPU 上的累加器
   - 清空 GPU 梯度
3. 累加器除以 100 得到 `val_gradient`（一个约 200 万维的向量，~8MB）
4. 逐条遍历训练集 200 条数据，每条：
   - 算 DPO loss → backward → 提取 LoRA 梯度 → flatten → 和 `val_gradient` 做点积 → 得到标量 IF 分数
   - **立刻丢弃该条梯度，只保留 IF 标量**
   - 清空 GPU 梯度

**提取 LoRA 梯度的代码**：
```python
def extract_lora_gradients(model):
    """提取所有 LoRA 可训练参数的梯度，拼成一维向量"""
    grads = []
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            grads.append(param.grad.detach().cpu().flatten())
    return torch.cat(grads)  # 返回 CPU 上的一维向量
```

### 5.2 TIF（Truncated Influence Function）

TIF 不是一个新的计算方法，而是在 IF 分数上做截断：
```python
# 计算 IF 分数后
if_scores = [...]  # 200 个 IF 值
# TIF: 只保留中间区间的数据
delta_small = np.percentile(if_scores, 10)  # 第 10 百分位
delta_large = np.percentile(if_scores, 90)  # 第 90 百分位
tif_selected = [i for i, s in enumerate(if_scores) if delta_small < s < delta_large]
```

### 5.3 LossDiff

**公式**：
```
LossDiff(d) = DPO_loss(θ_train, d) - DPO_loss(θ_val, d)
```
其中：
- `θ_train` = 在训练集上训练 1 epoch DPO 后的模型
- `θ_val` = 在验证集上训练 1 epoch DPO 后的模型（从同一个 SFT checkpoint 出发）

**计算步骤**：
1. 加载 SFT checkpoint → 在训练集上做 1 epoch DPO → 保存为 θ_train
2. 加载 SFT checkpoint → 在验证集上做 1 epoch DPO → 保存为 θ_val
3. 对训练集每条数据 d：
   - 用 θ_train 算 DPO loss（只前向，不反向）
   - 用 θ_val 算 DPO loss（只前向，不反向）
   - LossDiff(d) = loss_train - loss_val

**只需要前向传播，不需要梯度，内存开销很小。**

### 5.4 IRM（Implicit Reward Margin）

**公式**：
```
IRM(d) = beta * log(π_θ(y_w|x) / π_ref(y_w|x)) - beta * log(π_θ(y_l|x) / π_ref(y_l|x))
```

就是 DPO loss 里 sigmoid 内部的值。在 `compute_dpo_loss_single` 函数中已经计算了。

**只需要前向传播，不需要梯度。**

---

## 6. Shapley Value 与 Stratified SVARM

### 6.1 Shapley Value 的定义

在本项目中：
- **Players** = 200 条训练偏好数据（编号 0-199）
- **Coalition** S = 任意一个数据子集
- **Value function** v(S) = 用子集 S 做 DPO 训练后，在验证集上的表现（负 loss）

Shapley Value 衡量的是每条数据对最终模型表现的平均边际贡献。

### 6.2 Value Function 的实现

```python
def value_function(coalition_indices, sft_checkpoint_path, val_dataset, tokenizer, dpo_config):
    """
    给定一组训练数据索引，从 SFT checkpoint 出发做 DPO 训练，
    返回验证集上的负 DPO loss。
    
    这个函数每次调用都是完全独立的（无状态），
    因为 Shapley Value 要求 v(S) 只取决于 S。
    """
    if len(coalition_indices) == 0:
        return 0.0  # 空集返回 0
    
    # 1. 加载模型（每次重新加载！）
    model = AutoModelForCausalLM.from_pretrained(
        "EleutherAI/pythia-410m", torch_dtype=torch.bfloat16
    ).to("cuda")
    model = PeftModel.from_pretrained(model, sft_checkpoint_path)
    model.train()
    
    # 2. 准备子集数据
    subset = train_dataset.select(list(coalition_indices))
    
    # 3. DPO 训练（1 epoch）
    trainer = DPOTrainer(model=model, ref_model=None, args=dpo_config,
                         train_dataset=subset, tokenizer=tokenizer)
    trainer.train()
    
    # 4. 在验证集上计算平均 DPO loss
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for sample in val_dataset:
            loss, _ = compute_dpo_loss_single(model, None, tokenizer, sample)
            total_loss += loss.item()
    avg_loss = total_loss / len(val_dataset)
    
    # 5. 清理内存
    del model, trainer
    torch.cuda.empty_cache()
    gc.collect()
    
    return -avg_loss  # 返回负 loss（越大越好）
```

### 6.3 Stratified SVARM

SVARM 仓库：https://github.com/ZenDylan/Approximating-the-Shapley-Value-without-Marginal-Contributions

Stratified SVARM 的核心特性：
- 不依赖边际贡献 v(S∪{i}) - v(S)，而是用 Shapley Value 的另一种等价表示
- 每次采样可以**同时更新所有 player 的 Shapley 值估计**
- 通过分层采样（stratified sampling）降低方差
- 无需手动调参（parameter-free）

如果该仓库的接口无法直接使用，请参考论文算法自行实现。核心算法：

```
Stratified SVARM 算法概述：
1. 初始化：每个 player 的 Shapley 估计值 = 0
2. 对于每个 coalition size k = 0, 1, ..., n-1:
   a. 随机采样一个大小为 k 的 coalition S
   b. 计算 v(S)
   c. 用 v(S) 更新所有 player 的估计值：
      - 对于 S 中的 player i: 更新基于 "i 在 S 中" 的信息
      - 对于 S 外的 player j: 更新基于 "j 不在 S 中" 的信息
3. 重复直到收敛或达到预算上限
```

### 6.4 收敛早停

```python
def check_convergence(history, window=10, threshold=0.02):
    """
    history: list[np.ndarray]，每个元素是一次采样后所有 200 条数据的 Shapley 估计
    如果最近 window 次采样内，所有数据点的估计变化率 < threshold，则收敛
    """
    if len(history) < window + 1:
        return False, float('inf')
    current = history[-1]
    previous = history[-(window + 1)]
    denom = np.maximum(np.abs(current), 1e-8)
    max_change = np.max(np.abs(current - previous) / denom)
    return max_change < threshold, max_change
```

---

## 7. 完整文件结构

```
project/
├── requirements.txt
├── configs/
│   └── config.py              # 所有超参数集中管理
├── utils/
│   ├── memory.py              # 内存监控和清理工具
│   ├── dpo_utils.py           # compute_dpo_loss_single, get_log_probs
│   └── data_utils.py          # 数据加载和格式化
├── stage1_setup/
│   ├── prepare_data.py        # 下载数据、采样、保存 JSON
│   └── train_sft.py           # SFT 训练
├── stage2_tif/
│   ├── train_dpo.py           # DPO 训练（训练集和验证集各一次）
│   ├── compute_tif.py         # 计算 IF 分数
│   └── compute_lossdiff_irm.py # 计算 LossDiff 和 IRM
├── stage3_shapley/
│   ├── game.py                # PreferenceDPOGame 类
│   ├── svarm.py               # Stratified SVARM 实现（或封装仓库代码）
│   └── compute_shapley.py     # 主脚本：运行 SVARM 计算 Shapley Value
├── stage4_analysis/
│   └── compare.py             # 对比分析和可视化
└── outputs/                   # 所有输出文件
    ├── data/                  # 采样后的数据集 JSON
    ├── checkpoints/           # SFT 和 DPO 的 checkpoint
    ├── scores/                # IF、LossDiff、IRM、Shapley 分数
    └── figures/               # 图表
```

---

## 8. configs/config.py 的内容

```python
"""所有超参数集中管理。修改实验设置只需改这一个文件。"""

# 随机种子
SEED = 42

# 模型
MODEL_NAME = "EleutherAI/pythia-410m"

# LoRA
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["query_key_value"]  # Pythia 特有

# 数据规模
N_SFT_SAMPLES = 10000       # SFT 训练数据量
N_TRAIN = 200                # 偏好训练集大小
N_VAL = 100                  # 偏好验证集大小
N_TEST = 100                 # 偏好测试集大小

# SFT 训练
SFT_EPOCHS = 1
SFT_BATCH_SIZE = 1
SFT_GRAD_ACCUM = 8
SFT_LR = 2e-4

# DPO 训练
DPO_EPOCHS = 1
DPO_BATCH_SIZE = 1
DPO_GRAD_ACCUM = 4
DPO_LR = 5e-5
DPO_BETA = 0.1              # KL 惩罚系数
MAX_LENGTH = 512             # 序列最大长度
MAX_PROMPT_LENGTH = 256

# TIF
TIF_PERCENTILE_SMALL = 10   # 截断下界百分位
TIF_PERCENTILE_LARGE = 90   # 截断上界百分位

# Shapley
SHAPLEY_MAX_BUDGET = 500     # value function 评估次数硬上限
SHAPLEY_CONVERGENCE_WINDOW = 10
SHAPLEY_CONVERGENCE_THRESHOLD = 0.02
SHAPLEY_CHECK_INTERVAL = 10  # 每多少次检查一次收敛
SHAPLEY_CHECKPOINT_INTERVAL = 20  # 每多少次保存一次中间结果

# 路径
OUTPUT_DIR = "./outputs"
DATA_DIR = "./outputs/data"
CHECKPOINT_DIR = "./outputs/checkpoints"
SCORES_DIR = "./outputs/scores"
FIGURES_DIR = "./outputs/figures"
```

---

## 9. utils/memory.py 的内容

```python
"""内存监控和清理工具。16GB RAM 下必须严格使用。"""

import gc
import os
import psutil
import torch

def get_memory_usage():
    """返回当前 RAM 和 VRAM 使用量（GB）"""
    process = psutil.Process(os.getpid())
    ram_gb = process.memory_info().rss / 1024**3
    vram_gb = torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0
    vram_reserved_gb = torch.cuda.memory_reserved() / 1024**3 if torch.cuda.is_available() else 0
    return ram_gb, vram_gb, vram_reserved_gb

def log_memory(prefix=""):
    """打印当前内存使用"""
    ram, vram, vram_res = get_memory_usage()
    print(f"[MEM {prefix}] RAM: {ram:.2f}GB | VRAM alloc: {vram:.2f}GB | VRAM reserved: {vram_res:.2f}GB")

def cleanup():
    """强制内存清理"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def check_ram_limit(limit_gb=13.0):
    """如果 RAM 超过限制，打印警告"""
    ram, _, _ = get_memory_usage()
    if ram > limit_gb:
        print(f"⚠️ WARNING: RAM usage {ram:.2f}GB exceeds limit {limit_gb}GB!")
        return True
    return False
```

---

## 10. 进度条规范

所有耗时操作必须使用 `tqdm` 进度条，并在 postfix 中显示内存使用。模板：

```python
from tqdm import tqdm
from utils.memory import get_memory_usage

pbar = tqdm(total=N, desc="[阶段] 任务名称", unit="条")
for i in range(N):
    # ... 做事 ...
    ram, vram, _ = get_memory_usage()
    pbar.set_postfix(RAM=f"{ram:.1f}G", VRAM=f"{vram:.1f}G", loss=f"{loss:.4f}")
    pbar.update(1)
pbar.close()
```

---

## 11. 执行顺序

1. `pip install -r requirements.txt`
2. `python stage1_setup/prepare_data.py`  → 产出 `outputs/data/*.json`
3. `python stage1_setup/train_sft.py`  → 产出 `outputs/checkpoints/sft/`
4. `python stage2_tif/train_dpo.py`  → 产出 `outputs/checkpoints/dpo_train/` 和 `dpo_val/`
5. `python stage2_tif/compute_tif.py`  → 产出 `outputs/scores/if_scores.json`
6. `python stage2_tif/compute_lossdiff_irm.py`  → 产出 `outputs/scores/lossdiff_scores.json` 和 `irm_scores.json`
7. `python stage3_shapley/compute_shapley.py`  → 产出 `outputs/scores/shapley_values.json`
8. `python stage4_analysis/compare.py`  → 产出 `outputs/figures/*.png` 和 `outputs/report.md`

**阶段一和阶段二请实际运行。阶段三和阶段四只创建代码文件。**

---

## 12. 常见错误及解决方案

| 错误 | 原因 | 解决 |
|------|------|------|
| `RuntimeError: CUDA out of memory` | 序列太长或 batch_size > 1 | 减小 `MAX_LENGTH` 到 384；确认 `batch_size=1` |
| `Killed`（进程被 OS 杀死） | RAM 超过 16GB | 确保每步后调用 `cleanup()`；用子进程隔离 Shapley 评估 |
| `KeyError: 'query_key_value'` | LoRA target module 名称不对 | 打印 `model.named_modules()` 查看实际层名 |
| `ValueError: text must be str` | DPO 数据格式错误 | chosen/rejected 必须是字符串而非 messages 列表 |
| `tokenizer has no pad_token` | Pythia 无默认 pad token | 设 `tokenizer.pad_token = tokenizer.eos_token` |
| 梯度全为零 | model.eval() 模式或 no_grad | 确保 model.train()；不要在 torch.no_grad() 里做 backward |
| LoRA 参数找不到梯度 | adapter 未启用 | 确认 `model.enable_adapter_layers()` |