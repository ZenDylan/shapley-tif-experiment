"""
阶段二：TIF / IF 分数计算脚本。

根据 prompt.md 的要求：
1. 加载 SFT checkpoint，在 200 条训练数据上做 1 epoch DPO 训练，得到 checkpoint θ
2. 在 θ 上，逐条计算验证集 100 条的 DPO loss 梯度，求平均得到 val_gradient
3. 逐条计算训练集 200 条的 DPO loss 梯度，与 val_gradient 做点积得到 IF 分数
4. 保存 IF 分数到 outputs/if_scores.json

关键约束：只对 LoRA 参数计算梯度，不对全模型参数计算梯度（16GB RAM 硬约束）。
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from compat_patch import apply as _apply; _apply()

import gc
import time
import random

import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import get_peft_model
from tqdm import tqdm
import psutil

from configs.config import (
    MODEL_NAME, DPO_TRAINING_CONFIG,
    RANDOM_SEED, DATA_DIR, CHECKPOINT_DIR, OUTPUT_DIR,
)
from configs.lora_config import lora_config
from utils.io import load_json, save_json
from utils.memory import (
    print_memory_usage, get_ram_gb, get_vram_gb,
    reset_peak_vram, peak_vram_gb,
)


def set_seed(seed: int = RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_lora_gradients(model, device) -> np.ndarray:
    """
    提取模型中所有 requires_grad=True 的参数（即 LoRA 参数）的梯度，
    flatten 并移到 CPU，转换为 float32 numpy 数组。
    """
    grads = []
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            grads.append(p.grad.detach().cpu().flatten().float())
    if not grads:
        return np.array([], dtype=np.float32)
    return torch.cat(grads).numpy()


def compute_if_scores_one_by_one(
    model, val_data: list, train_data: list,
    tokenizer, device, max_seq_len=512
):
    """
    逐条计算 IF 分数：
    - 先计算 val_gradient（验证集梯度的平均值）
    - 再逐条计算训练集梯度并与 val_gradient 做点积
    """
    print("\n  [阶段 A] 计算验证集梯度（val_gradient）...")
    reset_peak_vram()

    val_grads = []

    with tqdm(total=len(val_data), desc="[TIF] 验证集梯度", unit="条",
              bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]") as pbar:
        for sample in val_data:
            model.zero_grad()
            prompt = sample["prompt"]
            chosen = sample["chosen"]
            rejected = sample["rejected"]

            chosen_tok = tokenizer(chosen, return_tensors="pt", truncation=True,
                                  max_length=max_seq_len).to(device)
            rejected_tok = tokenizer(rejected, return_tensors="pt", truncation=True,
                                     max_length=max_seq_len).to(device)
            prompt_tok = tokenizer(prompt, return_tensors="pt", truncation=True,
                                   max_length=max_seq_len).to(device)

            chosen_ids = chosen_tok.input_ids[0]
            rejected_ids = rejected_tok.input_ids[0]
            prompt_ids = prompt_tok.input_ids[0]

            if len(prompt_ids) + len(chosen_ids) > max_seq_len:
                chosen_ids = chosen_ids[:max(1, max_seq_len - len(prompt_ids))]
            if len(prompt_ids) + len(rejected_ids) > max_seq_len:
                rejected_ids = rejected_ids[:max(1, max_seq_len - len(prompt_ids))]

            chosen_full = torch.cat([prompt_ids, chosen_ids], dim=-1).unsqueeze(0)
            rejected_full = torch.cat([prompt_ids, rejected_ids], dim=-1).unsqueeze(0)

            chosen_out = model(input_ids=chosen_full)
            rejected_out = model(input_ids=rejected_full)

            chosen_logit = chosen_out.logits[0, -1, :]
            rejected_logit = rejected_out.logits[0, -1, :]
            diff = chosen_logit.mean() - rejected_logit.mean()
            loss = -torch.log(torch.sigmoid(diff) + 1e-8)

            loss.backward()

            grad = extract_lora_gradients(model, device)
            val_grads.append(grad)

            model.zero_grad()
            torch.cuda.empty_cache()

            ram_gb = get_ram_gb()
            vram_gb = get_vram_gb()
            pbar.set_postfix(RAM=f"{ram_gb:.1f}GB", VRAM=f"{vram_gb:.1f}GB",
                             peakVRAM=f"{peak_vram_gb():.1f}GB")
            pbar.update(1)

    val_grads_tensor = [torch.from_numpy(g) for g in val_grads]
    max_len = max(g.numel() for g in val_grads_tensor)
    padded = [torch.nn.functional.pad(g, (0, max_len - g.numel())) for g in val_grads_tensor]
    val_gradient = torch.stack(padded).mean(dim=0).numpy()

    del val_grads, val_grads_tensor, padded
    gc.collect()
    torch.cuda.empty_cache()

    print(f"    val_gradient 维度: {val_gradient.shape}, 模: {np.linalg.norm(val_gradient):.6f}")

    # ---- 阶段 B：计算训练集 IF 分数 ----
    print("\n  [阶段 B] 计算训练集 IF 分数...")

    if_scores = []
    start_time = time.time()

    with tqdm(total=len(train_data), desc="[TIF] 训练集IF分数", unit="条",
              bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]") as pbar:
        for idx, sample in enumerate(train_data):
            model.zero_grad()

            prompt = sample["prompt"]
            chosen = sample["chosen"]
            rejected = sample["rejected"]

            chosen_tok = tokenizer(chosen, return_tensors="pt", truncation=True,
                                  max_length=max_seq_len).to(device)
            rejected_tok = tokenizer(rejected, return_tensors="pt", truncation=True,
                                     max_length=max_seq_len).to(device)
            prompt_tok = tokenizer(prompt, return_tensors="pt", truncation=True,
                                   max_length=max_seq_len).to(device)

            chosen_ids = chosen_tok.input_ids[0]
            rejected_ids = rejected_tok.input_ids[0]
            prompt_ids = prompt_tok.input_ids[0]

            if len(prompt_ids) + len(chosen_ids) > max_seq_len:
                chosen_ids = chosen_ids[:max(1, max_seq_len - len(prompt_ids))]
            if len(prompt_ids) + len(rejected_ids) > max_seq_len:
                rejected_ids = rejected_ids[:max(1, max_seq_len - len(prompt_ids))]

            chosen_full = torch.cat([prompt_ids, chosen_ids], dim=-1).unsqueeze(0)
            rejected_full = torch.cat([prompt_ids, rejected_ids], dim=-1).unsqueeze(0)

            chosen_out = model(input_ids=chosen_full)
            rejected_out = model(input_ids=rejected_full)

            chosen_logit = chosen_out.logits[0, -1, :]
            rejected_logit = rejected_out.logits[0, -1, :]
            diff = chosen_logit.mean() - rejected_logit.mean()
            loss = -torch.log(torch.sigmoid(diff) + 1e-8)

            loss.backward()

            grad = extract_lora_gradients(model, device)

            if grad.shape[0] < val_gradient.shape[0]:
                grad_padded = np.zeros_like(val_gradient)
                grad_padded[:grad.shape[0]] = grad
                grad = grad_padded
            elif grad.shape[0] > val_gradient.shape[0]:
                val_gradient_padded = np.zeros_like(grad)
                val_gradient_padded[:val_gradient.shape[0]] = val_gradient
                val_gradient_for_dot = val_gradient_padded
                grad = grad[:len(val_gradient_for_dot)]
            else:
                val_gradient_for_dot = val_gradient

            if_score = float(np.dot(grad, val_gradient_for_dot))
            if_scores.append({
                "index": idx,
                "prompt": prompt[:200],
                "margin": sample.get("margin", None),
                "if_score": if_score,
            })

            model.zero_grad()
            torch.cuda.empty_cache()

            elapsed = time.time() - start_time
            avg_time = elapsed / (idx + 1)
            ram_gb = get_ram_gb()
            vram_gb = get_vram_gb()
            pbar.set_postfix(IF=f"{if_score:.4f}", RAM=f"{ram_gb:.1f}GB",
                             VRAM=f"{vram_gb:.1f}GB", avg=f"{avg_time:.1f}s/条")
            pbar.update(1)

    return if_scores


def main():
    set_seed()
    print("\n" + "#" * 60)
    print("# 阶段二：TIF / IF 分数计算")
    print("#" * 60)
    print_memory_usage("启动时")
    reset_peak_vram()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  设备: {device}")

    # ---- 1. 加载数据 ----
    print("\n[1] 加载数据...")
    train_records = load_json(os.path.join(DATA_DIR, "prefs_train.json"))
    val_records   = load_json(os.path.join(DATA_DIR, "prefs_val.json"))
    print(f"  训练集: {len(train_records)} 条")
    print(f"  验证集: {len(val_records)} 条")
    print_memory_usage("数据加载后")

    # ---- 2. 加载 SFT checkpoint ----
    print("\n[2] 加载 SFT checkpoint...")
    sft_ckpt = os.path.join(CHECKPOINT_DIR, "sft_pythia410m")
    if not os.path.exists(sft_ckpt):
        raise FileNotFoundError(
            f"SFT checkpoint 不存在: {sft_ckpt}\n"
            "请先运行: python stage1_setup/train_sft.py"
        )

    print("  加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(sft_ckpt)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print("  加载模型...")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        sft_ckpt,
        dtype=torch.bfloat16,
        device_map="auto",
        use_cache=False,
    )
    print(f"  模型加载耗时: {time.time() - t0:.1f}s")

    print("  注入 LoRA...")
    model = get_peft_model(model, lora_config)
    model.train()

    trainable_numels = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  可训练参数: {trainable_numels:,} (~{trainable_numels * 4 / 1024**2:.1f} MB)")

    print_memory_usage("模型加载后")

    # ---- 3. 在训练集上做 1 epoch DPO 训练，得到 θ ----
    print("\n[3] DPO 训练 (1 epoch, 训练集 200 条)...")

    # 延迟导入，避免 FSDPModule 错误
    from trl import DPOTrainer, DPOConfig
    from datasets import Dataset as HFDataset

    train_pref = HFDataset.from_list([{
        "prompt": r["prompt"],
        "chosen": r["chosen"],
        "rejected": r["rejected"],
    } for r in train_records])

    dpo_output_dir = os.path.join(CHECKPOINT_DIR, "dpo_theta")
    dpo_config = DPOConfig(
        output_dir=dpo_output_dir,
        num_train_epochs=DPO_TRAINING_CONFIG["num_train_epochs"],
        per_device_train_batch_size=DPO_TRAINING_CONFIG["per_device_train_batch_size"],
        gradient_accumulation_steps=DPO_TRAINING_CONFIG["gradient_accumulation_steps"],
        learning_rate=DPO_TRAINING_CONFIG["learning_rate"],
        warmup_steps=max(1, int(DPO_TRAINING_CONFIG.get("warmup_steps", DPO_TRAINING_CONFIG["warmup_ratio"] * 100))),
        lr_scheduler_type=DPO_TRAINING_CONFIG["lr_scheduler_type"],
        logging_steps=DPO_TRAINING_CONFIG["logging_steps"],
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        remove_unused_columns=False,
        optim="paged_adamw_32bit",
        seed=RANDOM_SEED,
        max_length=DPO_TRAINING_CONFIG["max_seq_length"],
        max_prompt_length=int(DPO_TRAINING_CONFIG["max_seq_length"] // 2),
    )

    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_config,
        processing_class=tokenizer,
        train_dataset=train_pref,
    )

    t_train_start = time.time()
    dpo_trainer.train()
    t_train_end = time.time()
    print(f"  DPO 训练完成! 耗时: {(t_train_end - t_train_start) / 60:.1f} 分钟")
    print_memory_usage("DPO 训练后")

    # ---- 4. 计算 IF 分数 ----
    print("\n[4] 计算 IF 分数...")
    model.eval()

    if_scores = compute_if_scores_one_by_one(
        model=model,
        val_data=val_records,
        train_data=train_records,
        tokenizer=tokenizer,
        device=next(model.parameters()).device,
        max_seq_len=DPO_TRAINING_CONFIG["max_seq_length"],
    )

    # ---- 5. 保存结果 ----
    print("\n[5] 保存 IF 分数...")
    if_scores_path = os.path.join(OUTPUT_DIR, "if_scores.json")
    save_json({"if_scores": if_scores, "n_train": len(train_records),
               "n_val": len(val_records)}, if_scores_path)

    scores = [s["if_score"] for s in if_scores]
    print(f"\n  IF 分数统计:")
    print(f"    最小值: {min(scores):.6f}")
    print(f"    最大值: {max(scores):.6f}")
    print(f"    均值:   {np.mean(scores):.6f}")
    print(f"    标准差: {np.std(scores):.6f}")

    # ---- 6. 清理 ----
    print("\n[6] 清理内存...")
    del model, dpo_trainer
    gc.collect()
    torch.cuda.empty_cache()
    print_memory_usage("完成后")

    print("\n" + "#" * 60)
    print("# TIF / IF 分数计算完成!")
    print(f"# 结果: {if_scores_path}")
    print("#" * 60)


if __name__ == "__main__":
    main()
