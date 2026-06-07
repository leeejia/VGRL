import argparse
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


# Avoid tokenizers parallelism warning/deadlock risk when dataloader workers fork.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def extract_result_block(text: str) -> Optional[str]:
    if not isinstance(text, str):
        return None
    m = re.search(r"<result>(.*?)</result>", text, re.DOTALL)
    if not m:
        return None
    return m.group(1).strip()


def extract_reasoning_block(text: str) -> Optional[str]:
    if not isinstance(text, str):
        return None
    m = re.search(r"<reasoning>(.*?)</reasoning>", text, re.DOTALL)
    if not m:
        return None
    return m.group(1).strip()


def strip_think_tags(text: str) -> str:
    if not isinstance(text, str):
        return ""
    s = text
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL)
    s = s.replace("<think>", "").replace("</think>", "")
    return s.strip()


def to_cot_output(raw_output: str) -> str:
    """Keep CoT supervision as <reasoning> + <result>, while removing <think> style."""
    clean = strip_think_tags(raw_output)
    reasoning = extract_reasoning_block(clean)
    result = extract_result_block(clean)

    chunks: List[str] = []
    if reasoning is not None and len(reasoning) > 0:
        chunks.append(f"<reasoning>\n{reasoning}\n</reasoning>")
    if result is not None and len(result) > 0:
        chunks.append(f"<result>\n{result}\n</result>")

    if len(chunks) > 0:
        return "\n\n".join(chunks)

    # Fallback: keep cleaned raw output if tags are missing.
    return clean


def build_plain_sft_text(instruction: str, assistant_output: str) -> Tuple[str, str]:
    """Custom non-chat template to avoid learning Qwen chat/<think> style.

    Returns:
      prefix_text: user side text only
      full_text: full sample text (prefix + assistant target)
    """
    prefix = (
        "### Instruction\n"
        f"{instruction.strip()}\n\n"
        "### Response\n"
    )
    full = prefix + assistant_output.strip()
    return prefix, full


@dataclass
class Sample:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor


class TargetOnlySFTDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        tokenizer,
        max_length: int = 4096,
        min_result_pairs: int = 1,
    ):
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.samples: List[Sample] = []

        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            raise ValueError(f"Dataset must be a list, got: {type(data)}")

        kept = 0
        dropped = 0
        for item in data:
            if not isinstance(item, dict):
                dropped += 1
                continue

            instruction = str(item.get("instruction", "")).strip()
            raw_output = str(item.get("output", "")).strip()
            if len(instruction) == 0 or len(raw_output) == 0:
                dropped += 1
                continue

            target_output = to_cot_output(raw_output)
            # Require at least one coordinate pair in target-form output.
            if int(min_result_pairs) > 0:
                n_pairs = len(re.findall(r"\[[^\[\]]+?,[^\[\]]+?\]", target_output))
                if n_pairs < int(min_result_pairs):
                    dropped += 1
                    continue

            # Build plain SFT text without Qwen chat template.
            prefix_text, full_text = build_plain_sft_text(instruction, target_output)

            enc = tokenizer(
                full_text,
                max_length=self.max_length,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )

            input_ids = enc["input_ids"].squeeze(0)
            attention_mask = enc["attention_mask"].squeeze(0)
            labels = input_ids.clone()

            # Mask instruction/prefix tokens in labels; only supervise target output side.
            prefix_enc = tokenizer(prefix_text, return_tensors="pt", truncation=True, max_length=self.max_length)
            user_len = int(prefix_enc["input_ids"].shape[1])
            if user_len > 0:
                labels[: min(user_len, labels.shape[0])] = -100
            labels[attention_mask == 0] = -100

            self.samples.append(
                Sample(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
            )
            kept += 1

        if kept == 0:
            raise ValueError("No valid samples after filtering. Please check dataset format.")

        print(f"[Dataset] loaded={len(data)}, kept={kept}, dropped={dropped}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            "input_ids": s.input_ids,
            "attention_mask": s.attention_mask,
            "labels": s.labels,
        }


def build_model_and_tokenizer(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        device_map="auto",
    )

    if hasattr(model, "config"):
        model.config.use_cache = False

    return model, tokenizer


def attach_lora_dora(model, lora_rank: int, lora_alpha: int, lora_dropout: float):
    # Qwen-compatible target modules.
    target_modules = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]

    peft_cfg = LoraConfig(
        r=int(lora_rank),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
        use_dora=True,
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()
    return model


def parse_args():
    p = argparse.ArgumentParser(description="Target-only LoRA/DoRA SFT for Qwen3-4B")
    p.add_argument(
        "--data_path",
        type=str,
        default="traindataset.json",
    )
    p.add_argument(
        "--model_path",
        type=str,
        default="/home/lijia/code/LLaMA-Factory/models/Qwen/Qwen3-4B",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default="/home/lijia/code/0316_CLHS/model-0318-v1",
    )

    p.add_argument("--max_length", type=int, default=4096)

    p.add_argument("--num_train_epochs", type=float, default=4.0)
    p.add_argument("--per_device_train_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=64)
    p.add_argument("--learning_rate", type=float, default=2e-5)
    p.add_argument("--lr_scheduler_type", type=str, default="cosine")
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--weight_decay", type=float, default=0.01)

    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)

    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--save_steps", type=int, default=200)
    p.add_argument("--save_total_limit", type=int, default=3)
    p.add_argument("--dataloader_num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gradient_checkpointing", action="store_true", default=True)
    p.add_argument("--no_gradient_checkpointing", action="store_false", dest="gradient_checkpointing")

    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    model, tokenizer = build_model_and_tokenizer(args.model_path)
    model = attach_lora_dora(
        model=model,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )

    if bool(args.gradient_checkpointing):
        # PEFT + gradient checkpointing needs input embeddings to require grads,
        # otherwise the checkpointed graph can be detached and backward will fail.
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    train_dataset = TargetOnlySFTDataset(
        data_path=args.data_path,
        tokenizer=tokenizer,
        max_length=args.max_length,
        min_result_pairs=1,
    )

    use_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    use_fp16 = bool(torch.cuda.is_available() and not use_bf16)

    train_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=float(args.num_train_epochs),
        per_device_train_batch_size=int(args.per_device_train_batch_size),
        gradient_accumulation_steps=int(args.gradient_accumulation_steps),
        learning_rate=float(args.learning_rate),
        lr_scheduler_type=str(args.lr_scheduler_type),
        warmup_ratio=float(args.warmup_ratio),
        weight_decay=float(args.weight_decay),
        logging_steps=int(args.logging_steps),
        save_steps=int(args.save_steps),
        save_total_limit=int(args.save_total_limit),
        dataloader_num_workers=int(args.dataloader_num_workers),
        remove_unused_columns=False,
        report_to="none",
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=bool(args.gradient_checkpointing),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=int(args.seed),
        max_grad_norm=1.0,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
    )

    trainer.train()

    # Save LoRA adapter + tokenizer + train args.
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    with open(os.path.join(args.output_dir, "train_args_0318_v1.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    print(f"Training complete. Adapter saved to: {args.output_dir}")
    print("Note: This is CoT training (<reasoning> + <result>) with a plain template (no Qwen chat template),")
    print("      and <think> tags are stripped from supervision targets.")


if __name__ == "__main__":
    main()
