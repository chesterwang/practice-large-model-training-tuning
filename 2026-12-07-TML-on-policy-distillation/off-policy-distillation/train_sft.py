#!/usr/bin/env python3
"""Supervised fine-tuning (SFT) of Qwen3-8B-Base on OpenThoughts3 with TRL.

OpenThoughts3 conversations are rendered into Qwen's ChatML format manually
because the *base* checkpoint ships without a chat template. Training uses
completion-only loss: only the final assistant turn contributes to the loss.

Examples:
    # Single GPU + LoRA
    uv sync
    uv run python train_sft.py --use-lora

    # QLoRA on a single GPU with limited VRAM
    uv sync --extra qlora
    uv run python train_sft.py --use-lora --load-in-4bit

    # Full fine-tuning on 8 GPUs with DeepSpeed ZeRO-3
    uv sync --extra deepspeed
    uv run accelerate launch --num_processes 8 train_sft.py \
        --deepspeed configs/deepspeed_zero3.json

    # Quick debugging on a small subset
    uv run python train_sft.py --use-lora --max-samples 1000

Users in mainland China may need:
    export HF_ENDPOINT=https://hf-mirror.com
"""

from __future__ import annotations

import argparse
import logging
import os
from typing import Any

import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl.trainer.sft_config import SFTConfig
from trl.trainer.sft_trainer import SFTTrainer

DATASET_ID = "open-thoughts/OpenThoughts3-1.2M"
MODEL_ID = "Qwen/Qwen3-8B-Base"

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
VALID_ROLES = {"system", "user", "assistant"}
ROLE_ALIASES = {"human": "user", "gpt": "assistant"}

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

logger = logging.getLogger("sft")


def setup_logging() -> None:
    """Configure logging as: timestamp with timezone, file:line, level, message."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(filename)s:%(lineno)d %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S %Z",
    )


def is_main_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SFT Qwen3-8B-Base on OpenThoughts3 with TRL",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model and dataset
    parser.add_argument("--model-name-or-path", default=MODEL_ID, help="HF model id or local path")
    parser.add_argument("--dataset-name", default=DATASET_ID, help="HF dataset id or local path")
    parser.add_argument("--dataset-config", default=None, help="Dataset config name, if any")
    parser.add_argument("--dataset-split", default="train", help="Dataset split to train on")
    parser.add_argument(
        "--sources",
        default=None,
        help="Comma-separated 'source' values to keep, e.g. 'OpenR1-Math,OpenR1-Code'",
    )
    parser.add_argument("--max-samples", type=int, default=None, help="Use only the first N samples")
    parser.add_argument(
        "--dataset-num-proc",
        type=int,
        default=max(1, (os.cpu_count() or 2) // 2),
        help="Processes used for dataset map/filter",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/qwen3-8b-openthoughts3-sft",
        help="Directory for checkpoints and the final model",
    )

    # Sequence and optimization
    parser.add_argument("--max-length", type=int, default=8192, help="Max sequence length (prompt + completion)")
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Learning rate; defaults to 2e-5 for full fine-tuning and 2e-4 for LoRA",
    )
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--lr-scheduler-type", default="cosine")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--packing", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--attn-implementation",
        choices=["sdpa", "flash_attention_2", "eager"],
        default="sdpa",
        help="Attention backend passed to from_pretrained (flash_attention_2 needs the flash-attn package)",
    )
    parser.add_argument("--report-to", default="none", help="Trainer reporting integration, e.g. 'none' or 'wandb'")
    parser.add_argument("--deepspeed", default=None, help="Path to a DeepSpeed config JSON")
    parser.add_argument("--resume-from-checkpoint", default=None, help="Checkpoint path or 'True' for the latest")
    parser.add_argument("--dataloader-num-workers", type=int, default=4)

    # LoRA / QLoRA
    parser.add_argument("--use-lora", action="store_true", help="Enable LoRA (needed for QLoRA too)")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        default="all-linear",
        help="'all-linear' or a comma-separated list of module names",
    )
    parser.add_argument("--load-in-4bit", action="store_true", help="Load the model in 4-bit (QLoRA); implies --use-lora")

    return parser.parse_args(argv)


def extract_messages(example: dict[str, Any]) -> list[dict[str, str]] | None:
    """Normalize one OpenThoughts3 record into a role/content message list."""
    raw_turns = example.get("conversations") or example.get("messages") or []
    messages: list[dict[str, str]] = []

    system = str(example.get("system") or "").strip()
    if system:
        messages.append({"role": "system", "content": system})

    for turn in raw_turns:
        role = turn.get("role") or turn.get("from")
        content = turn.get("content")
        if content is None:
            content = turn.get("value")
        if role is None or content is None:
            return None

        role = ROLE_ALIASES.get(role, role)
        content = str(content).strip()
        if role not in VALID_ROLES or not content:
            continue
        messages.append({"role": role, "content": content})

    # Fallback for variants that store a flat problem/response pair
    if not messages:
        problem = str(example.get("problem") or "").strip()
        response = str(example.get("response") or "").strip()
        if problem and response:
            messages = [
                {"role": "user", "content": problem},
                {"role": "assistant", "content": response},
            ]

    return messages or None


def render_turn(message: dict[str, str]) -> str:
    return f"{IM_START}{message['role']}\n{message['content']}{IM_END}\n"


def to_prompt_completion(example: dict[str, Any]) -> dict[str, str | None]:
    """Build a ChatML prompt/completion pair; only the last assistant turn is supervised."""
    messages = extract_messages(example)
    if not messages or messages[-1]["role"] != "assistant":
        return {"prompt": None, "completion": None}

    prompt = "".join(render_turn(message) for message in messages[:-1])
    prompt += f"{IM_START}assistant\n"
    completion = f"{messages[-1]['content']}{IM_END}\n"
    return {"prompt": prompt, "completion": completion}


def build_train_dataset(args: argparse.Namespace) -> Dataset:
    load_kwargs: dict[str, Any] = {"split": args.dataset_split}
    if args.dataset_config:
        dataset = load_dataset(args.dataset_name, args.dataset_config, **load_kwargs)
    else:
        dataset = load_dataset(args.dataset_name, **load_kwargs)

    if is_main_process():
        logger.info("Loaded %s: %d rows, columns=%s", args.dataset_name, len(dataset), dataset.column_names)

    if args.sources:
        wanted = {source.strip() for source in args.sources.split(",") if source.strip()}
        dataset = dataset.filter(lambda row: row.get("source") in wanted, num_proc=args.dataset_num_proc)
        if is_main_process():
            logger.info("Kept %d rows from sources %s", len(dataset), sorted(wanted))

    if args.max_samples is not None:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))
        if is_main_process():
            logger.info("Sub-sampled to first %d rows", len(dataset))

    dataset = dataset.map(
        to_prompt_completion,
        remove_columns=dataset.column_names,
        num_proc=args.dataset_num_proc,
        desc="Rendering ChatML prompt/completion",
    )

    num_before = len(dataset)
    dataset = dataset.filter(
        lambda row: row["prompt"] is not None,
        num_proc=args.dataset_num_proc,
        desc="Dropping malformed samples",
    )
    if is_main_process():
        logger.info("Dropped %d malformed samples, %d remain", num_before - len(dataset), len(dataset))

    if len(dataset) == 0:
        raise RuntimeError("No usable training samples after preprocessing; check the dataset schema and filters")
    return dataset


def load_tokenizer(args: argparse.Namespace) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # The manual ChatML rendering relies on these special tokens being present
    for token in (IM_START, IM_END):
        if tokenizer.convert_tokens_to_ids(token) == tokenizer.unk_token_id:
            raise ValueError(f"Tokenizer {args.model_name_or_path!r} is missing required ChatML token {token!r}")
    return tokenizer


def load_model(args: argparse.Namespace) -> AutoModelForCausalLM:
    model_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "attn_implementation": args.attn_implementation,
    }
    if args.load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    if is_main_process():
        logger.info("Loading model %s", args.model_name_or_path)
    return AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **model_kwargs)


def build_peft_config(args: argparse.Namespace) -> LoraConfig | None:
    if not args.use_lora:
        return None

    if args.lora_target_modules == "all-linear":
        target_modules: str | list[str] = "all-linear"
    else:
        target_modules = [name.strip() for name in args.lora_target_modules.split(",") if name.strip()]

    return LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    args = parse_args(argv)

    if args.load_in_4bit and not args.use_lora:
        logger.warning("--load-in-4bit requires LoRA; enabling --use-lora automatically")
        args.use_lora = True
    if not torch.cuda.is_available():
        logger.warning("CUDA is not available; training will be extremely slow")
    elif args.bf16 and not torch.cuda.is_bf16_supported():
        logger.warning("This GPU does not support bf16; consider --no-bf16")

    tokenizer = load_tokenizer(args)
    train_dataset = build_train_dataset(args)
    model = load_model(args)
    peft_config = build_peft_config(args)

    learning_rate = args.learning_rate
    if learning_rate is None:
        learning_rate = 2e-4 if args.use_lora else 2e-5

    sft_config = SFTConfig(
        output_dir=args.output_dir,
        max_length=args.max_length,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=learning_rate,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        packing=args.packing,
        completion_only_loss=True,
        dataset_num_proc=args.dataset_num_proc,
        dataloader_num_workers=args.dataloader_num_workers,
        seed=args.seed,
        report_to=args.report_to,
        deepspeed=args.deepspeed,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    if hasattr(trainer.model, "print_trainable_parameters"):
        trainer.model.print_trainable_parameters()

    if is_main_process():
        logger.info(
            "Starting SFT: model=%s samples=%d max_length=%d batch=%d x %d grad_accum lr=%g lora=%s packing=%s",
            args.model_name_or_path,
            len(train_dataset),
            args.max_length,
            args.per_device_train_batch_size,
            args.gradient_accumulation_steps,
            learning_rate,
            args.use_lora,
            args.packing,
        )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    if is_main_process():
        logger.info("Training finished; model saved to %s", args.output_dir)


if __name__ == "__main__":
    main()
