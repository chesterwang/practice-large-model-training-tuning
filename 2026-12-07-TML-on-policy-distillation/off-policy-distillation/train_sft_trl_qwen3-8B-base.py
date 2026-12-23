import json
import os
import time
from datetime import datetime
from pathlib import Path

# PyArrow's default jemalloc memory pool can hang/spin in forked workers
# (datasets.map(num_proc=...)) and in threaded parquet reads here; the system
# allocator is fork-safe. Must be set before pyarrow is imported.
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
# Keep datasets cache on local disk; the default ~/.cache/huggingface path is a
# symlink to autodl-fs, which is extremely slow for datasets.map writes.
os.environ.setdefault("HF_DATASETS_CACHE", "/root/autodl-tmp/hf_datasets_cache")

import numpy as np
import torch
from accelerate import PartialState
from transformers import AutoTokenizer, TrainerCallback, TrainerControl, TrainerState, TrainingArguments
from trl.data_utils import is_conversational, maybe_convert_to_chatml
from trl.trainer.sft_trainer import SFTTrainer
from trl.trainer.sft_config import SFTConfig
from datasets import load_dataset


ROLE_MAP = {"human": "user", "gpt": "assistant"}

def normalize_roles(example):
    # OpenThoughts3 uses ShareGPT roles (human/gpt); Qwen chat template only
    # renders user/system/assistant/tool, so map them before tokenization.
    # Convert directly to ChatML (messages/role/content) so TRL doesn't need
    # an extra conversion pass over the dataset.
    example["messages"] = [
        {"role": ROLE_MAP.get(m["from"], m["from"]), "content": m["value"]}
        for m in example.pop("conversations")
    ]
    return example


def keep_complete_answer(example):
    # Keep examples whose reasoning is closed and ends with a \\boxed answer.
    # Incomplete traces (no </think>) have no final answer and hurt AIME eval.
    assistant = next(
        (m["content"] for m in reversed(example["messages"]) if m["role"] == "assistant"), ""
    )
    if "</think>" not in assistant:
        return False
    return "\\boxed" in assistant.rsplit("</think>", 1)[-1]


class GPUMemoryCallback(TrainerCallback):
    """Print GPU memory usage every N optimizer steps."""

    def __init__(self, every_n_steps: int = 50):
        self.every_n_steps = every_n_steps

    def on_step_end(self, args, state, control, **kwargs):
        # Skip silently when running on CPU
        if not torch.cuda.is_available():
            return
        if state.global_step % self.every_n_steps != 0:
            return

        device = torch.cuda.current_device()
        allocated = torch.cuda.memory_allocated(device) / 1024**3
        reserved = torch.cuda.memory_reserved(device) / 1024**3
        total = torch.cuda.get_device_properties(device).total_memory / 1024**3
        print(
            f"[step {state.global_step}] GPU mem: "
            f"allocated={allocated:.2f} GiB, reserved={reserved:.2f} GiB, total={total:.2f} GiB",
            flush=True,
        )

class GPUMemoryPeakCallback(TrainerCallback):
    """Print GPU memory usage every N optimizer steps."""

    def __init__(self, every_n_steps: int = 50):
        self.every_n_steps = every_n_steps

    def on_step_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        torch.cuda.reset_peak_memory_stats()
        return super().on_step_begin(args, state, control, **kwargs)

    def on_step_end(self, args, state, control, **kwargs):
        # Skip silently when running on CPU
        if not torch.cuda.is_available():
            return
        if state.global_step % self.every_n_steps != 0:
            return

        # 峰值显存
        peak_allocated = torch.cuda.max_memory_allocated() / 1024**3
        peak_reserved = torch.cuda.max_memory_reserved() / 1024**3

        print(f"Peak Allocated: {peak_allocated:.2f} GB "
              f"Peak Reserved:  {peak_reserved:.2f} GB ",
              flush=True
              )


class TokenLengthStatsCallback(TrainerCallback):
    """Print token-length statistics of the raw training dataset at training start.

    Computes lengths on the raw dataset so the distribution is not clipped by `max_length`
    truncation.
    """

    def __init__(self, dataset, tokenizer, num_proc: int = 8):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.num_proc = num_proc

    def on_train_begin(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        tokenizer = self.tokenizer

        def _token_length(example, tokenizer):
            tools = example.get("tools")
            tools = json.loads(tools) if isinstance(tools, str) else tools
            if "conversations" in example:  # ShareGPT format -> ChatML
                example = maybe_convert_to_chatml(example)
            if is_conversational(example):
                messages = example.get("messages")
                if messages is None:  # prompt-completion in conversational format
                    messages = example["prompt"] + example["completion"]
                input_ids = tokenizer.apply_chat_template(
                    messages,
                    tools=tools,
                    tokenize=True,
                    return_dict=False,  # transformers 5.x defaults to True -> BatchEncoding
                    add_generation_prompt=False,
                    **example.get("chat_template_kwargs", {}),
                )
            else:
                text = example.get("text")
                if text is None:  # prompt-completion in plain text format
                    text = example["prompt"] + example["completion"]
                input_ids = tokenizer(text)["input_ids"]
            return {"length": len(input_ids)}

        print("Computing token length statistics for the training dataset ...", flush=True)
        start = time.time()
        length_dataset = self.dataset.map(
            _token_length,
            fn_kwargs={"tokenizer": tokenizer},
            remove_columns=self.dataset.column_names,
            num_proc=self.num_proc,
            desc="Computing token lengths",
        )
        lengths = np.asarray(length_dataset["length"], dtype=np.int64)
        if lengths.size == 0:
            print("Training dataset is empty, skipping length statistics.", flush=True)
            return
        mean_length = float(lengths.mean())
        p10, p25, p50, p75, p90 = (round(float(value)) for value in np.percentile(lengths, [10, 25, 50, 75, 90]))
        print(
            f"Token length stats (n={lengths.size}): mean={mean_length:.1f}, p10={p10}, p25={p25}, p50={p50}, p75={p75}, p90={p90} "
            f"(took {time.time() - start:.1f}s)",
            flush=True,
        )


LOGGING_STEPS = 10
STATS_NUM_PROC = 8
# Use a modest fixed worker count for dataset.map: os.cpu_count() can report
# 100+ host cores even when container RAM/CPU quota is much smaller.
DATASET_NUM_PROC = 8


def main():
    # Append the current date as a subdirectory, e.g. .../huggingface-cache/2026-12-08
    run_date = datetime.now().strftime("%Y-%m-%d")
    # 外部存储太慢了，所以换了内部存储目录
    # V100 不支持 文件存储
    #output_dir = Path("/autodl-fs/data/off-policy-distillation/trainer_output") / run_date
    # output_dir = Path("/autodl-fs/data/off-policy-distillation/Qwen3-8B-base-trainer_output") / run_date
    output_dir = Path("/root/autodl-tmp/off-policy-distillation/Qwen3-8B-base-trainer_output") / run_date
    # output_dir = Path("./trainer_output") / run_date

    if not output_dir.exists():
        output_dir.mkdir(parents=True)

    sft_config = SFTConfig(
        bf16=True,
        learning_rate=1e-4,
        output_dir=str(output_dir),
        save_total_limit=1,
        logging_steps=LOGGING_STEPS,
        use_liger_kernel=True,
        # save_strategy='no',
        save_only_model=True, #减少数据盘导出(去除优化器状态等导出数据)，避免存储爆炸
        model_init_kwargs={"dtype": torch.bfloat16, # 关键：否则 TRL 按 fp32 加载
                            # "use_kernels": True
                           "attn_implementation": "kernels-community/flash-attn2",
        }, 
        max_length=16810,
        dataset_num_proc=DATASET_NUM_PROC,  # Parallelize TRL's dataset tokenization
        gradient_accumulation_steps=2,
        per_device_train_batch_size=4,
        num_train_epochs=1,
        deepspeed=str(Path(__file__).resolve().parent / "configs/deepspeed_zero3.json"),
        save_steps=50,
        # activation_checkpointing_kwargs={"every_n_layers":2}
    )

    print("---------------start SFTTrainer", flush=True)

    #ds = load_dataset("trl-lib/Capybara", split="train")
    # ds = load_dataset("/autodl-fs/data/modelscope-datasets/open-thoughts/OpenThoughts3-1.2M", split="train")
    # Only the main process builds the map cache; other ranks wait here and
    # then load the cached shards directly (avoids concurrent writes to the
    # same datasets cache files from multiple ranks).
    state = PartialState()
    with state.main_process_first():
        dataset_path = "/root/autodl-tmp/datasets/OpenThoughts3-1.2M-part50" # dataset_path = "/autodl-fs/data/modelscope-datasets/open-thoughts/OpenThoughts3-1.2M-part0" 
        ds = load_dataset(dataset_path, split="train").map( normalize_roles, num_proc=DATASET_NUM_PROC)
        ds = ds.filter(
            keep_complete_answer,
            num_proc=DATASET_NUM_PROC,
            desc="Filtering complete reasoning traces with \\boxed answers",
        )
        print(f"dataset loaded: {len(ds)} examples after filtering", flush=True)

    # Sample 10% of the dataset for a quicker run; fixed seed keeps it reproducible
    ds = ds.shuffle(seed=42).select(range(len(ds) // 1))

    model_path = "/root/autodl-tmp/Qwen3-8B-base/"
    # model_path = "/autodl-fs/data/modelscope-models/Qwen/Qwen3-8B-base/"
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    trainer = SFTTrainer(
        # model="Qwen/Qwen3-0.6B",
        model=model_path,
        # processing_class=tokenizer,
        train_dataset=ds,
        args=sft_config,
        callbacks=[
                # TokenLengthStatsCallback 建议在单GPU下可以使用，多GPU下会 该函数在rank0执行会使得rank1等待一小会。
                   TokenLengthStatsCallback(ds, tokenizer, num_proc=STATS_NUM_PROC),
                   GPUMemoryCallback(every_n_steps=LOGGING_STEPS),
                   GPUMemoryPeakCallback(every_n_steps=LOGGING_STEPS)
                   ],
    )
    trainer.train()


if __name__ == "__main__":
    main()
