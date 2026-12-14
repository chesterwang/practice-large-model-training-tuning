from datetime import datetime
from pathlib import Path

import torch
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments
from trl.trainer.sft_trainer import SFTTrainer
from trl.trainer.sft_config import SFTConfig
from datasets import load_dataset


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


LOGGING_STEPS=10

sft_config = SFTConfig(
    bf16=True,
    output_dir=str(output_dir),
    save_total_limit=1,
    logging_steps=LOGGING_STEPS,
    use_liger_kernel=True,
    # save_strategy='no',
    save_only_model=True, #减少数据盘导出(去除优化器状态等导出数据)，避免存储爆炸
    model_init_kwargs={"dtype": torch.bfloat16},  # 关键：否则 TRL 按 fp32 加载
)

print("---------------start SFTTrainer",flush=True)

#ds = load_dataset("trl-lib/Capybara", split="train")
ds = load_dataset("/autodl-fs/data/modelscope-datasets/open-thoughts/OpenThoughts3-1.2M", split="train")
# Sample 10% of the dataset for a quicker run; fixed seed keeps it reproducible
ds = ds.shuffle(seed=42).select(range(len(ds) // 1))

trainer = SFTTrainer(
    # model="Qwen/Qwen3-0.6B",
    model="/root/autodl-tmp/Qwen3-8B-base/",
    train_dataset=ds,
    args=sft_config,
    callbacks=[GPUMemoryCallback(every_n_steps=LOGGING_STEPS),
               GPUMemoryPeakCallback(every_n_steps=LOGGING_STEPS)
               ],
)
trainer.train()
