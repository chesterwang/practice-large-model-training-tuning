

## 项目总结

1. 本项目想要实现 [tinker-cookbook/tinker\_cookbook/recipes/distillation at main · thinking-machines-lab/tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/distillation?utm_source=chatgpt.com) 和 [On-Policy Distillation - Thinking Machines Lab](https://thinkingmachines.ai/blog/on-policy-distillation/?utm_source=chatgpt.com#on-policy-distillation--best-of-both-worlds) 中所述的 off-policy-distillation的实验。
2. 微调框架使用 trl，模型使用Qwen3-8B-base 这个预训练模型，微调数据使用功能 OpenThoughts3-1.5M（最终使用了4个 math domain的parquet文件数据）。
3. 开发过程中，对微调训练速度进行了大量优化，并且配置为双卡训练（A800-80G）；并对训练数据完整性、训练策略配置、评测策略都进行了调整。最终在 AIME25 评测上相对于base模型 提升了一倍的准确率 12.5% 提升到了 26.6%. 成功验证了 通过 reasoning trajectory 微调可以是 预训练base模型可以获得 reasoning 能力。


## 启动工作 

准备工作（使用 A800，放弃使用V100，因为V100有很多镜像等多方面的问题）
1. V100 的需要特殊处理pyproject.toml，因为cuda13 不兼容 V100的compute capability.
2. V100 上无法挂载 文件存储，导致无法公用一些模型、数据文件。


```bash
#-------autodl 租用镜像开机、配置环境

#安装uv(大约20秒)
curl -LsSf https://astral.sh/uv/install.sh | sh

#创建必要目录
mkdir /root/workspace
mkdir /autodl-fs/data/huggingface-cache

# 软链接 就不需要管理乱七八糟各种的软件缓存问题了（uv cache没法搞，可能因为跨盘导致性能问题，并且小文件太多了）
ln -s /autodl-fs/data/huggingface-cache ~/.cache/huggingface

# 下载模型和数据集
HF_ENDPOINT=https://hf-mirror.com hf download Qwen/Qwen3-0.6B
HF_ENDPOINT=https://hf-mirror.com hf download Qwen/Qwen3-8B-base
HF_ENDPOINT=https://hf-mirror.com hf download trl-lib/Capybara
HF_ENDPOINT=https://hf-mirror.com hf download open-thoughts/OpenThoughts3-1.2M

#同步代码
bash push_code_to_remote.sh

#构建uv环境
uv sync
```

## 第一次训练实验报告 跑通微调代码

2026-12-09 00:12:21

### 实验报告

实验设置
1. 实验目的： 跑通 off-policy-distillation 微调代码。
2. 微调模型 Qwen/Qwen3-0.6B ， 微调数据集 trl-lib/Capybara。
3. 代码 [train_sft_trl_qwen3-0.6B.py](train_sft_trl_qwen3-0.6B.py)

实验结果
1. 效果：
  - 从下面可以看出 loss 从1.589下降到了 0.7422， mean_token_accuracy 从0.6236 提升到了0.8064。
  - AIME24 测评，推理能力没有增长，accuracy 维持在0%。
2. 性能
  - 使用 liger kernel 明显降低了GPU显存占用（从31G减少到10G），其中主要是降低了模型的最后一层 logits 数据的显存占用（该显存占用比例最高，因为该显存的一个维度是 vocabulary ）。


### 训练过程

```bash
#模型信息
model="Qwen/Qwen3-0.6B"

Qwen3-0.6B has the following features:
Type: Causal Language Models
Training Stage: Pretraining & Post-training
Number of Parameters: 0.6B
Number of Paramaters (Non-Embedding): 0.44B
Number of Layers: 28
Number of Attention Heads (GQA): 16 for Q and 8 for KV
Context Length: 32,768
```

```bash
#微调命令
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 uv run train_sft_trl_qwen3-0.6B.py

#----------显存占用

#下面均为 step 结束之后 进行的统计。

#未使用 liger_kernel之前
step 590] GPU mem: allocated=6.66 GB, reserved=31.32 GB, total=79.25 GB
Peak Allocated: 21.55 GBPeak Reserved:  31.32 GB

#使用 liger_kernel 之后
step 170] GPU mem: allocated=6.66 GB, reserved=10.47 GB, total=79.25 GB
Peak Allocated: 9.76 GB Peak Reserved:  10.47 GB

#----------训练指标
#第一步的loss for step 1
{'loss': '1.589', 'grad_norm': '5.364', 'learning_rate': '1.97e-05', 'num_tokens': '5.762e+04', 'mean_token_accuracy': '0.6236', 'epoch': '0.05051'}


#最后一步的loss for step 589 
{'loss': '0.7422', 'grad_norm': '4.265', 'learning_rate': '1.684e-07', 'num_tokens': '3.303e+06', 'mean_token_accuracy': '0.8064', 'epoch': '2.98'}

#最终统计
{'train_runtime': '2236', 'train_samples_per_second': '2.12', 'train_steps_per_second': '0.266', 'train_loss': '1.114', 'num_tokens': '3.322e+06', 'mean_token_accuracy': '0.788', 'epoch': '3'}
```

### 评估

```bash
# ---------vllm推理引擎评测（放弃）

# 报错信息为 Please install vLLM first: pip install vllm
# 所以 放弃这种方法，因为vllm整个包下载太大了，对于当前的轻量任务不适合
export VLLM_USE_MODELSCOPE=True
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-0.6B-Instruct \
  --served-model-name qwen3 \
  --trust-remote-code \
  --port 8801

# vllm评测脚本
evalscope eval \
 --model qwen3 \
 --api-url http://127.0.0.1:8801/v1 \
 --api-key EMPTY \
 --eval-type openai_api \
 --datasets gsm8k \
 --limit 10
```

```bash
# -----------直接使用evalscope评测

#---------------------- 测试 Qwen/Qwen3-0.6B（准确率为0）
#评测base模型（该模型仅仅经过了预训练）
uv run \
evalscope eval \
 --model /root/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca/ \
 --datasets aime24 \
 --eval-batch-size 2 \
 --limit 5

2026-12-09 20:47:57 - evalscope - INFO: Overall report table:
┌───────────────────┬───────────┬────────────┬──────────┬───────┬───────────┬─────────┐
│ Model             │ Dataset   │ Metric     │ Subset   │   Num │   Correct │ Score   │
├───────────────────┼───────────┼────────────┼──────────┼───────┼───────────┼─────────┤
│ Qwen--Qwen3-0.6B  │ AIME-2024 │ Accuracy ↑ │ default  │     5 │         0 │ 0%      │
└───────────────────┴───────────┴────────────┴──────────┴───────┴───────────┴─────────┘

#--------------评测 qwen3-0.6B 经过 off-policy-distillation 之后的模型 checkpoint
uv run \
evalscope eval \
 --model /autodl-fs/data/off-policy-distillation/trainer_output/2026-12-08/checkpoint-594/  \
 --datasets aime24 \
 --eval-batch-size 2 \
 --limit 5

2026-12-09 20:42:50 - evalscope - INFO: Overall report table:
┌────────────────┬───────────┬────────────┬──────────┬───────┬───────────┬─────────┐
│ Model          │ Dataset   │ Metric     │ Subset   │   Num │   Correct │ Score   │
├────────────────┼───────────┼────────────┼──────────┼───────┼───────────┼─────────┤
│ checkpoint-594 │ AIME-2024 │ Accuracy ↑ │ default  │     5 │         0 │ 0%      │
└────────────────┴───────────┴────────────┴──────────┴───────┴───────────┴─────────┘
```


## 第二次训练实验报告 模型和数据替换为正式模型和正式数据

### 实验报告

实验设置
1. 实验目的： 正式验证 off-policy-distillation 的推理能力蒸馏效果。
2. 微调模型 Qwen3-8B-Base ， 微调数据集 [open-thoughts/OpenThoughts3-1.2M](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M) 中的部分数据。
3. 

实验结果
1. 效果：
  - 从下面可以看出 loss 从1.589下降到了 0.7422， mean_token_accuracy 从0.6236 提升都按了0.8064。
  - AIME24 测评，推理能力没有增长，维持在0%。
2. 性能 [train_sft_trl_qwen3-8B-base.py](train_sft_trl_qwen3-8B-base.py)
3. 共运行2.6小时


```bash
#------模型信息
Qwen3-8B-Base has the following features:

Type: Causal Language Models
Training Stage: Pretraining
Number of Parameters: 8.2B
Number of Paramaters (Non-Embedding): 6.95B
Number of Layers: 36
Number of Attention Heads (GQA): 32 for Q and 8 for KV
Context Length: 32,76
```

```bash
#---------------------- 下载 Qwen/Qwen3-8B-base
# 下载模型和数据集
#这种方法废弃，因为这个镜像站点有限流
HF_ENDPOINT=https://hf-mirror.com uv run hf download Qwen/Qwen3-8B-base
#走modelscope下载 速度更快
uv run modelscope download Qwen/Qwen3-8B-base --local_dir '/autodl-fs/data/modelscope-models/Qwen/Qwen3-8B-base'
#下载数据集的部分文件
uv run modelscope download --dataset open-thoughts/OpenThoughts3-1.2M data/train-00000-of-00120.parquet --local_dir '/autodl-fs/data/modelscope-datasets/open-thoughts/OpenThoughts3-1.2M'
#下载的数据集要放在 autodl-tmp 数据盘上，不然在autodl-fs文件存储上 加载速度会极其的慢。
cp -r /autodl-fs/data/modelscope-datasets/open-thoughts/OpenThoughts3-1.2M /root/autodl-tmp/datasets/OpenThoughts3-1.2M
# 在文件存储上加载速度太慢，所以换到了数据盘
cp -r /autodl-fs/data/modelscope-models/Qwen/Qwen3-8B-base /root/autodl-tmp/Qwen3-8B-base/ 
```


```bash
#---------------------- 微调 Qwen/Qwen3-8B-base
# 微调配置矫正
# 微调中出现显存占用，然后做如下调整，主要是下面两项
#    bf16=True,
#    model_init_kwargs={"dtype": torch.bfloat16},  # 关键：否则 TRL 按 fp32 加载
# 调整之前直接OOM，调整之后实际执行显存占用65G，可以正常运行。
# batch_size 为默认值 = 8

HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 uv run train_sft_trl_qwen3-8B-base.py

#第一步的损失(10%进度的时候)
{'loss': '1.12', 'grad_norm': '3.156', 'learning_rate': '1.809e-05', 'num_tokens': '2.949e+06', 'mean_token_accuracy': '0.6929', 'epoch': '0.288'}

#最后一步的损失(100%进度的时候)
{'loss': '0.7645', 'grad_norm': '2.562', 'learning_rate': '5.333e-09', 'num_tokens': '3.072e+07', 'mean_token_accuracy': '0.7802', 'epoch': '3'}

#最后统计
{'train_runtime': '9217', 'train_samples_per_second': '3.255', 'train_steps_per_second': '0.407', 'train_loss': '0.8932', 'epoch': '3'}
```

```bash
#---------------------- 测评 Qwen/Qwen3-8B-base
uv run \
evalscope eval \
 --model  /root/autodl-tmp/Qwen3-8B-base/ \
 --datasets aime24 \
 --eval-batch-size 2 \
 --limit 5

2026-12-09 22:34:02 - evalscope - INFO: Overall report table:
┌───────────────┬───────────┬────────────┬──────────┬───────┬───────────┬─────────┐
│ Model         │ Dataset   │ Metric     │ Subset   │   Num │   Correct │ Score   │
├───────────────┼───────────┼────────────┼──────────┼───────┼───────────┼─────────┤
│ Qwen3-8B-base │ AIME-2024 │ Accuracy ↑ │ default  │     5 │         1 │ 20%     │
└───────────────┴───────────┴────────────┴──────────┴───────┴───────────┴─────────┘


#---------------------- 测评 Qwen/Qwen3-8B-base 微调后的checkpoint
uv run \
evalscope eval \
 --model  /root/autodl-tmp/off-policy-distillation/Qwen3-8B-base-trainer_output/2026-12-14/checkpoint-3750/ \
 --datasets aime24 \
 --eval-batch-size 2 \
 --limit 5

┌─────────────────┬───────────┬────────────┬──────────┬───────┬───────────┬─────────┐
│ Model           │ Dataset   │ Metric     │ Subset   │   Num │   Correct │ Score   │
├─────────────────┼───────────┼────────────┼──────────┼───────┼───────────┼─────────┤
│ checkpoint-3750 │ AIME-2024 │ Accuracy ↑ │ default  │     5 │         0 │ 0%      │
└─────────────────┴───────────┴────────────┴──────────┴───────┴───────────┴─────────┘

```

准备切换微调数据

HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 nohup uv run train_sft_trl_qwen3-8B-base.py >> train.log 2>&1 &


## 第三次训练实验报告 修改学习率1e-4

### 实验报告

实验配置
1. 按照 官方仓库中的学习率配置，修改学习率为1e-4。 [tinker-cookbook/tinker\_cookbook/recipes/distillation at main · thinking-machines-lab/tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/distillation?utm_source=chatgpt.com)

实验结果
1. 模型微调之后AIME评测准确率下降，从4/30下降至 1/30（13.3% -> 3.3%）。


```bash
#---------------------- 微调 Qwen/Qwen3-8B-base
代码配置和 第二次训练实验报告一样，但仅仅修改了学习率参数
学习率 从2e-5 修改为 1e-4

其他关键参数为
epoch=3 默认值
lr_scheduler_type=linear 默认值

{'loss': '1.472', 'grad_norm': '2.453', 'learning_rate': '9.976e-05', 'num_tokens': '8.192e+04', 'mean_token_accuracy': '0.6227', 'epoch': '0.008'}

{'loss': '0.184', 'grad_norm': '0.8906', 'learning_rate': '2.667e-08', 'num_tokens': '3.072e+07', 'mean_token_accuracy': '0.9389', 'epoch': '3'}

{'train_runtime': '9364', 'train_samples_per_second': '3.204', 'train_steps_per_second': '0.4', 'train_loss': '0.5254', 'epoch': '3'}


base模型和微调后模型的评测
┌───────────────┬───────────┬────────────┬──────────┬───────┬───────────┬─────────┐
│ Model         │ Dataset   │ Metric     │ Subset   │   Num │   Correct │ Score   │
├───────────────┼───────────┼────────────┼──────────┼───────┼───────────┼─────────┤
│ Qwen3-8B-base │ AIME-2024 │ Accuracy ↑ │ default  │    30 │         4 │ 13.3%   │
└───────────────┴───────────┴────────────┴──────────┴───────┴───────────┴─────────┘

┌─────────────────┬───────────┬────────────┬──────────┬───────┬───────────┬─────────┐
│ Model           │ Dataset   │ Metric     │ Subset   │   Num │   Correct │ Score   │
├─────────────────┼───────────┼────────────┼──────────┼───────┼───────────┼─────────┤
│ checkpoint-3750 │ AIME-2024 │ Accuracy ↑ │ default  │    30 │         1 │ 3.3%    │
└─────────────────┴───────────┴────────────┴──────────┴───────┴───────────┴─────────┘

```

问题
1. 为什么学习率较低会使得模型效果降低
2. 为什么学习率较高会使得模型效果至少维持不变
3. 为什么微调使得推理效果变差。
4. token阶段问题的处理
5. 长时间卡在  Generating train split: 10000 examples ，可能是之前失败的job导致 有filelock 存在于 huggingface cache目录内，清理掉即可恢复正常。


1. 数据增加到4个文件。
2. 修改batch size和学习率
3. 询问上面的几个问题
4. 多卡训练

## 第四次训练实验 增加微调数据量为原来的4倍

### 实验报告

实验配置
1. 对比第三次训练实验，本次实验使用4个openthoughts的parquet part文件（即 part0 part1 part2 part3），即数据量是第三次实验的4倍，其他所有参数均不变。

实验结果
1. 模型微调之后AIME评测准确率下降，从4/30下降至 0/30（13.3% -> 0%）。

```bash

#训练过程
0%|██████████| 59/15000 [02:24<10:12:30,  2.46s/it]  {'loss': '1.367', 'grad_norm': '1.617', 'learning_rate': '9.967e-05', 'num_tokens': '4.096e+05', 'mean_token_accuracy': '0.6403', 'epoch': '0.01'}
100%|██████████| 15000/15000 [10:23:21<00:00,  2.47s/it]  {'loss': '0.2556', 'grad_norm': '0.9648', 'learning_rate': '6.667e-09', 'num_tokens': '1.229e+08', 'mean_token_accuracy': '0.9141', 'epoch': '3'}
{'train_runtime': '3.742e+04', 'train_samples_per_second': '3.207', 'train_steps_per_second': '0.401', 'train_loss': '0.4267', 'epoch': '3'}


#最终评估
uv run \
evalscope eval \
 --model  /root/autodl-tmp/off-policy-distillation/Qwen2-8B-base-trainer_output/2026-12-14/checkpoint-15000/ \
 --datasets aime23 \
 --eval-batch-size 1 \
 --limit 4

┌──────────────────┬───────────┬────────────┬──────────┬───────┬───────────┬─────────┐
│ Model            │ Dataset   │ Metric     │ Subset   │   Num │   Correct │ Score   │
├──────────────────┼───────────┼────────────┼──────────┼───────┼───────────┼─────────┤
│ checkpoint-15000 │ AIME-2024 │ Accuracy ↑ │ default  │    30 │         0 │ 0%      │
└──────────────────┴───────────┴────────────┴──────────┴───────┴───────────┴─────────┘
```

## 第五次训练实验 增加样本序列长度，优化训练速度


实验配置
1. 前几次训练中 每个样本的 max_length=1024（默认配置值），对该数据集来说，该值太小。
    - 所以本次实验修改 max_length=16810，在前四个part数据文件里 为token length的p75分位数.
2. 数据处理性能优化
    1. 样本数据处理过程经常卡住很长时间。
        1. 卡在生产数据过程的终极解决方案
            1. 本质是 pyarrow 的程序在当前环境存在bug，导致过程卡死，修改了 os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system") 就好了
            2. 去除 pyproject.toml中的所有包的版本限制，默认使用较新的包（datasets包也会使用较新的包），数据集的处理速度立马就ok了。
3. 训练速度优化
    1. 训练过程迭代基础速度： 每个it 50秒
    2. 尝试 开启了 adamw_8bit 之后，整体的显存的确减少了很多，但是计算速度降低了一倍。故放弃。
    3. tmux 开启，避免终端断开任务失败。
    3. 开启双卡之后，训练时间从17小时减少为11小时。
    4. 双卡的deepspeed下权重参数和adam状态配置为bf16，总训练时间为12小时，66s/it。
    5. 修改 gradient_accumulation_steps=8, per_device_train_batch_size=1 为          gradient_accumulation_steps=2, per_device_train_batch_size=4 之后，总训练时间为23小时，即效率降低了一倍。 AI分析发现，是在 per_device_train_batch_size!=1的情况 没有使用flash-attn所致。
    6. 使用下面的方式来配置 flash-attn ，最终的效果是 在双卡deepspeed下， gradient_accumulation_steps=2, per_device_train_batch_size=4 的配置下 总训练时间提升为9.5小时，即flash-attn发挥了作用。
    7. 最终训练时间稳定在9.5小时。
4. GPU的MFU： 总的算下来 MFU是48%，这个值还行。

实验结果
1. 模型微调之后AIME评测准确率下降，从4/30下降至 2/30（13.3% -> 6.7%）。


```bash
# 分析样本： 统计样本的 tokenized seq 长度
Token length stats (n=40000): mean=15576.1, p25=15673, p75=16805 (took 1891.7s)

即之前几次实验默认的 max_length=1024 远未达到样本token长度。
```

```bash
# 训练微调的执行脚本
HF_DATASETS_CACHE=/root/autodl-tmp/hf_datasets_cache HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 nohup uv run train_sft_trl_qwen3-8B-base.py >> train-$(date +%F-%H%M%S).log 2>&1 &

HF_DATASETS_CACHE=/root/autodl-tmp/hf_datasets_cache HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 nohup uv run torchrun --nproc_per_node=2 train_sft_trl_qwen3-8B-base.py >> train-$(date +%F-%H%M%S).log 2>&1 &

CUDA_VISIBLE_DEVICES=0,1 NCCL_P2P_DISABLE=1 HF_DATASETS_CACHE=/root/autodl-tmp/hf_datasets_cache HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 nohup uv run accelerate launch --multi_gpu --num_processes 2 train_sft_trl_qwen3-8B-base.py >> train-$(date +%F-%H%M%S).log 2>&1 &
```

```bash
# flash-attn kernel的配置
# 当前环境下载 kernel
HF_HUB_DISABLE_XET=1 HF_ENDPOINT=https://hf-mirror.com .venv/bin/python -c \
"from kernels import get_kernel; print(get_kernel('kernels-community/flash-attn2', version=4))"

# 微调代码中的kernle配置增加
"attn_implementation": "kernels-community/flash-attn2",
```

```bash
#-----------------------base模型和微调后模型的评测
uv run \
evalscope eval \
 --model  /root/autodl-tmp/Qwen3-8B-base/ \
 --datasets aime24 \
 --eval-batch-size 4 \
 --generation-config 'max_tokens=16810' 
 --limit 5

+---------+-----------+---------------+----------+-------+---------+---------+
| Model   | Dataset   | Metric        | Subset   |   Num |   Score | Cat.0   |
+=========+===========+===============+==========+=======+=========+=========+
|         | aime24    | AveragePass@1 | default  |    30 |  0.1333 | default |
+---------+-----------+---------------+----------+-------+---------+---------+ 

---

uv run \
evalscope eval \
 --model  /root/autodl-tmp/off-policy-distillation/Qwen3-8B-base-trainer_output/2026-12-16/checkpoint-500/ \
 --datasets aime24 \
 --eval-batch-size 4 \
 --generation-config 'max_tokens=16810' \
 --limit 4

+---------+-----------+---------------+----------+-------+---------+---------+
| Model   | Dataset   | Metric        | Subset   |   Num |   Score | Cat.0   |
+=========+===========+===============+==========+=======+=========+=========+
|         | aime24    | AveragePass@1 | default  |    30 |  0.0667 | default |
+---------+-----------+---------------+----------+-------+---------+---------+ 
```


## 第六次训练实验 修改学习率从1e-4到1e-5

因为第五次实验整体效果不行，所以准备调整一下学习率再来一次。

训练最终效果
1. 最终的评测score和 学习率=1e-4 一样（13.3% -> 6.7%），也就是学习率并没有影响微调的效果。

代码调整过程
1. 文件和数据存放放到 数据盘 autodl-tmp
    1. 不可行：模型和数据放在文件存储，checkpoint和hf缓存放在 autodl-tmp，换掉之后，程序会非常卡。所以还是把所有训练涉及的文件全部都放在 autodl-tmp。
        - autodl-tmp 体积太小，容不下一次训练的所有文件，所以这里打算把 hf缓存改为 文件存储盘。也不行，会导致数据map转换大幅降低。
2. 性能优化
    1. 换一个nvlink gpu配置，但nvlink的机器不好获取。
    2. 不可行：gradient_checkpointing 改为多个stage
        - activation_checkpointing_kwargs 改为2
        - 显存占用反而增大
    3. 不可行：zero3 改为zero2
        - 对应的需要降低显存占用，这里降低 batch_size_per_device 来降低显存占用。
        - zero2 速度反而变慢
    4. 不可行：去除掉 p2p disable，NCCL_P2P_DISABLE=1，去除该选项 则训练无法启动。
3. 效果优化
    1. **修改学习率 变小点，从1e-4修改到 1e-5，数据搞多点**
4. 教训
    1. 一定要使用 save_steps 小值 来跑通流程，


```bash
# 训练脚本
CUDA_VISIBLE_DEVICES=0,1 NCCL_P2P_DISABLE=1 HF_DATASETS_CACHE=/root/autodl-tmp/hf_datasets_cache HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 nohup uv run accelerate launch --multi_gpu --num_processes 2 train_sft_trl_qwen3-8B-base.py >> train-$(date +%F-%H%M%S).log 2>&1 &
```


```bash

#----------------------微调后的评测
uv run \
evalscope eval \
 --model  /root/autodl-tmp/off-policy-distillation/Qwen3-8B-base-trainer_output/2026-12-17/checkpoint-625/ \
 --datasets aime24 \
 --eval-batch-size 4 \
 --generation-config 'max_tokens=16810'

+---------+-----------+---------------+----------+-------+---------+---------+
| Model   | Dataset   | Metric        | Subset   |   Num |   Score | Cat.0   |
+=========+===========+===============+==========+=======+=========+=========+
|         | aime24    | AveragePass@1 | default  |    30 |  0.0667 | default |
+---------+-----------+---------------+----------+-------+---------+---------+ 
```


## 第七次训练实验 修改训练数据 为part50 即math domain的数据


训练配置
1. 调整训练数据为 OpenThoughts3中的 part50.parquet 文件数据。
    1. 因为该parquet数据才是 math domain的，而之前训练所使用的 part0 - part3 数据均为coding domain的。

训练结果
1. 微调后模型的 AIME25 评测分数 13.3% -> 6.7%，数学推理能力还是没有增强。


```bash
# ------------------训练过程
# 第一个step的loss
{'loss': '0.9939', 'grad_norm': '1.219', 'learning_rate': '9.856e-06', 'entropy': '0.9822', 'mean_token_accuracy': '0.7121', 'num_tokens': '2.501e+06', 'epoch': '0.016'}

# 最后一个step的loss
{'loss': '0.8989', 'grad_norm': '0.6124', 'learning_rate': '9.6e-08', 'entropy': '0.8969', 'mean_token_accuracy': '0.727', 'num_tokens': '1.553e+08', 'epoch': '0.992'}

# 最终统计
{'train_runtime': '3.585e+04', 'train_samples_per_second': '0.279', 'train_steps_per_second': '0.017', 'train_loss': '0.9043', 'entropy': '0.9244', 'mean_token_accuracy': '0.7208', 'num_tokens': '1.566e+08', 'epoch': '1'}

# 微调前后评测
uv run \
evalscope eval \
 --model  /root/autodl-tmp/Qwen3-8B-base/ \
 --datasets aime25 \
 --eval-batch-size 8 \
 --generation-config 'max_tokens=64000' 

uv run \
evalscope eval \
 --model  /root/autodl-tmp/off-policy-distillation/Qwen3-8B-base-trainer_output/2026-12-18/checkpoint-625/ \
 --datasets aime24 \
 --eval-batch-size 8 \
 --generation-config 'max_tokens=64000'

+---------+-----------+---------------+----------+-------+---------+---------+
| Model   | Dataset   | Metric        | Subset   |   Num |   Score | Cat.0   |
+=========+===========+===============+==========+=======+=========+=========+
|         | aime24    | AveragePass@1 | default  |    30 |       0 | default |
+---------+-----------+---------------+----------+-------+---------+---------+ 


微调前
+---------+-----------+---------------+-------------+-------+---------+---------+
| Model   | Dataset   | Metric        | Subset      |   Num |   Score | Cat.0   |
+=========+===========+===============+=============+=======+=========+=========+
|         | aime25    | AveragePass@1 | AIME2025-I  |    15 |  0.1333 | default |
+---------+-----------+---------------+-------------+-------+---------+---------+
|         | aime25    | AveragePass@1 | AIME2025-II |    15 |  0.1333 | default |
+---------+-----------+---------------+-------------+-------+---------+---------+
|         | aime25    | AveragePass@1 | OVERALL     |    30 |  0.1333 | -       |
+---------+-----------+---------------+-------------+-------+---------+---------+ 


微调后
+---------+-----------+---------------+-------------+-------+---------+---------+
| Model   | Dataset   | Metric        | Subset      |   Num |   Score | Cat.0   |
+=========+===========+===============+=============+=======+=========+=========+
|         | aime25    | AveragePass@1 | AIME2025-I  |    15 |  0.0667 | default |
+---------+-----------+---------------+-------------+-------+---------+---------+
|         | aime25    | AveragePass@1 | AIME2025-II |    15 |  0      | default |
+---------+-----------+---------------+-------------+-------+---------+---------+
|         | aime25    | AveragePass@1 | OVERALL     |    30 |  0.0333 | -       |
+---------+-----------+---------------+-------------+-------+---------+---------+ 
```


## 第八次训练实验 训练数据过滤出必须包含完整think和 boxed的数据


训练过程
1. 第七次实验的结果中 检查发现 eval时候的response 很多不包含</think>的，即没有学到如何结束。 所以对训练集的处理过程增加过滤器如下。
    1. 必须包含 "</thingk>" 和 "\boxed" 。


训练结果
1. 微调后模型的 AIME25 评测分数 13.3% -> 10%，数学推理能力比前几次实验要强一些。
2. 评测response 在 本该出现<think> 的位置 出现了很奇怪的稀有的词汇，并且出现了大量重复token。


```bash
#下面统计量也就是过滤完的数据量(经过 think和boxed标签过滤的)
Token length stats (n=2949): mean=12929.7, p10=8934, p25=11108, p50=13473, p75=15241, p90=16181 (took 31.1s)

执行过程中的日志（48s/it比 第四次、第五次实验更低，原因是过滤出的该批次数据中的样本token序列平均长度要低一些）
 21%|██        | 39/185 [34:24<1:57:33, 48.31s/it]


#微调前
uv run \
evalscope eval \
 --model  /root/autodl-tmp/Qwen3-8B-base/ \
 --datasets aime25 \
 --eval-batch-size 8 \
 --generation-config 'max_tokens=64000' 

+---------+-----------+---------------+-------------+-------+---------+---------+
| Model   | Dataset   | Metric        | Subset      |   Num |   Score | Cat.0   |
+=========+===========+===============+=============+=======+=========+=========+
|         | aime25    | AveragePass@1 | AIME2025-I  |    15 |  0.1333 | default |
+---------+-----------+---------------+-------------+-------+---------+---------+
|         | aime25    | AveragePass@1 | AIME2025-II |    15 |  0.1333 | default |
+---------+-----------+---------------+-------------+-------+---------+---------+
|         | aime25    | AveragePass@1 | OVERALL     |    30 |  0.1333 | -       |
+---------+-----------+---------------+-------------+-------+---------+---------+ 


#微调后
uv run \
evalscope eval \
 --model  /root/autodl-tmp/off-policy-distillation/Qwen3-8B-base-trainer_output/2026-12-18/checkpoint-185/ \
 --datasets aime25 \
 --eval-batch-size 8 \
 --generation-config 'max_tokens=64000'

+---------+-----------+---------------+-------------+-------+---------+---------+
| Model   | Dataset   | Metric        | Subset      |   Num |   Score | Cat.0   |
+=========+===========+===============+=============+=======+=========+=========+
|         | aime25    | AveragePass@1 | AIME2025-I  |    15 |  0.1333 | default |
+---------+-----------+---------------+-------------+-------+---------+---------+
|         | aime25    | AveragePass@1 | AIME2025-II |    15 |  0.0667 | default |
+---------+-----------+---------------+-------------+-------+---------+---------+
|         | aime25    | AveragePass@1 | OVERALL     |    30 |  0.1    | -       |
+---------+-----------+---------------+-------------+-------+---------+---------+
```

## 第九次训练实验 增加数据量、修改stop token、调整评测参数 


训练结果
1. 第七次评测response 在 本该出现<think> 的位置 出现了很奇怪的稀有的词汇，并且出现了大量重复token。所以准备增大数据量，增大学习率
1. 第八次实验的aime25评测中，
    1. 有几条response输出了正常的 <think>标签和</think>，即 训练数据过滤器发挥了作用
    2. 很多response有<think>但是没有</think> 的情况中，很多都出现了大量token重复的情况，只不过这次不是单个token的重复，而是token长序列片段的不断重复。
2. 评测方法做了如下修改 
    1. stop token 修改为 ChatML template 中的 <|im_end|>
    2. 调大 max_new_tokens 数值，因为推理过程一般比较长，数值为16810。（如果过长那么评测会非常慢）
    3. 关闭 greedy decoding, 设置num_return_sequences=4 适当的温度和其他采样参数，以避免出现段落大量循环重复的问题。
3. 数据量增加为4倍，即 OpenThoughts3中的 part50 part51 part52 part53 四个文件数据，并且调整学习率为 1e-4。

训练结果
1. 评测方法做了上述修改 之后的评测结果
    1. **微调之后整体的score提升了一倍，从 0.125 提升到了 0.266.**
    2. 如果response正常结束的，基本上都包含了完整的<think> </think> \boxed 标签，即推理过程是完整的。


```bash
#-------------------训练过程
{'loss': '1.8', 'grad_norm': '1.117', 'learning_rate': '9.877e-05', 'entropy': '1.436', 'mean_token_accuracy': '0.5942', 'num_tokens': '2.025e+06', 'epoch': '0.01369'}

{'loss': '0.8326', 'grad_norm': '0.2811', 'learning_rate': '2.736e-07', 'entropy': '0.8303', 'mean_token_accuracy': '0.7387', 'num_tokens': '1.52e+08', 'epoch': '0.9993'}


{'train_runtime': '3.689e+04', 'train_samples_per_second': '0.317', 'train_steps_per_second': '0.02', 'train_loss': '0.8634', 'entropy': '0.7305', 'mean_token_accuracy': '0.7798', 'num_tokens': '1.521e+08', 'epoch': '1'}


#---------微调前(暂时这样测试)
uv run \
evalscope eval \
 --model  /root/autodl-tmp/Qwen3-8B-base/ \
 --datasets aime25 \
 --eval-batch-size 2 \
 --generation-config 'max_tokens=64000,max_new_tokens=16384,do_sample=True,temperature=0.6,top_p=0.95,top_k=20,num_return_sequences=4'

+---------+-----------+---------------+-------------+-------+---------+---------+
| Model   | Dataset   | Metric        | Subset      |   Num |   Score | Cat.0   |
+=========+===========+===============+=============+=======+=========+=========+
|         | aime25    | AveragePass@1 | AIME2025-I  |    15 |  0.1333 | default |
+---------+-----------+---------------+-------------+-------+---------+---------+
|         | aime25    | AveragePass@1 | AIME2025-II |    15 |  0.1167 | default |
+---------+-----------+---------------+-------------+-------+---------+---------+
|         | aime25    | AveragePass@1 | OVERALL     |    30 |  0.125  | -       |
+---------+-----------+---------------+-------------+-------+---------+---------+ 


#------------微调后
uv run \
evalscope eval \
 --model  /root/autodl-tmp/off-policy-distillation/Qwen3-8B-base-trainer_output/2026-12-19/checkpoint-731/ \
 --datasets aime25 \
 --eval-batch-size 2 \
 --generation-config 'max_tokens=64000,max_new_tokens=16384,stop="<|im_end|>",do_sample=True,temperature=0.6,top_p=0.95,top_k=20,num_return_sequences=4'

+---------+-----------+---------------+-------------+-------+---------+---------+
| Model   | Dataset   | Metric        | Subset      |   Num |   Score | Cat.0   |
+=========+===========+===============+=============+=======+=========+=========+
|         | aime25    | AveragePass@1 | AIME2025-I  |    15 |  0.3333 | default |
+---------+-----------+---------------+-------------+-------+---------+---------+
|         | aime25    | AveragePass@1 | AIME2025-II |    15 |  0.2    | default |
+---------+-----------+---------------+-------------+-------+---------+---------+
|         | aime25    | AveragePass@1 | OVERALL     |    30 |  0.2666 | -       |
+---------+-----------+---------------+-------------+-------+---------+---------+ 
```