
## train_sft_trl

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

## 第一次训练实验报告

2026-12-09 00:12:21

### 实验报告

实验设置
1. 实验目的： 跑通 off-policy-distillation 微调代码。
2. 微调模型 Qwen/Qwen3-0.6B ， 微调数据集 trl-lib/Capybara。
3. 代码 [train_sft_trl_qwen3-0.6B.py](train_sft_trl_qwen3-0.6B.py)

实验结果
1. 效果：
  - 从下面可以看出 loss 从1.589下降到了 0.7422， mean_token_accuracy 从0.6236 提升都按了0.8064。
  - AIME24 测评，推理能力没有增长，维持在0%。
2. 性能
  - 使用 liger kernel 明显降低了GPU显存占用，其中主要是降低了模型的最后一层 logits数据的显存占用（该显存占用比例最高）。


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
```

```python
#训练过程

#----------显存占用

#下面均为 step结束之后 进行的统计。
#未使用 liger_kernel之前
step 590] GPU mem: allocated=6.66 GB, reserved=31.32 GB, total=79.25 GB
Peak Allocated: 21.55 GBPeak Reserved:  31.32 GB

#使用 liger_kernel 之后
step 170] GPU mem: allocated=6.66 GB, reserved=10.47 GB, total=79.25 GB
Peak Allocated: 9.76 GB Peak Reserved:  10.47 GB

#----------指标
#第一步的loss for step 1
{'loss': '1.589', 'grad_norm': '5.364', 'learning_rate': '1.97e-05', 'num_tokens': '5.762e+04', 'mean_token_accuracy': '0.6236', 'epoch': '0.05051'}


#最后一步的loss for step 589 
{'loss': '0.7422', 'grad_norm': '4.265', 'learning_rate': '1.684e-07', 'num_tokens': '3.303e+06', 'mean_token_accuracy': '0.8064', 'epoch': '2.98'}

#最终统计
{'train_runtime': '2236', 'train_samples_per_second': '2.12', 'train_steps_per_second': '0.266', 'train_loss': '1.114', 'num_tokens': '3.322e+06', 'mean_token_accuracy': '0.788', 'epoch': '3'}
```

### 评估

```bash
# vllm推理引擎评测
# Please install vLLM first: pip install vllm
# 放弃这种方法，因为vllm整个包下载太大了，对于当前的轻量任务不适合
export VLLM_USE_MODELSCOPE=True
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-0.6B-Instruct \
  --served-model-name qwen3 \
  --trust-remote-code \
  --port 8801

evalscope eval \
 --model qwen3 \
 --api-url http://127.0.0.1:8801/v1 \
 --api-key EMPTY \
 --eval-type openai_api \
 --datasets gsm8k \
 --limit 10
```

```bash
#直接使用evalscope评测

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


## 第二次训练实验报告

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


1. 微调  Qwen3-8B-Base

```bash
模型信息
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
```

```bash
#---------------------- 微调 Qwen/Qwen3-8B-base
#微调命令
#显存占用问题的调整，主要是下面两项
#    bf16=True,
#    model_init_kwargs={"dtype": torch.bfloat16},  # 关键：否则 TRL 按 fp32 加载
# 调整之前直接OOM，调整之后实际执行显存占用65G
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


## 第三次训练实验报告

### 实验报告

1. 微调之后AIME评测准确率下降，从4/30下降至 0/30。


```bash
#---------------------- 微调 Qwen/Qwen3-8B-base
代码和 第二次训练实验报告一样，但修改了下面这些参数
学习率 从2e-5 修改为 1e-4
epoch=3 默认值
lr_scheduler_type=linear 默认值

{'loss': '1.472', 'grad_norm': '2.453', 'learning_rate': '9.976e-05', 'num_tokens': '8.192e+04', 'mean_token_accuracy': '0.6227', 'epoch': '0.008'}

{'loss': '0.184', 'grad_norm': '0.8906', 'learning_rate': '2.667e-08', 'num_tokens': '3.072e+07', 'mean_token_accuracy': '0.9389', 'epoch': '3'}

{'train_runtime': '9364', 'train_samples_per_second': '3.204', 'train_steps_per_second': '0.4', 'train_loss': '0.5254', 'epoch': '3'}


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

## 第四次训练实验

### 实验报告

1. 对比第三次训练实验，本次实验使用4个openthoughts的parquet part文件，即数据量是第三次实验的4倍，其他所有参数均不变。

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

```bash
#统计样本的 tokenized seq 长度
Token length stats (n=40000): mean=15576.1, p25=15673, p75=16805 (took 1891.7s)

即默认的 max_length=1024 远未达到样本token长度。
```

## 第五次训练实验



HF_DATASETS_CACHE=/root/autodl-tmp/hf_datasets_cache HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 nohup uv run train_sft_trl_qwen3-8B-base.py >> train-$(date +%F-%H%M%S).log 2>&1 &

### 实验报告
1. 因为 max_length=1024 默认值太小，所以本次实验改大来观察效果，即不限制 max_length。
2. 优化 数据处理的步骤，
3. 卡在生产数据的解决方法 
  1. 重启机器
  2. 删除 lock和 huggingface的缓存
4. 卡在生产数据过程的终极解决方案
  5. 本质是 pyarrow的程序在当前环境存在bug，导致过程卡死，修改了 os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system") 就好了
  6. 去除 pyproject.toml的的版本限制，默认使用较新的包，数据集的处理速度立马就ok了。



每个it 50秒

开启了 adamw_8bit 之后，整体的显存的确减少了很多，但是计算速度降低了一倍。
