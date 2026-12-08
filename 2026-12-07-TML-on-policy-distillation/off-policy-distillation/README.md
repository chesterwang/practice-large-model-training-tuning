
## train_sft_trl

准备工作（使用 A800，放弃使用V100，因为V100有很多超级麻烦的问题）
1. V100 的需要特殊处理pyproject.toml，因为cuda13 不兼容 V100的compute capability.
2. V100 上无法挂载 文件存储，导致无法公用一些模型、数据文件。


```bash
#autodl 租用镜像并开机

#安装uv(大约20秒)
curl -LsSf https://astral.sh/uv/install.sh | sh

```

```bash
#创建必要目录
mkdir /root/workspace
mkdir /autodl-fs/data/huggingface-cache
# 软链接 就不需要管理乱七八糟各种的软件缓存问题了（uv cache没法搞，可能因为跨盘导致性能问题，并且小文件太多了）
ln -s /autodl-fs/data/huggingface-cache ~/.cache/huggingface
# 下载模型
HF_ENDPOINT=https://hf-mirror.com huggingface-cli download Qwen/Qwen3-0.6B
HF_ENDPOINT=https://hf-mirror.com huggingface-cli download trl-lib/Capybara
```

```bash
#同步代码
bash push_code_to_remote.sh
```

```bash
#构建uv环境
#uv sync

#远程执行
# HF_HUB_DISABLE_XET=1 某些情况下需要关闭这个鉴权标志
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 uv run train_sft_trl.py 
```

## 第一次训练实验报告

2026-12-09 00:12:21

model="Qwen/Qwen3-0.6B"

1. 从下面可以看出 loss 从1.589下降到了 0.7422， mean_token_accuracy 从0.6236 提升都按了0.8064。
2. 使用 liger kernel 明显降低了GPU显存占用，其中主要是降低了模型的最后一层 logits数据的显存占用（该显存占用比例最高）。


```json
# 显存占用
GPU mem: allocated=6.66 GB, reserved=10.47 GB, total=79.25 GB
Peak Allocated: 9.76 GB Peak Reserved:  10.47 GB

#第一步的loss for step 1
{'loss': '1.589', 'grad_norm': '5.364', 'learning_rate': '1.97e-05', 'num_tokens': '5.762e+04', 'mean_token_accuracy': '0.6236', 'epoch': '0.05051'}


#最后一步的loss for step 589 
{'loss': '0.7422', 'grad_norm': '4.265', 'learning_rate': '1.684e-07', 'num_tokens': '3.303e+06', 'mean_token_accuracy': '0.8064', 'epoch': '2.98'}

#最终统计
{'train_runtime': '2236', 'train_samples_per_second': '2.12', 'train_steps_per_second': '0.266', 'train_loss': '1.114', 'num_tokens': '3.322e+06', 'mean_token_accuracy': '0.788', 'epoch': '3'}
```

```bash
#下面均为 step结束之后 进行的统计。
#未使用 liger_kernel之前
step 590] GPU mem: allocated=6.66 GB, reserved=31.32 GB, total=79.25 GB
Peak Allocated: 21.55 GBPeak Reserved:  31.32 GB

#使用 liger_kernel 之后
step 170] GPU mem: allocated=6.66 GB, reserved=10.47 GB, total=79.25 GB
Peak Allocated: 9.76 GB Peak Reserved:  10.47 GB
```

