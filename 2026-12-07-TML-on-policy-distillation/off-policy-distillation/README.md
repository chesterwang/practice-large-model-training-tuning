
## train_sft_trl

准备工作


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

