# HY4 TP8 文本推理

在 vLLM 0.33 和匹配的 hcu-adapter 环境中，从仓库根目录安装插件。无需设置 PYTHONPATH。

```bash
python3 -m pip install --no-build-isolation --no-deps --force-reinstall ./adapter_extension
```

确认 0–7 卡空闲后，任选一条启动。脚本将参数直接传给 vLLM。

```bash
# 默认使用 CUDA Graph（仅解码阶段）
bash experiments/hy4_tp8/serve_tp8.sh

# Eager
bash experiments/hy4_tp8/serve_tp8.sh --enforce-eager

# DFly5
bash experiments/hy4_tp8/serve_tp8.sh --speculative-config '{"method":"dfly"}'
```

DFly5 的目标模型使用 CUDA Graph，草稿模型使用 Eager，每步提议 5 个 token。也可以显式指定 `"num_speculative_tokens":5`。请勿与目标模型的 `--enforce-eager` 同用。

默认加载 `/model_copy/Hy4-Channel-INT4-w4a8`，最大上下文长度为 8192，最大并发序列数为 8。使用 vLLM 默认端口 8000，可追加 `--host 127.0.0.1 --port 29329` 等参数。图模式要求 gfx938 64 CU、V2 runner、AITER 和常驻显存的专家权重。

脚本尊重部署环境已有的 `CUDA_VISIBLE_DEVICES`、`HIP_VISIBLE_DEVICES`、`VLLM_HOST_IP`、`NCCL_SOCKET_IFNAME` 和 `GLOO_SOCKET_IFNAME`。两种选卡变量都未设置时默认使用 0–7 卡。`start_tp8.sh` 只转发自定义算子开关，选卡和多机网络配置需要在容器环境中设置。

从宿主机后台启动时，确保容器以相同路径挂载脚本目录。启动参数相同，日志写入脚本目录下的 `logs/`。

```bash
CONTAINER_NAME=xiabo_vllm_tp8 bash experiments/hy4_tp8/start_tp8.sh --enforce-eager
```
