# HY4 TP8 文本推理

使用 vLLM 0.33.0 和匹配的 hcu-adapter。在运行 vLLM 的 Python 环境中，从仓库根目录安装插件。

```bash
python3 -m pip install --no-build-isolation --no-deps --force-reinstall ./adapter_extension
```

确认 0–7 卡空闲，选择下面一条命令运行。省略模式时默认使用 eager。脚本只加载 hcu_adapter，TP8 模型和量化实现来自安装包，无需设置 PYTHONPATH 或应用补丁。

```bash
bash experiments/hy4_tp8/serve_tp8.sh eager
bash experiments/hy4_tp8/serve_tp8.sh cudagraph
bash experiments/hy4_tp8/serve_tp8.sh dfly5
```

| 模式 | 目标模型 | 草稿模型 | 默认监听地址 | 最大上下文长度 |
| --- | --- | --- | --- | --- |
| eager | Eager | 无 | 10.41.101.126:29328 | 135168 |
| cudagraph | FULL_DECODE_ONLY | 无 | 10.41.101.126:29329 | 8192 |
| dfly5 | FULL_DECODE_ONLY | Eager，每步提议 5 个 token | 127.0.0.1:29339 | 8192 |

默认模型目录为 `/model_copy/Hy4-Channel-INT4-w4a8`。模式后可追加 vLLM 参数，例如 `cudagraph --host 127.0.0.1 --port 8000`。两个图模式要求 gfx938 64 CU、V2 runner、AITER 和常驻显存的专家权重。DFly5 每条序列验证 6 个 token，1、2、4、8 条序列对应捕获尺寸 6、12、24、48。

直接调用 `vllm serve` 时，设置 `HCU_ADAPTER_HOST=vllm`、`VLLM_PLUGINS=hcu_adapter` 和 `HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES=hy4-ct-w4a8,hy4-vl,hy4-tp8`。DFly5 还需追加 `,hy4-dfly`。模型架构、量化和图参数的组合见 [serve_tp8.sh](serve_tp8.sh)。

从宿主机后台启动时，确保容器以相同路径挂载脚本目录。三个模式共用一个文件锁，日志保存在脚本目录下的 `logs/`。

```bash
CONTAINER_NAME=xiabo_vllm_tp8 bash experiments/hy4_tp8/start_tp8.sh dfly5
```
