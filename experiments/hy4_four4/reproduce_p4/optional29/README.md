# gfx938 上的独立 P 侧实验

在原有四卡 PCP4 EP4 构建、校验、服务和客户端流程基础上，给 serve.py 添加一个可选参数。省略时不应用这里的改动。运行目录必须是新路径。启动器对原始构建做完整校验后，在运行目录的 trial_src 中创建副本，保留 trial_src.manifest.json 和 launch.json。每次比较使用同一基准、相同显存预算、独立空缓存，预热和计时分开。

| 对照 | 实验组额外参数 | 四个 worker 应打印 |
|---|---|---|
| t34 | --p-trial head | HY4 iHC head workspace 及 active=True |
| t34 加 --p-trial head | --p-trial head-engram | 上述日志和 HY4 Engram fused epilogue |
| t34 加 --p-trial head | --p-trial head-indexpool | iHC 日志和 HY4 IndexPool compact |
| matched、combo_matched 或 t34 | --p-trial indexpool | HY4 IndexPool compact |

Engram 只试编译路径的 TP1、EP、四通道 3072 列、16 个哈希头。保留点积、归一化因子和通信，合并门控尾部、掩码和残差。对照是本环境编译后的舍入边界，eager 中间 BF16 舍入可产生不同输出。IndexPool 只在已有 PCP DeepGEMM 且未捕图的路径尝试。按 511 个候选组与当前组做四列展开，满组直接写回，有空洞时在组级压紧，保留原有无效值和行外填充。其他形状沿用原路径。

在此目录的上级运行，HY4_ADAPTER_SRC 指向经构建的插件源码根目录。GPU 测试使用原服务容器中独立的空闲设备和新的编译缓存。Engram 的计时范围不含归一化因子的计算。下列微测不能代替服务准确率和长跑验证。

```bash
python3 -B -m optional29.test_stage
export HY4_ADAPTER_SRC="$BUILD/topk/src"
export HIP_VISIBLE_DEVICES="$FREE_DEVICE" OMP_NUM_THREADS=1
export TRITON_CACHE_DIR="$(mktemp -d)" TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)"
python3 -Bu optional29/test_expand29.py
python3 -Bu optional29/eng_hcu.py
```

参考 [vLLM Ascend 的门控](https://github.com/vllm-project/vllm-ascend/blob/5376a0332b2fb807166f173087eb60653c191acf/vllm_ascend/ops/triton/hy_v4_flash/engram_gate.py) 和 [IndexPool](https://github.com/vllm-project/vllm-ascend/blob/5376a0332b2fb807166f173087eb60653c191acf/vllm_ascend/ops/triton/hy_v4_flash/build_indexpool_candidates.py)。这两项为 HCU 实验，默认关闭。测试时另行核对 256K 和 1M 的功能、实际命中路径、预热后的 JIT、抢占、请求完成数、前缀命中率、TTFT 和两种单卡 TPM。
