# HY4 Flash PCP4 的 MoE Top16 路由候选

`reload_w1` 仅改 `hcu_vllm_das/models/hy_v4_flash/sigmoid_gate.py`。保留 FP32 投影、校正偏置、并列时低专家 ID 优先与 FP32 逐项归一化。用单个 wave 处理每行 512 个专家，根据 `tl.topk` 的有序结果回读 16 个入选 logits 并重算 sigmoid，省去二次排序和跨 512 个值的 gather。此路径与 MQA 的注意力 Top511 独立。

原 gfx938 64 CU 单卡微测使用第 1、20 层的真实权重和合成激活。每种行数 10,210 与 10,220 都测了 3.998 和 1.0 两档缩放，覆盖普通值、平分、特殊值。最终有序 ID 与 FP32 权重位模式均一致，原核约 0.314～0.315 ms，候选约 0.179 ms。按 41 次调用估算每个大 step 可少约 5.6 ms，尚无整机收益结论。复现脚本扩大至 5 种行数，需要重新验证。请勿启用 BF16 替代路由投影，独立测试中它改变过入选专家集合。

## CPU 准备

在本目录运行。将 `P4` 指向代码仓库的 `experiments/hy4_four4/reproduce_p4`，`WORK` 指向仓库外的空目录。两个版本独立测量，每次使用全新的目录。下例将 `V` 换成 `fastids` 即可检查另一版。

```bash
V=rpc
python3 -B -m unittest -q test_router28.py
python3 -B "$P4/prepare.py" "$WORK/control" --variant "$V" --source-only
python3 -B stage_router28.py --p4 "$P4" --variant "$V" \
    --src "$WORK/control" --out "$WORK/check" --source-only
```

两个版本各有 406 个源码清单条目。这里只改一个文件，原始 SHA-256 为 `4728681d49aacf8fac59f4c6751f55d968fd2c8930f958c70124916381ca2397`，候选为 `85fad8548153a2835cd5872554f02d77b331e6ebeea319137af57a6719ad76b5`。首轮检查保留原仓库与控制组，不启动服务，也不生成可启动脚本。

## 单卡校验与服务验证

按原 P4 说明完成插件和所有原生库的构建与验证。将 `SRC` 设为完成验证、包含 `hcu_vllm_das/` 的原版最终插件目录，`MODEL` 设为对应的 safetensors 模型目录。单卡命令只暴露一张已分配的空闲卡，沿用原 Torch、Triton 与 DTK 环境。校验仅读取两层的权重和偏置，核对原始张量哈希，无需导出模型文件。

```bash
TRITON_CACHE_DIR="$WORK/probe-cache" python3 -B -u probe_router28.py \
    --src "$SRC" --model "$MODEL" --report "$WORK/probe.json"
python3 -B stage_router28.py --p4 "$P4" --variant "$V" \
    --src "$SRC" --out "$WORK/trial" --report "$WORK/probe.json"
```

报告须通过 10 组单卡测试，每组 3 次比较有序 ID 和 FP32 权重的原始位模式。脚本只为各组中位耗时皆缩短的候选生成启动器。原 `serve.py` 对修改后的源码会报哈希不匹配，所以使用新目录中的 `serve_route28.py`。它只替换目标文件对应的预期 SHA，保留原有模型、配置、其余源码和原生库校验。两个 MQA 文件中允许变化的库指纹仍由启动器核对。生成后请保留原 P4 目录的位置。

下例按照原 P4 参数准备一次启动配置。设置好原来的四卡设备、网络和端口，勿继承单卡测试的可见卡限制。加 `--start` 才会实际启动。控制组使用相同的新启动器和相同的插件目录，去掉 `--route28`，换全新的 `--run` 目录与独立缓存，单独执行。

```bash
python3 -B "$WORK/trial/serve_route28.py" --variant "$V" --route28 \
    --src "$WORK/trial/src" --model "$MODEL" --tokenizer "$TOKENIZER" \
    --run "$WORK/run-b" --devices "$DEVICES" --port "$PORT" \
    --address "$ADDRESS" --interface "$INTERFACE" \
    --mqa "$MQA" --mls "$MLS" --resident "$RESIDENT" \
    --resident-results "$RESIDENT_RESULTS"
```

`--route28` 将 `HCU_HY4_FLASH_ROUTE28` 写为 1，省略时显式写为 0。仅允许 gfx938 64 CU、PCP4、连续 FP32、8,192～16,384 行、512 个专家、16 个输出、缩放 1.0 或 3.998。编译或图捕获过程、预计算分数及不支持的布局使用原核。每个 worker 首次命中时复算原核，若不一致则恢复原结果并停用此设备的候选。

分别预热两桶，核对四个 rank 的 `HY4_ROUTE28 exact=True` 相关日志和调用计数。出现 `fallback=mismatch` 或未命中时不计作有效改进。性能对照使用原客户客户端、相同缓存命中和并发，单独验证输出与精度。回滚时使用原始插件与原始启动器。
