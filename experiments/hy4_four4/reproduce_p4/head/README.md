# iHC 输出头临时显存对照

该实验针对 HY4 Flash W4A8、TP1 PCP4 EP4、gfx938 和 vLLM 0.33 的 P 服务。默认关闭。只在已审核的 t34 插件副本上进行，沿用原有模型、调度预算、显存预算和算子表。

在 91% 预算的 C34 基线中，四卡 trace 有两次长间隔。每次都有两张卡的 480 MiB 分配告警。对应主机线程在最后一个 iHC post 与输出头转换之间调用 hipMalloc，随后多次 hipFree。编译代码在此处申请 FP32 矩阵，10,212 行 × 12,288 列约 478.7 MiB。其他尺寸的告警另查。

## 机制与边界

投影继续使用完整 FP32 矩阵和原生 rocm_unquantized_gemm，临时矩阵借用当前工作区。输出为独立的四列结果。归一化和门控仍用 FP32，最终转回输入类型。只有已锁定、容量足够且不与输入和权重共享存储的当前工作区才可借用。禁用微批重叠，捕图和不适用的尺寸沿用独立分配。禁止在层间保存工作区视图。

## 复现步骤

在容器内指定已准备好的插件源码根目录 SRC、新目录 DEST 和空闲的卡号 CARD。HEAD_DIR 指向本文件目录。

```bash
python3 -B "$HEAD_DIR/stage.py" "$SRC" "$DEST"
python3 -B "$HEAD_DIR/probe.py" --cpu
HIP_VISIBLE_DEVICES="$CARD" python3 -Bu "$HEAD_DIR/probe.py" > head-gpu.jsonl
```

probe.py 使用模拟工作区和 PyTorch linear 检测视图、边界和数值。GPU 版检查 1,024、4,097、10,210、10,212、10,214 和 10,240 行。还需验证实际 HCU 分发、编译图和四卡服务。

服务对照沿用 t34 的启动步骤，在独立副本上将插件路径切到 DEST、使用空编译缓存并设置 `HY4_P_HEAD_WORKSPACE=1`。重建插件文件清单并检查导入路径。按原口径预热，四个进程均需打印 `HY4 iHC head workspace` 且 active=True。核对代码生成是否还出现完整 FP32 中间矩阵，检查短题、两个长度的长文本及客户精度，用同样的 C34 数据复测。保留分配告警与失败请求。性能计时与采集 trace 分开进行。如需回退，恢复初始插件和独立缓存、取消该变量后重启。
