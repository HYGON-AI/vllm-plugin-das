# 127 单 D 内部诊断

此目录只提供前台命令。主调度负责核实 D 所有权、节点可用性、服务就绪和退出回收。只在 127 的原 D 容器里运行，需在 P 完全退出后启动 D。

```bash
r=/model_copy/chenhw5_hy4_night_20261216/d_run
python3 -Bu launch.py --run-dir "$r" --check-only
python3 -Bu launch.py --run-dir "$r"
```

正式启动需要新目录或没有正式运行过的检查目录。启动器核对旧版脚本和配置 SHA，按 opt03tail 的选项启动，沿用原来的本机编译缓存。实际配置和 PID 见 `$r/state.json`，服务日志为 `$r/services/d16/server.log`。调度端应给核实后的 wrapper_pid 发 SIGTERM，并等待原包装器回收子进程，最长约 130 秒。原包装器的 phase 字段即使就绪也会保留 service_starting，测量前需要独立确认本机就绪。

```bash
python3 -Bu bench.py --run-dir "$r" --base http://127.0.0.1:29430 --timeout 1200
```

客户端固定直连本机，禁用系统代理和重定向。D 保留原 KV consumer 启动设置以满足插件条件，客户端不发送 KV 传输参数，全程不调用其他角色，也不清空缓存。先跑 512 和 4097 token 的探针，再按 DP rank 固定路由。首批 16 条各在一张卡上建立一份本地长前缀 KV，后续逐卡沿用共同前缀，仅计算新增后缀。再复访全部请求、预热 2 次，最后测量 16 并发、160 条请求。每卡各 10 条不同的合成请求，原始输入 103680 token，其中共享 98960，每条不同的部分 4720，输出 848。默认一轮，传 `--repeats 2` 可复测。调度紧张时可用 `--count 16` 跑一次短档。加 `--short-only` 只跑短探针。整体客户端硬超时从预检开始计，返回 124 表示超时或终止，需由上层调度正常回收服务。

主结果在 `$r/bench/summary.json` 的 measurements 列表，明细和前后 metrics 在 `$r/bench/bench/`。每卡输出 TPM 按 16 卡折算。读数来自 W4A8、DFly5 模拟 70%、固定合成 token ID 和手动按 rank 复访。使用 25 ms 内部延迟目标。缓存末块重算最多允许每条 256 个 token，同时独立报告是否满足 99.9% 的命中门槛。若每条重算 256 个 token，命中率为 99.753%，不满足该项。即使满足门槛，结果也只供内部诊断，不能作为客户套件验证成绩。

`python3 -B check_offline.py` 仅模拟计数器与数据构造，禁用了网络调用。它不会启动服务，不会加载模型，不会产出性能数据。

夜间调度使用 --bucket 256k --timeout 6600 --repeats 2 后，再运行 --bucket 1m --timeout 10800 --repeats 2。第二组使用 306688 输入、288912 共享前缀、524 输出，保存到 bench_1m/summary.json。两组独立建立本地缓存。
