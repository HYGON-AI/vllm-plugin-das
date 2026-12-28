# HY4 Flash W4A8 MLS 预填充专用模板

此目录只含项目自有的模板修改、C ABI 启动代码和构建脚本。构建时需另行提供已授权的 DeepGEMM 源码。预处理、IPC 工作区和同步协议沿用原版，项目插件通过单独的共享库选择预填充模板。构建不会安装软件、修改 DeepGEMM 工作树或启动 GPU 任务。

## 本地重建

- DeepGEMM 提交 `00880bd30d2a78ea94ca0ce9c8b799e917475eb0`。Git 仓库须已包含这个提交以及对应文件，当前工作分支不影响构建。亦可提供该提交的原始导出目录。两种方式均校验 7 个文件的 SHA256。
- 构建脚本使用 Python 3.10 以上版本、标准库和 DTK 26.10 的 `aicc`。参考运行环境为 gfx938、64 CU、CPython 3.12、Torch 2.13.0 和 `deepgemm==2.1.0+dtk2610.torch2130.2612181344.g00880b`。
- 在本目录运行。先把 `DEEPGEMM_SRC` 指向本地授权仓库的根目录，编译器放入 PATH 或带上 `--compiler "$AICC"` 指定可执行文件。

```bash
set -eu
python3 -B build.py --deepgemm "$DEEPGEMM_SRC"
build_dir="$(mktemp -d)/mls"
python3 -B build.py --deepgemm "$DEEPGEMM_SRC" --out "$build_dir"
cat "$build_dir/manifest.json"
```

第一条 Python 命令只在内存中校验输入和生成的两个文件。第二条命令使用外部空目录，编译后清理临时源码。输出有编译日志、核验清单和 `libhy4_mls_template.so`。生成物及日志仅供本地核验，请勿加入公开分支。

脚本对输入先校验再按固定行号修改，并校验输出摘要。改动包括准许 H1536、IH1536、TopK16 模板，处理 IH1536 只有三组缓冲区的等待操作，以及让 H1536 的搬运处理最后 512 字节。只放开模板可能越界或截断。生成的共享库同时提供通用对照与专用版本，保留原版启动器的参数赋值。编译结果要求与项目插件锁定的参考库完全一致。若二进制摘要不同，脚本会保留清单并返回失败。请先核对工具链和编译参数，保留原有摘要检查。

## 运行边界

使用包含 `mls_specialization.py` 及 `megamoe_w4a8.py` 调用点的 HY4 Flash 插件。四个 rank 必须使用同一份库、开关和启动设置。确认上述命令成功后，可在启动该插件的环境中设置下列变量。

```bash
export DG_W4A8_MLS=1 W4A8_HANG_FIX=0 DG_W4A8_MLS_DECODE_BF16=0
unset DG_W4A8_MLS_DECODE DG_W4A8_MLS_FORCE_GENERIC DG_W4A8_MLS_GRID
unset DG_W4A8_MLS_CACHED_COMBINE DG_W4A8_MLS_PULL_CTAS
unset DG_W4A8_MLS_PULL_HOT_CTAS DG_W4A8_MLS_L1_SCHED
export HCU_HY4_FLASH_MLS_SPECIALIZATION_LIB="$build_dir/libhy4_mls_template.so"
export HCU_HY4_FLASH_MLS_SPECIALIZATION=1
```

- 仅适用于 EP4、IPC、全局 512 个专家、每卡 128 个专家，H 和 IH 都为 1536，TopK16，截断值 10。插件校验参数结构大小为 224 字节。专用模板使用 grid 256、pull 32、hot 48、L1 调度 1。
- 每卡实际输入行数 T 满足 `1024 <= T <= t_max <= 131072` 才有资格进入专用模板。这个上限表明代码可接受的范围，未覆盖其中所有输入。单个服务的调度预算、整条请求长度和每卡实际输入行数须分别记录。
- 保留原版预处理，在同一个流上启动，捕图时退回原始路径。不要直接传裸指针调用本库。启动后需排查回退日志，并在四个 rank 的单独诊断 trace 中核对 `w4a8_mls_fused_kernel<1536,1536,16,1,false,true>`。
- 对照组将 `HCU_HY4_FLASH_MLS_SPECIALIZATION` 设为 0，保持权重、路由、缓存条件和并行配置相同。先覆盖 1023、1024 和约 10240 行，核对四个 rank 的输出、回退行为和稳定性。再分别做无 profiler 的客户负载验证。脚本只验证构建，无法证明模型精度或吞吐收益。
