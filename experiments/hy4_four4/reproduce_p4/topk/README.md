# HY4 Flash 编码索引 TopK 复现

本目录复现 PCP4/EP4 预填充时压缩注意力索引的两个步骤。LightOp 的快速路径按每行 4 份压缩候选，再精确选择 512 个 ID。Triton 从 512 个候选中剔除最差的一项，按 ID 升序输出 511 个位置，保留平分时小 ID 优先的约定。这里使用配套 MQA 产生的编码分数。MoE 的专家路由 Top16 与本项独立。

## 依赖

- 在已能运行本分支 HY4 Flash 的环境中执行。原验证机为 gfx938、64 CU，DTK 26.10，Python 3.12，Torch 2.13.0，LightOp wheel `0.6.0+dtk2610.torch2130.2611302020.gecd21d`。编译需要可用的 `aicc`、HIP 和 hipCUB。单卡校验还需要原环境中的 Triton 和 LightOp Python 包。
- 准备本地 [HYGON-AI/lightop](https://github.com/HYGON-AI/lightop/tree/911fcd600023a7f440af68d8173c266448548df4) Git 仓库，确保包含提交 `911fcd600023a7f440af68d8173c266448548df4`。脚本从该提交读取 `csrc/kernels/topk/adaptive_topk.h`，核对 SHA-256 后在临时目录编译。无需切换 LightOp 分支，也不改动已安装的 wheel。此目录只提供项目的 HIP 封装、测试和构建脚本。
- `--src` 指向本分支中包含 `hcu_vllm_das/` 的目录。使用此版本的 `models/hy_v4_flash/mqa_rank_top511.py` 和 `top511_single.py`。运行前检查这两处内容，避免基准语义发生变更。

## 构建及校验

在本目录运行，提前设置 `PLUGIN_SRC`、`LIGHTOP_ROOT` 和 `WORK`。前两个变量指向上述源码目录，`WORK` 指向两个仓库之外尚不存在的独立目录。一个进程只暴露一张已分配的空闲卡。若 `aicc` 不在 PATH 中，可追加 `--compiler "$AICC"`。

```bash
python3 -B -m unittest -q test_single.py test_reproduce.py
python3 -B -u reproduce_topk.py \
    --src "$PLUGIN_SRC" --lightop-root "$LIGHTOP_ROOT" --work-dir "$WORK"
```

仅做 CPU 编译时追加 `--build-only`。此模式只生成 `build/`，再次完整验证请使用新的工作目录。不会启动服务或安装依赖。

1. 脚本从集成文件恢复双排序版本，核对对照代码 SHA-256。随后用 5 组常见形状、4 类边界输入和 Graph 回放验证单排序，覆盖重复 ID、非法 ID、短前缀和编码正负零。
2. 在 11 组形状和分布上比较已安装 LightOp 与本次构建的库。每组 3 次检查分别要求 Top512 的候选 ID 多重集完全相同，最终 Top511 与双排序基准逐位置完全相同。计时仅覆盖各自微测核，完整吞吐以服务测试为准。
3. 单卡验证写入 `$WORK/top511.json` 和 `$WORK/lightop_topk.json`。构建记录见 `$WORK/build/build.json`。编译器版本可能影响库哈希，脚本仅在上述比较通过并复核二进制哈希后生成 `$WORK/src/hcu_vllm_das/`，并且只更新副本中的库哈希。校验失败请检查日志，勿手动绕过哈希或精度检查。
4. 原验证机实际加载的 `libhy4_top512_qualified.so` SHA-256 为 `c6135fff90740b61345f95f2965aabf73d849ca40e129721c3a4631748eaad0a`，原头文件 SHA-256 为 `762ea996c15fa230391cee8be258e53d80a86947019ca17c9505fdc78314a5ff`。生成的二进制、验证数据和编译缓存请保留在工作目录。

## 服务验证与回滚

在启用编码 MQA 的原 P 服务启动环境中设置以下变量。确保所有 worker 都优先导入新目录，启动目录不要包含另一份同名包。

```bash
export PYTHONPATH="$WORK/src${PYTHONPATH:+:$PYTHONPATH}"
export HCU_HY4_FLASH_TOP512_FAST4=1
python3 -c 'import importlib.util as u; print(u.find_spec("hcu_vllm_das").origin)'
```

分别预热 256K 与 1M 的真实请求。核对 4 个 rank 的 `HY4_TOP512_FAST4 check=True` 及形状、后续计数和 `fallback` 日志。各 rank 在两档宽度、大小批首次命中时复算原版最终 ID，逐项不一致即报错。不支持的形状、图捕获、找不到库或库哈希不符时使用原路径。仅设置变量不足以证明命中。正式测量沿用客户脚本和缓存口径，另行验证整模精度。回滚时关闭该变量，恢复原 PYTHONPATH 并重启相应 worker。

HIP 封装编译时使用上游 LightOp 的头文件。若要分发编译产物，请同时遵守该版本上游的 LICENSE 和 THIRD_PARTY_NOTICES.md。
