# V4 激活与 fork 边界（2026-12-14）

将继承 publication 的复验移入 `ProcessLocalLifecycle.run_once` 事务，再做外部
健康检查。同进程重复激活不重复注册；子进程的复验失败由 lifecycle 锁存，不能
绕过激活事务，也不能在恢复外部注册后直接重试。

## 不扩张 fork 支持范围

配套 Adapter runner registry 明确拒绝继承已激活的 factory：
`active runner registry inherited across fork; use spawn`。
本次保留该所有权保护，不将“移动一个分支”误写成支持父进程激活后 fork。
生产启动应使用 spawn/exec，在子进程独立初始化。

新增真正 `os.fork()` 的 CPU 回归，覆盖单独启用两种 owner、两种共同激活顺序：

- 父进程先发布、子进程尝试激活：明确拒绝，失败锁存，再次激活仍失败；
  父进程的模型注册、唯一 runner token 与健康状态保持不变。
- 父进程尚未发布任何 runner：子进程可独立激活该注册表，父进程保持未发布。
  这只验证注册表 CPU 生命周期，不给 GPU fork 颁发资格。
- 测试夹具使用真实 activation action ID，避免健康检查读取错误的 lifecycle key。

## 结果

| 源码组合 | CPU 结果 |
| --- | --- |
| Mixed 单独启用 | 111 passed / 20 peer-only skipped |
| FP8 单独启用 | 112 passed / 14 peer-only skipped |
| 两笔最新修复的真实 Git 合并树 | 199 passed / 零跳过 |

合并无冲突；同一运行使用已修复的 Adapter #337/#338 合并源码。保持共同模型/runner
所有权、量化配置分发、HT breakable capture、FP8 transport、无 speculative_config
与 PIECEWISE 容量边界。未运行设备服务、native Graph 或完整 HumanEval；CPU 通过
不替代最终 Core/Adapter/Plugin 组合的设备门禁。
