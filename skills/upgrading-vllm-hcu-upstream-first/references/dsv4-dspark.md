# DeepSeek-V4 Channel-FP8：DSpark 私有 AG-RS

28 V4/DSpark 来源：`7a0e4e84ece0f5a5509c314296a0b7e48fb20d42`。
v0.33 已拥有 DSpark 模型/采样/调度；本特性只扩展已有 Plugin 的 draft 接线。

- 只接原生 V4、Channel-FP8、TP1/PP1/PCP1/DCP1、DP8/EP 的 `deepep_auto` target。
  量化 owner、模型类型、runner 或拓扑不匹配必须拒绝，不能放宽到 V41 或任意模型。
- draft 使用复制的私有配置切到 AG-RS，并借用原 DP/EP groups；target 的配置对象、
  backend、communicator 与 `additional_config` 不得被原地修改。
- 保留 Core DSpark7/probabilistic、默认 async、query/workspace/Graph 生命周期；
  不通过关闭 Graph、更改 speculative tokens 或切 target 后端绕过问题。
- 重复 draft 配置保持已有 owner；原 V41/固定 LL 分支保持其既有边界。

`test_dsv4_dspark_cpu.py` 覆盖配置身份、原对象不变及错误拓扑/owner/runner 拒绝。
2026-12-12 nmz10 最终组合通过主/草稿 FULL Graph 与 DSpark 接受 token 功能探针；
同协议 HumanEval：28 156/164，33 158/164。此结果属于完整双仓组合，不代表
独立 draft 功能精度，也不覆盖其他拓扑或1M请求压力测试。
