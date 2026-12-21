# HY4 Flash W4A8 · 811 项目代码备份

此分支保存截至 2026-12-18 的 P、D 和 PD 代理代码历史。P 和 D 在各自的实际部署中验证。分支工作区保留 P 端的 `7af89bac` 版本。D 端及代理通过保留历史的合并提交纳入同一备份分支，没有将两个部署分支的文件直接混成一份运行代码。

| 用途 | 提交 | 验证范围 | 查看方法 |
|---|---|---|---|
| P 端 PCP8＋EP8＋MegaMoE，以及截至 12 月 16 日的 iHC、FlashMLA 和 IndexPool 优化 | `7af89bacb4f5c64bb3ced9991ba8702a16c804aa` | 12、18 号节点实际 P 服务。通过原生 PD 功能检查和 HumanEval32。性能测试以项目原始记录为准 | 当前分支工作区 |
| D 端 TP2＋DP2、无 EP、Graph＋固定 DFly5，以及窗口注意力、路由优化 | `5a7cafef9d7d8bae229d23d429e3a2dd0464e144` | 13 号节点实际 D 服务。与上述 P 端联测，通过原生 PD 功能检查和 HumanEval32 | `git show 5a7cafef:<文件路径>` 或从该提交建立独立工作区 |
| Mooncake PD 代理异常处理与 P 连接策略实验 | `5f21a793` | 独立代理通过 CPU 测试及 44 条原生 PD 请求，HumanEval32 为 32/32。性能和稳定性结论以逐档原始结果为准 | `git show 5f21a793:experiments/hy4_pd_proxy/README.md` |
| P 端 IndexPool 网格顺序候选 | `78ce6b8c` | 在空闲单卡完成逐位一致性与两轮六种形状微测。尚未完成整模型精度与正式吞吐对照，暂不作为已验证服务版本 | `git show 78ce6b8c:adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/pcp_grouped_mqa.py` |

两个保留历史的合并提交使用 Git 的 `ours` 策略。它们使 D、代理和单算子候选的提交对象随这个分支一起推送，同时维持当前工作区为已经部署过的 P 端源码。还原 D 端或代理时，从相应提交检出，按对应的 P/D 角色部署。不能直接将当前工作区当作 D 端源码。

仓库仅备份已提交的框架插件代码、单元测试和代理实验代码。模型权重、算子 wheel、节点镜像、启动配置、客户请求数据和本地性能原始记录不在此分支。完整性能数字与适用范围仍以项目实测报告为准。
