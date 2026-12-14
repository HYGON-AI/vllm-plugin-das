# HCU vLLM 权重 Preload 适配

目标是让 producer 在每个节点的 GPU 上加载并保有处理后的权重，让 engine 在对应 rank 上严格映射该缓存。适配结果需说明支持的模型、量化、拓扑和重启边界。

## 模型适配的前置门槛

先在实际 vLLM 0.33 环境打通 preload。若目标模型还不能加载，先用已有支持的小模型验证当前栈的 producer、strict IPC 请求和仅重启 engine 后复用同一 producer。随后补齐目标模型建立 preload 所需的最小前置修复，验证目标权重的真实 IPC 请求和重启后再展开其他适配。小模型的验证不能替代目标模型证据。选仓先按升级 Skill 的归属规则读取配套 Adapter 的开发 Skill。

门槛通过后，模型适配过程中的服务启动、重启和迭代验证都走 strict IPC。保留兼容 producer，权重契约变化时重建受影响的缓存并重新验证。IPC 失配或缺失时定位并恢复 preload，磁盘启动仅用于独立对照和定位，不计入适配流程验收。

## 先确定当前实现

1. 从实际服务启动入口确认执行节点、工作目录和解释器。记录 vLLM 及实际启用的扩展版本、模块来源和入口；有对应源码时比对提交与相关未提交改动。读取当前 loader、daemon、parser 和量化恢复钩子，确定使用 native、模型扩展或 legacy 路径。见 [运行入口发现](preload-runtime-discovery.md)。
2. 以 checkpoint 配置与实际权重为准，确认目标层数/PP 切分、TP/DP/PCP/EP rank 与设备映射、target/draft、量化 pack/scale、启动参数和 GPU 可用性。需明确区分给 producer 的磁盘 loader、engine 的 strict IPC loader 和独立磁盘对照；已有匹配证据可复用。
3. 优先复用当前实现的加载、传输和身份校验。如果项目区分框架兼容层与模型扩展，按实际仓库规约和调用边界放置改动。先验证真实调用点、初始化顺序和子进程注册。旧私有 API、环境变量和 launcher 只作检索线索。

## 设置缓存与恢复边界

- node-local IPC。按节点、TP/DP rank、PP stage、GPU UUID、角色及专家映射匹配。daemon 按自身真实设备持有分片，zero-copy 时必须继续存活。共享文件系统只共享文件。
- 保留完整 native key，把模型特有权重身份和 runtime 兼容约束叠加在其上。根据配置与源码变化分别判断权重契约、运行时契约和未知变化；禁止通过改活跃配置、伪造 key 或关闭严格校验复用旧缓存。
- producer 完成永久 pack/scale/shuffle 后再发布。consumer 映射权重并恢复布局标记、expert map 与别名，按自身实际设备和容量重建 scratch/counter。检查 meta 残留、共享 storage 和稳定的模块注册名。
- 读盘前核对完整 socket 路径与权限、rank/role、端口、配置一致性和可用显存。使用短的真实任务目录；就绪须覆盖预期 owner，结合 manifest、进程出生身份和监听 socket 核对。详见 [preload-ipc-contracts.md](preload-ipc-contracts.md)。

## 验证与收尾

- 快速验证可采用覆盖相关层型的部分层配置，按当前资源选择并行规模。故障涉及 PP 或跨节点时保留复现所需拓扑。确认实际构造了选定层，选择与 checkpoint 兼容且能限制读盘和设备暂存的 loader；对 safetensors checkpoint，优先考虑普通 safetensors loader，除非已验证快速 loader 也能限制暂存。
- 首次端到端验证采用匹配的磁盘基线 → strict IPC 请求 → 保留 daemon 重启 engine → 同一请求复测。native IPC 验收显式关闭磁盘 fallback；模型专有 loader 按当前对应 strict 参数。核对各 rank/role 命中、同一 owner、无重复读盘/pack，分别记录加载、warmup 和请求表现。确认真实请求返回可用结果。生成文本和 token 的差异用于诊断，整模质量按任务约定的评测协议、指标和阈值判定。
- 局部改动只复测受影响路径。内容/stride/alias 疑点先做局部对拍，需要时再显式审计 tensor 字节、布局和 storage 共享；逐 tensor CPU 拷贝不计入正常加载耗时。部分层、health、数值等价、整模质量与性能分别陈述。
- 故障用例按改动选择，在隔离资源验证错 key/rank/role、owner 死亡或 cache 缺失。只清理由本任务管理的进程，按出生身份确认退出及资源释放。交付时记录实际版本、argv、拓扑、owner/manifest、命中/重启证据及未覆盖的组合。

## Engine 退出验证

同时检查 API、EngineCore、worker 和 coordinator 的退出日志以及设备资源回收。出现 SIGKILL 时，记录为强制回收。若栈和日志表明 worker 在退出窗口内仍在清理，可按当前版本的受支持选项延长窗口，然后重测。

在 BW1100 双卡的 Qwen3.8-Flash-Next-Mixed-w4a8（TP1 / DP2 / EP）上，使用 `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=30` 和 `--shutdown-timeout 45`，两个 worker 在约 23 秒内正常退出，API 和其他 engine 进程也没有被强杀。把这组参数视为该配方的已验证缓解，并为其他部署测量各自的退出窗口。
