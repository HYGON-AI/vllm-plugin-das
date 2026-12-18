# IPC 契约与排查案例

## 判定缓存是否可复用

| 变化 | 判断与动作 |
|---|---|
| checkpoint、有效层数、权重解释、dtype、量化格式、scale、transpose/shuffle、存储 ABI、rank/设备/专家分片 | 影响缓存权重时使相应缓存失效。相同 tensor shape、每卡 expert 个数或同一个模型目录都不足以证明相同分片。 |
| forward、kernel ABI 桥接、engine 容量或 scratch | 先证实权重身份、native key 和布局未变，再核对 runtime 兼容。容量可能改变 wrapper、模块遍历和 canonical 名；按受影响方向验证。 |
| 旧 producer 与新 consumer，或代码变化尚未分类 | 先保留活 owner 和冻结的配置、原 key 与 manifest。只能使用当前实现支持的迁移契约。历史 MiniMax sidecar 绑定父配置/manifest 字节、原身份、明确审查的源码前后 SHA、当前契约、验证器和数值证据。未知变化继续拒绝。 |

fingerprint 的证据强度取决于实现：配置、shard stat 或 safetensors 元数据不能替代逐 tensor 内容、stride、dtype、alias 和 storage 的实测。源码中同时含 forward 和权重后处理时，不以整文件排除的方式放行改动。

## 按症状查第一处偏差

| 症状 | 优先检查 |
|---|---|
| cache miss、重启偶发或 socket 无响应 | 查完整 socket 路径含 UUID、stage、role 后缀，父目录与访问权限、owner PID/出生时间、宿主 boot ID、namespace、GPU UUID、socket inode、manifest 或 generation。按当前协议为新 client 重新导出 handle；旧 PID 文件和磁盘 manifest 不能证明进程还活着。 |
| meta、设备不匹配或首请求 null-pointer | 检查注册 tensor 之外的普通引用：router correction bias 是否指向本 rank 已加载的完整向量，top-k/indexer scratch 和 completion counter 是否在 engine 实际设备上创建并同步别名。沿同一对象链检查；不要复制整套权重掩盖问题。 |
| 权重动过两次或输出异常 | 对照 producer 发布前和 consumer 恢复后已处理权重的 pack/scale、marker、expert map 和共享关系。HIPC 永久 pack 只做一次；dynamic activation 量化、排序和执行状态留给 engine。支持一种 Channel-FP8 或 SlimQuant 格式不能外推到其它格式。 |
| 短/长上下文单向 IPC 失败 | Kimi 3.1 的 dense/sparse wrapper 曾把同一 indexer 同时注册在 outer/inner，canonical 名随遍历变化。已有明确 owner 时保留唯一模块注册，其余调用引用同一对象。验证受影响方向的路径、参数和 alias；已发布的旧命名 schema 不会自动更新。 |
| PP draft 等待或部分 rank hang | Kimi 旧 PP2 DSpark 路径只有末级建 draft，本身使用独立 role/拓扑，末级用普通 safetensors 避免 WORLD fast loader 等待不参与的前级。目标与 draft 各自验证 key、rank/role 和 tied/shared 权重绑定；配置一致性由所有相关 rank 参与并统一失败，避免一部分跳过 collective。 |
| zero-copy 仍报显存不足 | 将 daemon 常驻权重、可能重叠的 target/draft storage、engine 启动 snapshot、workspace/warmup 峰值和 KV 预算一起核对。用实际去重证据解释重叠，不凭 GPU utilization 判定空闲，也不将历史 util 值直接套用。 |

## 进程、证据和来源

- 预检参数和完整 Unix socket 路径后再读盘。连接和状态等待有总截止时间；失败后记录首个异常 rank。ready 之后继续监控 daemon 子进程，区分正常停止、异常退出和 engine worker 残留。zero-copy 的 owner 要在 consumer 生命周期内存活。
- 核对就绪日志的 PID 与本轮新进程一致。重启比对全部预期 role/rank 的 owner 与真实命中，再发同一请求。copy 模式会创建私有权重；验证 zero-copy 时核对实际映射/共享证据。停止后用有界轮询核对 owner、worker 和设备状态，信号返回不代表驱动资源已释放。
- 案例提炼自原 Kimi 插件 Skill 中的 preload、跨版本迁移，以及 Kimi 3.1 和 MiniMax 3.1 的 IPC 复盘。历史案例用于说明故障机制和证据边界。
