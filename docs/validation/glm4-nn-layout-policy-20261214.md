# GLM4 NN：IPC 与实际布局编译身份

## 修复边界

- `ipc_cache` 缺省或显式 `zero_copy` 在硬件检测、模型访问、重排和导出注册前退出。
  不替换 daemon 共享存储；显式 `copy` 仍可优化 engine 自有权重。
- 保留开关和源码的环境编译因子。在成功的 after-load 转换后，将实际 NN layer
  名称、布局版本和 resolved Worker 发布到 Core 已参与 `VllmConfig.compute_hash()`
  的 `additional_config.hcu_glm4_nn_layout`，早于首次 AOT cache 查询。
  未执行 callback 的 OfficialWorker 保持 TN 且没有该声明，因此不能复用 NN key。
- 不依赖 Core 忽略的 `ParallelConfig.worker_cls` hash；保留其他 additional_config
  项。活动期修改 Worker 或布局声明会被 health check 拒绝。
- 保留既有源代码、kill switch、factor owner、导出 owner 的健康检查。

## 验证

真实 Core 的 CPU 合同覆盖 IPC 共享指针不变、copy 独立重排、默认 Adapter 与
显式 OfficialWorker 两种布局的 AOT key，以及同一 cache root 中两种切换顺序。
多进程用例检验官方 key 分离，不宣称执行了设备 AOT artifact 或实测显存峰值。
after-load 准入测试另行断言实际 callback 发布的 layer 集合。

模型加载、分片导出、共享别名、流式拷贝、同目录重载、编译因子和派发回归均在
隔离源码 PYTHONPATH 下执行，没有覆盖安装包。未重跑 gfx936 全模型精度。

五个 GLM4/NN 合同文件合计 151 passed、零跳过；包含两个方向的独立进程缓存
切换。最初 scratch 包漏传 skills 文档导致配方检查失败，补齐同一仓库文档后
完整重跑通过；未修改测试断言规避该错误。
