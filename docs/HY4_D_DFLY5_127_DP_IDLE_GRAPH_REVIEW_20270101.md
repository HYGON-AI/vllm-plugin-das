# D8 DP 空闲 rank 与动态 query 宽度复核

检查了 DP8/EP8 的 DSpark/DFly graph 入口和 127 运行日志。当前 DFly5 实际使用 query width=5 的专用路径，日志出现 `(1, 5, 32, 576)`、`(1, 10, 32, 576)` 等按 active request 数成倍的 query rows。DP8 graph wrapper 要求 `num_tokens_across_dp` 维持统一 padded token slots，D8 Mega 还要求固定 tail=8 和图输入形状。

因此不能直接把 inactive DP rank 改成动态 K 或零行来省掉 verify。这样会破坏 DP collective 和 FULL_AND_PIECEWISE replay 的形状契约。社区的 idle-rank K 复用思路只有在同步元数据、dummy row 和 graph capture 一起改动后才可移植，当前版本先不做未经验证的热改。
