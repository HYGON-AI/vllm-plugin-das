# Qwen4 Fused EP Route-Mapping + MoE Sorting (`csrc/moe_sort/`)

借鉴 SGLang `#233` 思路，用单次纯 HIP C++ 内核将 `int8_asm` 的 EP 路由映射（原 Triton `_route_kernel`）、计数器清零与 `aiter.moe_sorting_fwd` 合并为单次 LDS 直方图 + 前缀和 + 排布发射（面向 Decode/MTP 档 `M <= 512`、`E <= 256`）。

## 构建与开关
- 构建：`bash adapter_extension/src/hcu_vllm_das/csrc/moe_sort/build.sh`（默认产物 `~/.local/lib/vllm-hcu/libmoe_map_sort_v1.so`）
- 开关：`VLLM_HCU_MOE_MAP_SORT=1`（默认开启；设为 `0` 回退 `_route_kernel + moe_sorting_fwd`）
