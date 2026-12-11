# Qwen4 QSA In-Place Output Gate Fusion (`csrc/qsa_gate/`)

纯 HIP C++ 128-bit `bf16x8` 向量化原地门控核，替代 `Qwen4ExpQSAAttention.forward` 中的 `flat_output * torch.sigmoid(gate)`，消除独立 `sigmoid` + `mul` 两次发射与 `[T, 2048]` BF16 临时分配，同时覆盖 10 层 Target QSA 与 MTP Draft QSA。

## 构建与开关
- 构建：`bash adapter_extension/src/hcu_vllm_das/csrc/qsa_gate/build.sh`（默认产物 `~/.local/lib/vllm-hcu/libqsa_gate_v1.so`）
- 开关：`VLLM_HCU_QWEN4_FUSED_QSA_GATE=1`（默认开启；设为 `0` 回退原实现）
