# NC scheduler shape mismatch 离线分析

分析日期：2026-11-25 UTC。worktree/候选 diff 基线：`d23ac1856e74427e564120474343d99a3a514952`。只读部署树当前 HEAD：`0bf5dab4fd832044477f70611351d42a676d464f`；相关 backend、build wrapper、worker dispatcher 文件与 worktree 相同，不能把两个仓库的 HEAD 混写。

结论：异常证明 **传入的 decode token 总数与请求行数不能组成内核要求的矩形 Q**，但不能单凭 `15/2` 断言真实请求长度就是 `8+7`。当前代码存在可直接追踪的另一条触发链：**DSpark 按 DP 全局请求上界补齐 token，eager descriptor 却保留本 rank 的请求行数**，随后把补齐 token 数当作 `num_decode_tokens`。本机历史日志中的 `112 tokens over 15 decode rows` 与这条链吻合：固定 7-token query，112=16×7，而 metadata 只有 15 行。

**因果性新证据后的首选修法：runtime causal 时不走 NC builder。** 当前 checkpoint 的 `dflash_config.causal=true` 被实际 runtime resolver 读取，而 wheel K3 draft 构造器仍硬编码发布 NC capability；插件 builder 只检查 capability/FP8/page geometry，没有检查本次 causal。首选候选改为 `0002-dspark-respect-causal-config.diff`（未应用），在插件构造 hook 收敛 K3 capability，并增加每次 build 的 runtime causal gate。原 `0001` padding diff 降为真正 NC 查询布局问题的备选，不能解决真实 `[8,7]` ragged，也不是当前 causal 模型的首选修法。

`VLLM_HCU_K3_FLASHMLA_NC=0` 不生效的直接原因是**活跃代码没有读取这个 env**；不是其它 env 把 0 覆盖成 1。NC 分支在 `6dfa09b` 中已经存在，不能归因于本轮 hisparse 提交。详见 §4.4–4.7。Kernel 符号的两个 `true` 已按模板层次拆分，但本机缺少匹配版本的定义头文件，正式参数名/布尔语义仍未核实；不把符号字面值写成已证实的 causal mask。

## 1. 范围、证据与限制

- 工作目录：`/pod/workspace/wt_hisparse_nmz20`，交付物均在此目录。
- 部署代码只读：`/pod/vllm-plugin-das-2801-fork-31pro`；wheel 只读：`/usr/local/lib/python3.10/dist-packages/vllm`。
- 下文 `P/` 指插件仓库根目录，`V/` 指上述 wheel 的 `vllm/` 根目录，`W/` 指 `/pod/workspace/kimi31pro/`。行号是**未应用补丁**的当前文件行号。
- `P/vllm_hcu/v1/attention/backends/mla/flashmla.py` 在 worktree 与部署树逐字相同，SHA256 为 `44e292f9fe2a614130b5d6588a243278039a5842081a9f1e2d300e8454bd864e`。
- 用户给出的双机 DP2TP8、93 层、HumanEval batch_size=16、`15/2`、batch_size=1 后 10/10 成功，作为**现场报告**引用。本机检索的 20261124/20261125 日志及 handoff 非会话日志未找到这一事件的原始完整栈，因此未核实其实际 speculative-config、两 rank 请求数或 query offsets。后续用户补充了 checkpoint 的 causal 配置和 kernel 符号；本轮已复核本机配置与 Python 路由。
- 可核对的旁证：`W/log_dir/20261123/kimi3_iLB_dp2_tp4_nmz22_20261123_162354.log:23` 记录 **12 层、DP2TP4、enforce_eager、num_speculative_tokens=7、max_num_seqs=16、DecodeBench**；`:947–965` 给出下述同一路径和 `112/15`。这不是用户这次真实 prefill/93 层的事故日志，不混作同一次实验。
- 全程没有启动服务、bench、评测或 GPU 检测，没有导入 torch/vLLM，也没有初始化 CUDA/HIP。没有重跑历史 GPU 任务。

## 2. 精确调用链与变量来源

### 2.1 DSpark 调用侧：真实 query 与 padding 的来源

1. `W/start_dpep_iLB_fork.sh:147–149`：

   ```bash
   --speculative-config "{...\"num_speculative_tokens\":${KIMI3_DSPARK_NUM_TOKENS:-7},\"method\":\"dspark\",...}"
   ```

   默认 7 可被环境变量覆盖，不能当作事故运行的已核实值。

2. `V/v1/worker/gpu/spec_decode/speculator.py:93–101`：

   ```python
   self.num_speculative_steps = self.speculative_config.num_speculative_tokens
   self.max_num_reqs = self.scheduler_config.max_num_seqs
   self.max_num_tokens = self.scheduler_config.max_num_batched_tokens
   ```

3. `V/v1/worker/gpu/spec_decode/dspark/speculator.py:40,49–55`：DSpark 继承 DFlash；`sample_from_anchor=True` 时 `L=self.num_speculative_steps`，否则 `L=1+self.num_speculative_steps`。**target 验证时的 1+N 与 draft query 的 N 不可混淆。** 本机 `/pod/Kimi-K3.1-Pro-DSpark-preview/config.json:67–72` 为 anchor=true、block_size=7、dflash_config.causal=true，仅代表当前本机 checkpoint。

4. `V/v1/worker/gpu/spec_decode/dflash/speculator.py:352,446–476`：

   ```python
   num_query_tokens = num_reqs * self.num_query_per_req
   batch_sync, num_batch_tokens = self._build_uniform_batch_dp_sync(...)
   batch_desc, batch_sync = dispatch_cg_and_sync_dp(..., num_batch_tokens,
       uniform_token_count=self.num_query_per_req, ...)
   num_reqs_padded = batch_desc.num_reqs or num_reqs
   num_tokens_padded = batch_desc.num_tokens
   draft_attn_metadata = self._build_draft_attn_metadata(
       num_reqs=num_reqs, num_reqs_padded=num_reqs_padded,
       num_tokens_padded=num_tokens_padded, ..., causal=self._group_causal)
   ```

   `V/.../spec_decode/speculator.py:414–431` 的关键计算：

   ```python
   num_batch_tokens = target_dp_sync.num_reqs * num_query_per_req
   return replace(target_dp_sync,
       num_tokens_across_dp=torch.full_like(..., num_batch_tokens),
       uniform_token_count=num_query_per_req, eager=False), num_batch_tokens
   ```

   这里用的是 **DP agreed 请求数上界 R**。该值的定义见 `V/v1/worker/gpu/dp_utils.py:38–40`；在 `:175–183`，非 FULL 场景使用各 rank 请求数的最大值。

   如果没有可匹配的图，`V/v1/worker/gpu/cudagraph_utils.py:448–466` 返回：

   ```python
   BatchExecutionDescriptor(cg_mode=CUDAGraphMode.NONE,
       num_tokens=num_tokens, num_reqs=num_reqs, ...)
   ```

   即 `T=R×L` 保留下来，行数却是本 rank 的 A。`V/v1/worker/gpu/dp_utils.py:249–277` 重用 sync 的分支直接返回该 descriptor，没有把行数提升到 R。**enforce_eager 不能可靠规避这个缺口。**

5. `V/v1/worker/gpu/spec_decode/dflash/speculator.py:295–319` 转调父类，并把 `self.num_query_per_req` 作为 L。父类 `V/.../spec_decode/speculator.py:264–330`：

   ```python
   query_start_loc_cpu = (
       torch.clamp(self.arange[:num_reqs_padded + 1], max=num_reqs) * L)
   # 若显式传 query_start_loc_np，则使用该数组并补 trailing zero-length rows。
   attn_metadata = build_attn_metadata(
       num_reqs=num_reqs_padded, num_tokens=num_tokens_padded,
       query_start_loc_cpu=query_start_loc_cpu,
       query_start_loc_gpu=self.input_buffers.query_start_loc[:num_reqs_padded+1],
       seq_lens=self.input_buffers.seq_lens[:num_reqs_padded], ...)
   ```

   因此 CPU offsets 的真实末端是 `A×L`，却允许传入 `T=R×L>A×L`。GPU offsets 由 prepare-inputs kernel 写出；`V/.../dflash/speculator.py:655–680,693–700` 已把额外 request 的 seq_lens 设为 0、offsets 设为最后真实 offset、query slot mappings 设为 `PAD_SLOT_ID`。这些初始化是候选补丁可以增加**虚拟 request 行**而不新增真实请求的前提。

### 2.2 build_attn_metadata → hcu_build → common build

6. `V/v1/worker/gpu/attn_utils.py:259–350`：`seq_lens=seq_lens[:num_reqs]`；每个 KV group 生成：

   ```python
   CommonAttentionMetadata(num_reqs=num_reqs,
       num_actual_tokens=num_tokens, query_start_loc_cpu=query_start_loc_cpu,
       query_start_loc=query_start_loc_gpu, seq_lens=seq_lens,
       block_table_tensor=block_tables[i], causal=group_causal, ...)
   metadata = attn_metadata_builder.build(common_prefix_len=0,
       common_attn_metadata=common_attn_metadata, ...)
   ```

   `causal` 可按 group 指定，来自 `DFlashSpeculator._group_causal`，见 `V/.../dflash/speculator.py:215–235`。

7. `P/vllm_hcu/patch/worker/op_opt/patch_mla_attention.py:407–418` 的 `hcu_build`：

   ```python
   result = builder(self, common_prefix_len, common_attn_metadata, fast_build)
   result.num_kv_actual_tokens = getattr(common_attn_metadata,
       "num_kv_actual_tokens", common_attn_metadata.num_actual_tokens)
   ```

   它调用保存的原始 MLA common builder；后面的 KV token/PCP 属性赋值发生在返回后，异常时根本未执行，不是 15/2 的计算来源。

8. `V/model_executor/layers/attention/mla_attention.py:2427–2479` 原始 `build`：

   ```python
   num_reqs = common_attn_metadata.num_reqs
   num_tokens = common_attn_metadata.num_actual_tokens
   query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
   seq_lens = common_attn_metadata.seq_lens
   non_causal_decode = common_attn_metadata.causal is False
   ```

   - runtime `causal is False`：`:2445–2470` 要求 builder capability 与 group flag；检查 active query 长度相同且 padding 只出现在末尾；随后 **`num_decodes=num_reqs; num_decode_tokens=num_tokens`**。该检查没有验证 `T == B×L`。
   - runtime causal：`:2472–2478` 调 `split_decodes_and_prefills(..., require_uniform=True, ...)`。HCU wrapper `P/.../patch_mla_attention.py:420–453` 保留 require_uniform，并根据 `is_prefilling` 决定 short-extend 策略。
   - splitter 位于 `V/v1/attention/backends/utils.py:798–838`。uniform 或 uniform+0-padding 的快捷路径 `:819–822` 返回 **`(num_reqs,0,num_tokens,0)`**，没有重新从 offsets 求 token 总数；混合路径 `:834–838` 才令 `num_decode_tokens=query_start_loc[first_prefill].item()`。

   注意：此 wheel 的 `CommonAttentionMetadata`（`V/v1/attention/backend.py:378–458`）**没有** `num_decode_tokens`、`num_decodes` 字段。请求中这两个“common”名字若指 `MLACommonMetadata` 才成立：它们是 builder 派生值，最终在 `mla_attention.py:2563–2577` 写进结果；不能伪造为上游 common 的直接输入。`num_actual_tokens` 的定义 `backend.py:395–397` 自己就注明可能包含 padding。

### 2.3 _build_decode → _build_nc_decode

9. `V/model_executor/layers/attention/mla_attention.py:2536–2560`：

   ```python
   self._build_decode(
       block_table_tensor=block_table_tensor[:num_decodes, ...],
       seq_lens_device=seq_lens[:num_decodes],
       query_start_loc_cpu=query_start_loc_cpu[:num_decodes+1],
       query_start_loc_device=query_start_loc[:num_decodes+1],
       num_decode_tokens=num_decode_tokens, ...)
   ```

   DCP>1 时 `seq_lens` 换成本地长度，但行维度仍为请求数（`:2539–2551`）；DP2TP8 不等于 DCP>1。

10. `P/vllm_hcu/v1/attention/backends/mla/flashmla.py:309–326`：

    ```python
    # ... request-major ... uniform query_len>1 ...
    if getattr(self, "_nc_ready", False) and self.non_causal_multi_token_decode:
        return self._build_nc_decode(..., num_decode_tokens, ...)
    ```

    这里没有检查 runtime `common.causal`，也没有检查 offsets 的 diff。

11. 同文件 `:419–425`：

    ```python
    num_decodes = int(seq_lens_device.shape[0])
    if num_decodes <= 0 or num_decode_tokens % num_decodes != 0:
        raise RuntimeError(f"nc scheduler shape mismatch: {num_decode_tokens} tokens "
                           f"over {num_decodes} decode rows")
    query_len = num_decode_tokens // num_decodes
    ```

    这里的 B 来自设备张量的**shape**，没有读取 seq_lens 的值；错误发生在 native planner 和 attention kernel 之前。`:446–464` 用 `L×num_q_heads` 规划 scheduler，要求 `nsplits.shape[0]==B+1`。`:472–500` 按 `(B,L)` 维护固定 graph buffers/stamps。

变量汇总：

| 变量 | 来源/公式 | 是否可能含 padding |
|---|---|---|
| A / `num_reqs`（propose） | 本 rank 真实请求数 | 否 |
| L / `num_query_per_req` | DSpark N，或 checkpoint 使用 anchor+N 时 N+1 | 固定 query block |
| R / `target_dp_sync.num_reqs` | DP 同步的请求上界 | 是 |
| T / `num_tokens_padded` | descriptor token 数；常见为 R×L | 是 |
| B / `num_reqs_padded` | descriptor.num_reqs，否则 A；eager 可退回 A | 与 T 独立 |
| `query_start_loc_cpu[i]` | uniform 时 min(i,A)×L | 末尾可重复，diff=0 |
| `num_decode_tokens` | 全 decode 时直接用 common.num_actual_tokens=T；分界路径才取 offsets[B] | 是 |
| `_build_nc_decode.num_decodes` | seq_lens_device.shape[0]=B | 包含声明的 padding 行 |
| NC `query_len` | 当前实现 T//B，而非 offsets diff | 必须与真实 L 一致 |
| `MLACommonMetadata.num_*` | 上述 builder 结果字段 | 同上 |

## 3. NC 不变量及 15/2 的含义

内核收到的是 `[B,L,H,D]`，不是能随请求变化 L 的 packed query。证据：`V/v1/attention/backends/utils.py:949–962` 的 `reshape_query_for_spec_decode` 检查 total_tokens % batch_size 并 `.view(B,L,H,D)`；`P/.../flashmla.py:777–779` 使用同一 reshape。约束包括：

1. B>0，物理 token 数 T=B×L，L>0；当前 NC forward 专门分支还要求 L>1（`:618`）。
2. **真实 active query 的 offsets diff 全部等于 L**，请求按 request-major/token-minor 排列。整除只是必要条件。例如 `[6,8]` 总数 14 可以整除 2，但 `.view(2,7,...)` 会把请求 2 的一个 Q 分给请求 1 的 KV，可能静默串请求。
3. 允许已有 graph/DP 的 trailing padding：逻辑 diff 可以是 `[L,L,0]`，物理 Q 却仍是 3×L；padding rows 的 seq_lens=0、slot=PAD，不代表真实 shorter request。不能把这些 0 当作 ragged query，也不能拿 logical offsets 末端覆盖物理 token 总数。
4. block_table 与 seq_lens 的行数相同；expanded table 的 64-token page、pool clamp、scheduler 的 B+1 splits 与实际 Q 形状一致。graph buffers 的地址与捕获 launch geometry 必须稳定。
5. 非因果 query 必须保留其可见 KV 范围及 `causal=False`；causal draft 必须保持 `causal=True`。名称 NC 或 group capability 不能代替 runtime causality。

`15%2=1` 说明当前 B、T 不能组成矩形，但具体可能是：

| 假设 | 可观察 metadata | 当前源码下的解释 |
|---|---|---|
| 真正 ragged：8+7 | offsets=[0,8,15]，B=2，T=15 | 内核不支持。runtime causal=False 时当前 common builder 应更早抛 uniform-query ValueError；causal=True 的 splitter 通常把不同长度分开。因此该解释还需要版本差异/错误分类等证据。 |
| DP token 补齐，漏补行 | 固定 L=5，offsets=[0,5,10]，B=2，T=15 | 全局 R=3，本 rank A=2；eager 返回两行但保留 15 tokens，可沿上文代码直接产生该错误。L=5 是举例，不是事故已核实配置。 |
| token bucket/字段不一致 | 固定 L=7，offsets=[0,7,14]，B=2，T=15 | 不是 R×7 型 padding；需核对 descriptor/capture bucket/版本及谁传入多出的 1。候选补丁不能猜测它应属于哪一行。 |
| trailing zero 行未正确计入 | offsets 含 0-length tail，总数/行数来自不同 padding 规则 | 即使真实请求 uniform，也会报错；只记录 total/rows 无法区分。 |

历史 `112/15` 旁证更强：日志明确 N=7、当前 checkpoint anchor=true，112=16×7；15 个真实请求有 105 个真实 query，少声明一行 dummy request 正好解释多出的 7 tokens。仍缺逐调用 offsets 快照，故将其保留为**源码支持的独立 shape 失配机制**，而不是声称已在事故上完成闭环；因果性证据补充后，当前 causal 模型首选先修 builder 路由。

## 4. NC 开启条件与并发相关性

### 4.1 capability 从模型传到 KV spec

本次 K3 draft 的直接链是 `V/models/kimi_k3/nvidia/dspark_mla.py:66–82` 显式传 `non_causal_multi_token_decode=True` → `V/models/kimi_k3/nvidia/mla.py:144,156` 存入 K3 **自己的** `MultiHeadLatentAttention` → 其 `get_kv_cache_spec()` 在 `:419–434`（关键 `:433`）直接发布到 `MLAAttentionSpec`。该对象继承 `AttentionLayerBase`，不能把它误写成经过通用 `MLAAttention` 构造器。通用 `V/model_executor/layers/attention/mla_attention.py:455,1297` 另有同名字段链，但不是此 K3 构造的直接落点。

`P/.../patch_mla_layer.py:36–44`、`P/.../patch_mla_attention.py:61–67` 中的 False 是 `require_exact_signature` 检查的**函数形参默认值**，不是运行时强制设置。两个 adapter 的 `hcu_init` 均按原参数调用 `original_init`（`:65–66` / `:203–204`），不会覆盖调用者显式传入的 True，也不是 NC env 的读取点。

`V/v1/kv_cache_interface.py:562–564` 注明这是 **group capability**，runtime metadata 仍决定 causal/NC；`:604–605` merge 对成员取 `any(...)`。能力标志为 True 与一次调用 causal=True 在逻辑上可以共存；错误在于 builder 用能力标志直接调度 NC 专用构造，遗漏本次 runtime causality。

common builder 在 `mla_attention.py:2296–2298` 从 kv_cache_spec 读取该 flag。插件 builder 在 `P/.../flashmla.py:247–280`：

```python
spec_nc = getattr(kv_cache_spec, "non_causal_multi_token_decode", False)
subpage = page // 64 if isinstance(page, int) and page > 0 and page % 64 == 0 else None
if spec_nc and subpage and self.is_fp8_kvcache:
    # 建立 persistent expanded block-table registry
    self._nc_ready = True
```

`is_fp8_kvcache` 来自**本 group** dtype（`:235–240`），其辅助函数 `P/vllm_hcu/v1/attention/backends/mla/kv_dtype.py:55–63` 会在实际 storage 是 BF16/FP16 时降为 auto，不应拿 target 全局 fp8_ds_mla 推断 draft 一定走 NC。draft 构造时 dtype scope 见 `P/.../patch_kimi_k3_dspark_draft_attention.py:90–119`、`P/vllm_hcu/models/kimi_k3_dspark.py:61–79`。

报错本身说明当时 `_nc_ready` 和 group flag 均为真，否则到不了这段断言。它不证明 kernel 已执行，也不证明实际 forward 是非因果。

### 4.2 NC builder 名字与实际 causal 模式不同

`P/.../flashmla.py:315–318` 根据 capability 进入 `_build_nc_decode`；但 forward 在 `:611–622` 还检查 `not attn_metadata.causal`。当前本机 checkpoint 的 `dflash_config.causal=true` 经 `V/model_executor/models/qwen3_dflash.py:58–76` 和 DFlash `_group_causal` 可选择全 causal；插件 `flashmla.py:624–668` 还有专用 causal draft CAT 路径（`causal=True`）。所以 **NC builder 的 shape 错误也可以发生在 causal draft**，不能据函数名把全 causal DSpark 改成非因果。

### 4.3 单并发为何看起来正常

单请求只含一个真实 query block，真正的 query 长度天然 uniform；某些调度下同步上界、descriptor 行数和 active 行数恰好相同。并发增加后，各 rank 的到达/结束、prefill/decode 进度和图命中情况可能不同，A<R 的窗口增多。此时 token padding 与行数各走一套规则就会暴露。

`batch_size=1` 的 10/10 是用户观测到的有效 workaround，不能证明 B=1 的所有路径都正确：任意整数 T 都能整除 1，旧断言还可能把 padding 误认作更长的真实 query。也不能保证两请求分别落在两个 DP rank 就一定复现；需要出现不均衡或相关 descriptor 形状。

### 4.4 为什么 NC=0 仍会进入：env 没有消费者

实际 full launcher `W/start_dpep_iLB_full_fork_fast_hisparse.sh:59` 导出 `VLLM_HCU_K3_FLASHMLA_NC=0`；另一个 `W/start_dpep_iLB_fork.sh:120` 导出 1。这说明 shell 文件里的值并不统一，但**不需要假设 launcher 覆盖来解释事故**：在当前插件 `vllm_hcu/`、wheel `vllm/`、`flash_mla/`、`lightop/` 活跃源码中，全文检索该完整 env 名为零引用。

`_nc_ready` 的条件完整见 `P/.../flashmla.py:247–280`：`spec_nc && page>0 && page%64==0 && is_fp8_kvcache`。`_build_decode` 的条件仅为 `_nc_ready && self.non_causal_multi_token_decode`（`:315–318`）。两个条件都没有 getenv、环境默认值或 `common.causal`。因此 **env=0、1 或不设对这两处判定没有影响**。现有会影响可达性的设置是 draft KV dtype/backend，例如 `VLLM_HCU_K3_DSPARK_DRAFT_KV_DTYPE` 和 `..._MLA_BACKEND`，它们改变实际 storage/所选 backend，并不是覆盖 NC env。

对之前要求的二选一，**按路径启用机制选 (b)**：DSpark capability 路径不依赖该 env，满足 spec/page/FP8 条件就自动进入；但须修正选项中的“env 只控制别的”——这个完整 env 名在已审计活跃源码中没有控制任何路径。不能描述成一个已实现的开关被其它默认值覆盖。实际代码缺陷是 **capability 被当成 runtime NC 选择条件**，故修复重点应是 causality gate。

### 4.5 历史：base 已经如此，hisparse 没改该文件

已执行用户要求的 `git log -S`、`git blame -L 240,330`、base/head diff 和祖先检查，原始命令及返回码见 [`NC_SHAPE_MISMATCH_HISTORY_EVIDENCE.json`](NC_SHAPE_MISMATCH_HISTORY_EVIDENCE.json)。

| 提交/比较 | 日期（提交记录 +08:00） | 核实结果 |
|---|---|---|
| `9956ac3` | 2026-10-28 07:55:20 | 引入 `_nc_ready`、`_build_nc_decode`、`_build_decode` NC 分支和 NC forward，单文件 +300 行；该条件从引入时就没有读取 NC env。 |
| `be8ade8` | 2026-10-28 08:06:42 | 在 builder class 上增加 `supports_non_causal_multi_token_decode=True`，使 common builder 的支持检查通过；不是读取 env 的改动。 |
| `b58c7a5` | 2026-11-11 18:38:21 | 改成按 group 实际 storage 计算 FP8 条件，可关闭 BF16 group 的 NC ready；不是本轮 hisparse 新增。 |
| 两个引入提交 → `6dfa09b` | base 提交日期 2026-11-23 | 两次 `merge-base --is-ancestor` 均返回 0。 |
| `6dfa09b..HEAD` | 当前部署 HEAD `0bf5dab` | `flashmla.py` diff 为空。 |
| `f6a943a..HEAD` | hisparse 范围 | `flashmla.py` diff 为空。 |

base `6dfa09b`、`f6a943a` 和部署 HEAD 的 `flashmla.py` Git blob 全部为 `8fd4771a4d1b4e98e1c0200881e41a373d33d9d2`。因此“base 的代码确实不走 NC，hisparse 把它改成默认 NC”**不成立**。base 也会在同样 capability/FP8/page 条件下进入；真正不含该分支的比较对象是 `9956ac3^`，不是 `6dfa09b`。运行表现不同仍可能来自 dtype、checkpoint、batch/DP 形状或选择的 backend，需有效配置证据，不能用代码未发生的变化解释。

### 4.6 checkpoint、metadata 与现场 kernel：分别判断

本机 checkpoint `config.json:67–72` 已复核：`sample_from_anchor=true`、`full_attention_causal=true`、`sliding_window_non_causal=false`、**`dflash_config.causal=true`**。这里的 causal 是 dflash_config 内的字段。实际 resolver `V/model_executor/models/qwen3_dflash.py:58–75` 按 `is_causal` → `dflash_config["causal"]` → layer_types 判定；DFlash 在 `V/.../dflash/speculator.py:57–60,215–235,476` 据此生成/传递 `_group_causal`。本配置没有 is_causal 覆盖，故该调用侧判定为 causal=True。`full_attention_causal` / `sliding_window_non_causal` 本身不是这段 resolver 读取的字段，不应只修改这些旧键来修复路由。

Python builder/forward 证据可明确划分：

| 层次 | 当前配置/行为 | 结论 |
|---|---|---|
| checkpoint/runtime resolver | dflash_config.causal=true → common.causal=True | 该 draft 按 causal 模式构造 metadata。 |
| KV spec capability | K3 构造器硬编码 True | 表示允许 NC 的能力，不等于这次请求必须非因果。 |
| metadata builder | capability + FP8 + page 条件，未看 runtime causal | causal 模型也可能进入名字为 NC 的 page-table/scheduler 构造。 |
| Python forward | `not attn_metadata.causal` 才走 `_forward_nc_fp8`；否则 draft CAT/generic 调用明确传 causal=True | **NC metadata 构造不等于调用 causal=False kernel**。 |
| 失败调用 | `_build_nc_decode:419–425` 在 planner/forward 前抛错 | 这次失败调用尚未发射对应 attention kernel；已有 profile 的 kernel 来自此前成功步骤，不能当成失败步骤已执行的证据。 |

`splitkv` 表示 KV 分块/分区计算这类执行组织，不能由名称判断是否使用 causal mask；causal attention 同样可以使用 split-KV。现场给出的符号：

```cpp
flash_fwd_splitkv_mla_kernel_fp8<
  Flash_fwd_kernel_traits_mla_qkvfp8<576,16,64,4,fp8,bf16,512,true,bf16>,
  true, ...>
```

两个 `true` 处于**不同模板层次**：第一个是 traits 类型的第 8 个模板实参；第二个是 kernel 函数的第 2 个模板实参。其正式参数名与语义必须对照匹配版本的定义；不能把两个都叫 Is_causal，也不能套用普通 FlashAttention 另一种签名。

**本轮模板核验的实际限制：**已检索本机 lightop、flash_mla、flash-attention 源码树及 /pod、/tmp、/opt 等目录的 C++/HIP 头文件，未找到这两个精确模板的定义。已用静态 `strings` + `c++filt` 在已安装 `flash_mla/cuda.cpython-310-x86_64-linux-gnu.so` 中核对到完全匹配的 bf16-query traits，以及外层 bool 的 true/false 两种实例，见 [`NC_SHAPE_MISMATCH_KERNEL_SYMBOLS.txt`](NC_SHAPE_MISMATCH_KERNEL_SYMBOLS.txt)。二进制记录的源码路径是 `/builds/dcutoolkit/deeplearing/flashmla/csrc/extension/flash_fwd_mla_kernel_fp8_hip.h` 及 `csrc/gfx93/decode/dense_qkvfp8/instantiations/../splitkv_mla_hip.cuh`；本机无 `/builds`，host 与抽查的 embedded AMDGPU ELF 均无 `.debug_info`。符号只保留模板值，不保留形参名。

因此当前能确认的是**runtime causal=True 与 Python native 调用传 causal=True**，不能写“已通过头文件证实该符号中第 X 个 true 就是 Is_causal”。现场 kernel 的 native mask 模板语义还缺匹配源码这一跳。已请求提供源码路径，同时继续完成其它分析；未联网搜索、未加载二进制执行，也未为此使用 GPU。若后续定义确认相应实参是 Is_causal=true，则最终表述应为“metadata/table 走了 NC 构造，kernel 仍是 causal”，不是“checkpoint 被改成非因果”。

### 4.7 首选插件修复落点与边界

**针对当前全 causal checkpoint，先修选择条件，避免错误进入 NC builder。** 新候选 [`../patches/0002-dspark-respect-causal-config.diff`](../patches/0002-dspark-respect-causal-config.diff) 未应用，基于原始 worktree 源码独立生成，不依赖旧 0001：

1. 在现有 `P/.../patch_kimi_k3_dspark_draft_attention.py::layer_init` 的两个成功分支（`:106–119`）中，`original_init` 返回后、KV spec/group/builders 收集前，按实际 draft config 解析 causality；causal 时设置 `self.self_attn.non_causal_multi_token_decode=False`。这正是 K3 `get_kv_cache_spec()` 读取的对象，不去改通用 MLA 默认值。
2. config 首选 `signature.bind` 后的 `arguments["config"]`（K3 decoder 的 draft config）；缺失才取 `arguments["vllm_config"].speculative_config.draft_model_config.hf_config`，再退到 model_config.hf_config，并限定 model_type=k3_dspark，防止把 target 模型配置错当 draft。解析优先级与实际 DFlash 一致；未知配置不猜测为 causal。只读配置，不把共享 cache config 或 checkpoint 文件改掉。
3. capability 可能在 group merge 中被其它层的 True 再次抬高，所以仅构造时清 flag 不足以普遍保证 runtime causal 不走 NC。候选同时给 `FlashMLAMetadataBuilder.build` 加每次调用的 `_nc_runtime_enabled = (common.causal is False)` 上下文，`_build_decode` 只有 runtime NC + capability + ready 才进 NC。`try/finally` 恢复上下文；capture 经 self.build 也经过该 gate。无需 kernel ABI 改动。
4. 不简单添加一个 getenv=0 就落到 generic：**真正非因果调用**的 generic fallback 当前仍可能变成 causal=True，所以无论 env 还是 runtime gate，都不能把真 NC 查询错误地导向 causal fallback。若将来实现有效开关，关闭 NC 且请求确需 NC 时应选择已验证的 NC backend/fallback 或明确拒绝。

该候选证明的是路由修正，不等于修复所有并发形状。即便不再进 `_build_nc_decode`，如果 causal 通用路径仍收到 T=15,B=2，`reshape_query_for_spec_decode` 也可能拒绝；page geometry、scheduler、padding 的剩余问题仍需后续验证。因此不能把绕开这个特定 RuntimeError 宣称为端到端已修复。

## 5. 修复方案比较

| 方案 | 代码位置/改动 | 正确性及风险 | 工作量 | kernel ABI |
|---|---|---|---|---|
| 首选：按 runtime causality 选择 builder | K3 draft 构造 hook 收敛 capability；FlashMLA build 传递每次 causal 判定，_build_decode 增加 gate | causal 调用不进入 NC builder；真 NC 保持 NC，未知配置不猜测。仍须解决独立的 T/B/padding 和 geometry 问题。 | 小；候选 0002 | 不需要 |
| a. 收敛 NC 触发条件，非 uniform 时走通用路径 | `P/.../flashmla.py::_build_decode` 检查 offsets diff；严格区分 active uniform 与 trailing zero padding | **仅加 guard 然后 fall through 不安全**。通用 builder 仍用 max_query_len 规划，forward 仍统一 reshape；通用 FP8/CAT 调用多处写死 `causal=True`。需要先实现支持 NC varlen 的正确 fallback，或显式拒绝。 | guard 小；正确 fallback 中/大 | 仅用现有每组 kernel 可不改；新增 native varlen 接口可能要改 |
| b. 按 query_len 分组 | `flashmla.py` decode metadata 增加 groups、builder 按请求索引建立组计划，forward gather Q/对应 KV table、逐组调用、scatter output/LSE；必要时调整 `P/.../patch_mla_attention.py`、`P/vllm_hcu/model_executor/layers/mla_runtime.py` | 每组保留真实 seq_lens 与原 causality。runtime NC 时 wheel common build 会更早拒绝 ragged，所以插件必须在该检查之前接管/拆分，不能只改 `_build_nc_decode`。各组不能复用同一 `_nc_bt_buf[:rows]` 或同一 scheduler scratch；否则后组覆盖前组。图捕获需按分组签名建稳定存储，或统一降级 eager。 | 中/大 | 不需要，复用现有 uniform kernel |
| c1. 调用侧修补 **固定 L 的 padding 行数**（仅真正 NC 布局问题的备选） | DSpark `_build_draft_attn_metadata` 进入父类前令 metadata rows=T/L；通过插件 exact-name post-import hook 实现，不改 wheel | 不改真实 query、不改 DP token budget、不改 causal、复用 prepare-inputs 的 dummy rows。仅接受 T%L=0 且 buffer 容量足够；不能解决真正 8+7 或 L=7,T=15 的异常。需要 GPU 验证 dummy rows/图重放。 | 小 | 不需要 |
| c2. 调用侧统一真正 ragged 的 draft group | `V/.../dspark/speculator.py:49–55`、`V/.../dflash/speculator.py::propose/prepare_dflash_inputs`、`V/.../speculator.py::_build_draft_attn_metadata`；以插件 hook/替换实现，部署 wheel 不改 | pad Q 到 Lmax 时须同步 input ids/positions/offsets/sample_indices/slot mappings/KV 可见长度与 DP descriptor。NC 下若 pad token 写进可见 KV，会影响真实 Q；只补 offsets 无效。按组拆分还必须保证跨 DP 的 MoE/collective 次数和形状一致，不能某个 rank 自行多跑一个模型 batch。 | 中/大，浪费 query/投影计算 | 正确 padding 或拆分可不改；细粒度 mask 可能需要新接口 |
| d. 运行规避 | 客户端全局 concurrency=1；`max-num-seqs=1`；或禁 DSpark | **仅 workaround**。max-num-seqs 限制每 rank，并不等于客户端全局单并发，DP padding/空 rank 仍须检查。禁 DSpark 改变功能和性能。 | 小，吞吐/性能损失 | 不需要 |

通用 fallback 具体风险证据：`P/.../flashmla.py:327–340` 按 max query_len 规划，`:660,692,747,761` 的常规 kernel 调用使用 causal=True；`_forward_nc_fp8` 的 `:824` 才显式使用 causal=False。因此不能把“没报 shape error”当作非因果语义正确。

## 6. 候选补丁优先级（均未应用）

### 6.1 首选 0002：causal 模型不进 NC builder

文件：[`../patches/0002-dspark-respect-causal-config.diff`](../patches/0002-dspark-respect-causal-config.diff)，具体落点见 §4.7。包含现有 K3 draft adapter、FlashMLA builder 的候选修改及新的 `tests/runtime_patch/test_flashmla_nc_causal_offline.py`。此候选不把数据 pad 成假的 NC query，不改 kernel。

### 6.2 旧 0001：降为 NC 查询布局/padding 的备选

**该旧 diff 保留作审阅，不是当前 causal checkpoint 的推荐方案，也不应与 0002 自动叠加。** 它修的是 uniform active queries + dummy padding 的矩形问题，不能处理真正的 ragged `[8,7]`；真实非因果 ragged 仍需 §5 的分组/正确 padding 或 varlen backend。后续如复用旧 diff，应先把其 DSpark 调用侧 hook 限定在已确认 runtime NC 的组，避免用补行掩盖 causal 路由缺陷。不能把它标成已实现的“真正非因果 ragged 修复”。

文件：[`../patches/0001-dspark-align-padded-nc-metadata-rows.diff`](../patches/0001-dspark-align-padded-nc-metadata-rows.diff)。基于本报告 head，4 个候选文件：

1. 新 `vllm_hcu/patch/worker/op_opt/patch_kimi_k3_dspark_batch_shape.py`：只 hook `DSparkSpeculator._build_draft_attn_metadata`，不改 DFlash 基类。绑定并检查已审计签名；固定 DSpark layout 时计算 R=T/L，以 R 替代不足的 metadata 行数，并检查 max_num_seqs/max_num_batched_tokens。显式 varlen query_start_loc_np 保持原调用，由原校验决定是否支持。
2. `vllm_hcu/patch/worker/__init__.py`：登记 exact-name hook，遵循仓库现有导入协调机制。
3. `vllm_hcu/v1/attention/backends/mla/flashmla.py`：增加 CPU offsets 校验；整除之外检查真实长度均等于 L、0-length rows 仅出现在末尾、offset 起点/数量合法以及 table/seq rows 相等。错误附 query_lengths，在调用 planner/写 scratch 前失败。
4. 新 `tests/runtime_patch/test_flashmla_nc_shape_offline.py`：标准库 unittest，用 AST 提取函数/方法、fake metadata 和 fake planners，不导入后端模块。

例：原来 A=15、L=7、T=112、B=15；候选补丁生成 B=16，CPU diff 为 `[7]×15+[0]`，seq_lens 末尾 0，物理 query reshape 为 `[16,7,H,D]`；15 个真实请求的 query 边界保持不变。

**适用边界：**此补丁修的是源码中明确的 DP padding 缺口。没有核实事故 L，故不声称已修复 `15/2` 事故。如果 L=5、R=3、A=2，同样归一化为 3×5；如果现场 L=7、T=15，仍明确拒绝，必须先追溯 token bucket/调用参数。真正 `[8,7]` 不会被补丁伪装成 uniform。

**未验证风险：**真实 planner/kernel 对 seq_lens=0 的 padding、eager/FULL graph 的 geometry、hook 的完整导入生命周期和吞吐影响未在 GPU 上验证；全 dummy 且 runtime causal=False 还会被 wheel 的 active-query 检查更早拒绝。L=1 的 NC forward 现有 `query_len>1` 分支也不在这次最小补丁覆盖范围。不能将本候选直接视作已验证部署修复。

## 7. CPU 验证：实际执行结果

本轮新增 0002 的标准库/fake metadata 验证 **12 tests passed**，3 个候选文件 compile 通过，runtime imports 为 []，未应用 patch。结果见 [`NC_SHAPE_MISMATCH_CAUSAL_CPU_RESULTS.txt`](NC_SHAPE_MISMATCH_CAUSAL_CPU_RESULTS.txt)：

```bash
cd /pod/workspace/wt_hisparse_nmz20
git apply --check patches/0002-dspark-respect-causal-config.diff
python3 patches/verify_nc_shape_candidate.py patches/0002-dspark-respect-causal-config.diff
```

覆盖 checkpoint causal 时清 capability、真实 NC 保持 capability、is_causal/dflash/layer_types 优先级、旧 flag 单独存在时不猜测、speculative draft config fallback、target 隔离、构造器两成功分支调用策略；实际候选 build/_build_decode 方法在 fake planner 下验证 causal=True 不调 NC、causal=False 仍调 NC，以及异常/成功恢复上下文。未验证真实 kernel、图、完整 patch 导入生命周期或 15/2 的通用路径形状修复。

以下 **21 项**为上一轮 0001 的已执行结果，保留其边界测试价值，不作为 0002 或当前 causal checkpoint 的端到端成功证据：

为满足禁止 CUDA 初始化的约束，没有运行仓库整体 pytest：现有 DSpark 测试自己在 `P/tests/runtime_patch/test_kimi_k3_dspark_draft_attention.py:45–49` 注明 GPU 节点导入 vLLM 可能建立 probe context。

采用独立标准库验证器：[`../patches/verify_nc_shape_candidate.py`](../patches/verify_nc_shape_candidate.py)。它逐 hunk 检查当前源码、**在内存中**重建候选文件，compile 后只提取被测函数/方法并注入 fake planners，未往源码目录应用 diff。

```bash
cd /pod/workspace/wt_hisparse_nmz20
git apply --check patches/0001-dspark-align-padded-nc-metadata-rows.diff
python3 patches/verify_nc_shape_candidate.py
```

实际结果：**21 tests passed**；4 个候选文件编译成功；`Imported GPU/runtime packages: []`。原始输出见 [`NC_SHAPE_MISMATCH_CPU_RESULTS.txt`](NC_SHAPE_MISMATCH_CPU_RESULTS.txt)。`git apply --check` 也通过；它只检查，不应用。

覆盖实际 `_build_nc_decode` 方法的 fake 边界：uniform `[7,7]`、单请求 `[8]`、非整除 `[8,7]`、可整除但不 uniform `[6,8]`、0 行、trailing padding、错误 padding token budget、中间零行、全 dummy、table/seq 行数不同、非法 offsets。无效输入检查 fake planner 未被调用；有效输入检查 planner 的 B、L×heads 和输出 table 行数。

调用侧测试覆盖：112/15→16×7；15/2 且 L=5→3×5；已 rectangular 不变；anchor+N 使用实际 L=8；L=7,T=15 明确失败；显式 ragged 委托；容量不足；空 batch；只修改 DSpark 子类及重复安装幂等。另验证 B=1 时旧整除断言可以漏检的 padding 错位。

这些结果证明 Python 形状处理及边界行为，不证明 GPU 数值正确、native scheduler 或 CUDA graph 正确。

## 8. 后续回归与一次最小 GPU 复现建议（本次未执行）

CPU 回归可放在现有 `tests/runtime_patch/`：新候选包含 `test_flashmla_nc_causal_offline.py`，旧候选包含 `test_flashmla_nc_shape_offline.py`；在未来实际应用对应候选的隔离树中可用标准库直接执行。当前通过上节验证器在内存中测试。后续还应扩展 `test_kimi_k3_dspark_draft_attention.py` 的 group dtype/capability 矩阵、`test_attention_mla_fla_mamba.py` 的 build wrapper、worker import-coordinator inventory 测试；必须用 stub 或独立进程隔离真实 vLLM 导入。

应补充的 CPU 集成项：

- 用 fake common metadata 跑原 common build/splitter：分别 causal=True/False，核对 uniform+padding 情况下 T、B、offsets 三者；特别检查 `num_actual_tokens` 含 padding，不能强行改成 offsets[-1]。
- 以 stub 输入准备器验证 CPU/GPU offsets、seq_lens、table、slot_mapping 的 padding 行同时有效；本次只测试 builder 消费边界，未执行输入准备 Triton kernel。
- fake FULL graph planner 的固定地址、(B,L) stamp、tile/splits 容量；dummy rows=0 和全部 dummy 的调用侧行为。
- N=1/5/7、anchor on/off、max_num_seqs 恰达容量、显式 ragged、6+8 等整除陷阱；若实施分组，还要检查输出/LSE inverse permutation 及组间 scratch 不混叠。

获得后续 GPU 使用授权后，最小验证应只安排一次短服务会话，优先使用已有可装载的 12 层/小模型配置保留 DP2、DSpark 与相同 MLA backend，不必为了 shape bug 重新装全量 93 层：

1. 先记录实际 speculative-config、checkpoint anchor/causal、group dtype/flag。对一次失败或对应成功调用，打印 **host 已知**的 A、B、T、L、query_start_loc_cpu.tolist()、descriptor.cg_mode、DP agreed request bound、common.causal、_nc_ready；不通过 device.item() 读长度。
2. 先验证 causal=True 时 NC builder 计数为 0、真实 NC 时仍可达；再使两 DP rank 的真实请求数不等（例如测试入口控制 2 与 3；通过 HTTP 时用短请求交错到达/结束并检查分配日志）。N=7、eager/no graph hit 可直接针对本报告路径：少请求 rank 的 T=21、旧 B=2；这是独立 padding 用例，不能要求 0002 自动补成 B=3。仅发两个请求恰好一 rank 一个不保证触发。
3. 在同一会话发一次并发小请求组（或 HumanEval smoke 的最小子集），确认两 rank 都返回、输出非空、无 shape error/worker exit/hang，且 offsets 对齐。随后若默认会命中 FULL 图，再覆盖一次 padding replay；失败立即保存首个异常与上述变量。
4. 若要判断候选能否用于事故，必须用事故的实际 L 和调度形状复现一次 `15/2`，不能用 L=5 的 CPU 例子替代；如实际 T 不能整除 L，先查 dispatch/token padding，不扩大补丁猜测数据布局。
5. 检查真实请求的 slots/seq_lens 不被 dummy 行影响，以及 causal/NC 分支保持原语义；结束按既有所有权记录清理服务并归还 GPU。这些步骤都属于未来验证，本次没有运行。

当前交付状态：已更新 causal 路由、无效 env、git 历史与补丁优先级；0002 新增 12 项 CPU fake 测试通过，旧 0001 的 21 项结果保留；所有候选未应用。**两个 true 的正式模板形参语义缺匹配头文件，尚未核实；GPU 复现与修复有效性均未验证。**
