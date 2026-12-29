# HY4 Flash 四卡单 P 对照测试

本目录复现 PCP4 EP4 单实例的内部筛选。客户端使用客户项目的 `pdbench.py`、原始 tokenizer 和完整 JSONL。固定生成 1 个 token，TTFT 包含首 token，无稳态 TPOT。两个负载分开运行。256K 的 C24/C30/C34/C36 超出客户套件原生 C1–8 范围，属于扩展测试。1M 的 C6 虽在原生范围，本脚本也只生成内部对照记录。所有结果均标记 `submission_grade=false`，精度需要另外验证。

## 1. 准备输入

请使用客户提供的可信客户端环境，确认同一环境的 Python 和 PATH 中的 vLLM 均为 0.24.0。生成器依赖客户套件中的 `dataset/gen_prefix_dataset.py`、`dataset/gen_dataset.py` 和其依赖。原 KIT、tokenizer、数据和任何授权信息均不随本目录分发。脚本校验所用版本及完整负载。

在本目录运行，设置 `KIT` 为完整 `pdbench.py` 文件路径，`TOKENIZER` 为含 `tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja` 的原始本地目录。`DATA` 指向独立数据目录。

```bash
export KIT=/path/to/kit/pdbench.py
export TOKENIZER=/path/to/tokenizer
export DATA=/path/to/benchdata
```

已有全部原始文件时，按下表放入相应子目录，直接执行离线核对。缺少扩展数据时，可用原生成器生成完整负载，指定一个尚不存在的 `DATA` 路径。生成不访问服务。若已持有 1M 原生套件数据，可预先设置 `ORIGINAL_1M` 指向含 C1_r2、C1_r3、C6、C6_r2 四个原生 JSONL 的目录，脚本会复用它们。

```bash
bash make_data.sh "$DATA" both
```

| 子目录 | 文件 | 完整行数 | 每轮请求 |
|---|---|---:|---:|
| 1m | warm.jsonl | 100 | 80，仅预热 |
| 1m | c6_r1.jsonl、c6_r2.jsonl | 各 100 | 各 80 |
| 256k | warm.jsonl | 80 | 80，仅预热 |
| 256k | c24_r1.jsonl、c24_r2.jsonl | 各 240 | 各 240 |
| 256k | c30_r1.jsonl、c30_r2.jsonl | 各 300 | 各 300 |

1M 预热文件由原 C1 第 2 轮的最后 8 行和 C1 第 3 轮的前 92 行按顺序拼成。256K 正式文件使用独立的后缀偏移量，见 `make_data.sh`。文件 SHA256 与历史运行逐字节匹配才会开始。256K 与 1M 是负载桶名，设计平均输入长度分别为 103,680 和 306,688 tokens，设计前缀长度分别为 98,960 和 288,912。实际长度以客户端返回值为准。

```bash
python3 -B client.py --data "$DATA" --bucket 1m --check-inputs
python3 -B client.py --data "$DATA" --bucket 256k --check-inputs
```

离线模式仅校验客户脚本、tokenizer 指纹、文件 SHA256 和行数，同时记录本地脚本 SHA256，不访问服务，不导入 GPU 运行时。

## 2. 测试已预热的独立服务

将 `URL` 设为服务根地址，去掉 `/v1`。服务应开放 `/health` 和 `/metrics`。将 `CACHE` 设为该实例在客户端可见的独立编译缓存目录。客户端和服务分离时需只读挂载该目录，覆盖四个 worker 的编译缓存。避免其他请求、profile、服务重启和共享编译目录干扰。每次使用新的结果目录。原默认模型名为 `hy4-flash-int4-w4a8`，需要时传 `--served-model-name`。

```bash
python3 -B client.py --data "$DATA" --bucket 1m --tiers 6 \
    --base-url "$URL" --cache-dir "$CACHE" --out run_1m
python3 -B client.py --data "$DATA" --bucket 256k --tiers 24,30 \
    --base-url "$URL" --cache-dir "$CACHE" --out run_256k
python3 -B results.py run_1m run_256k
```

重复对照前，先用独立请求完成算子编译、调优与图捕获，保持相同的服务配置、APC 冷热状态和预热流程。每桶另跑一次 80 条负载的独立预热，随后每并发运行两轮。每次调用原客户端还执行 10 次内置预热，原客户端不会将其计入 TTFT 与吞吐。服务端计数器取自本次客户端调用前后，**APC 命中率及抢占统计包含这 10 次内置预热**。若第一轮仍有冷编译，请保留该轮结果。重新测量前需确保正式后缀不会被上一轮缓存复用。不能删除慢请求、丢弃失败记录或人为降低 APC 命中率。

## 3. 判读

- 原始 JSON、日志、去标签的服务端计数器、每轮缓存变化和 SHA256 保存在本地输出目录。日志可能包含本地路径和服务信息，不要直接公开。客户端请求失败、长度不符或计数器缺失会中止，已写入的记录保留。
- `results.py` 离线按原 KIT 重新计算，核对每轮配置、原始记录 SHA256 与汇总。每档按两轮分别测出的吞吐做算术平均，单卡 TPM 除以 4。单卡未命中 TPM 按当轮输入 TPM 乘以 1 减 APC 命中率，再除以 4。联合达成率取输入和未命中两项达成率的较小值。256K 两项目标为 910 万、41 万，1M 为 530 万、30 万。
- `eligible` 要求两轮 APC 在原协议区间、抢占为 0、两轮平均 TTFT 不超过 7 秒，TTFT、QPM 与输入 TPM 的轮间相对极差均不超过 3%，且正式轮没有发现编译缓存变化。缓存检查比较 .json、.so、.hsaco、.py 文件的修改时间与大小，仍需结合服务日志确认 JIT 和图捕获完成。只有 `eligible` 且双指标达标才标记 `meets_targets`。这不等于完整验收通过。
- 单列客户 C9 重复性检查。平均 TTFT 和 QPM 的相对极差取较大值，超过 1% 标为 WARN，超过 3% 标为 FAIL。内部另看输入 TPM 的离散度。WARN 样本应披露波动并复测。旧汇总使用生成它的 Git 版本复核，以免字段变化造成比对失败。
- 客户端的正式耗时不含每轮 10 次预热。服务端命中率按原脚本的整个 bench 窗口取计数器增量，包含这 10 次请求。独立的 80 条预热在窗口外。不要手工修正命中率。扩展档切换到原客户端测试时，应使用独立的 APC 状态和互不重叠的预热后缀。

## 3. 复现 256K 高并发档

仅用于四卡内部筛选。沿用上方客户端环境和服务变量。保持 PCP4 EP4、单步 40,832 tokens、96 GiB 配置的引擎预算 0.89。下列命令从客户生成器重建输入，核验完整文件的行数和 SHA256。每个正式文件分两段生成，保留原始行号与输出长度序列。独立预热文件 warm_edge.jsonl 对应原扩展测试目录的 warm.jsonl。

```bash
bash make_data.sh data_edge edge
for c in 34 36; do
    python3 -B client.py --data data_edge --bucket 256k --tiers "$c" \
        --base-url "$URL" --cache-dir "$CACHE" --out "edge_c$c" || exit 1
    python3 -B results.py "edge_c$c" || exit 1
done
```

每档单独预热 80 条，C34 两轮各 340 条，C36 两轮各 360 条。与 C24、C30 分开运行。先核对服务预热和缓存状态，再比较平均 TTFT、P99 TTFT（均为 ms）、PC 命中率和单卡双指标。任何一轮有编译变化都需保留记录并换新结果目录复测。

### C38 边界测试

在相同客户端环境下单独执行 `bash make_data.sh "$DATA38" edge38`，其中 DATA38 指向全新目录。沿用上述测试命令并指定 `--data "$DATA38" --bucket 256k --tiers 38`。预热 80 条，正式两轮各 380 条。生成器分段沿用原始行号，并对两轮请求文件分别验证 SHA256。该档用于分析并发上限，不与其他并发的成绩合并。

### 256K C34 补充长测

用于检查起始和收尾请求对整轮吞吐的影响。和常规 C34 的 340 条结果分开报告。
需要 GNU patch。生成时会在新目录内创建独立的客户端，校验脚本和输入文件的 SHA256。
使用与上文相同的 KIT、TOKENIZER、服务地址和该实例编译缓存路径。

```bash
bash make_data.sh /tmp/hy4-long34 long34
python3 /tmp/hy4-long34/client/client.py --data /tmp/hy4-long34 --bucket 256k --tiers 34 \
  --base-url "$BASE_URL" --cache-dir "$CACHE_DIR" --out "$LONG_OUTPUT"
python3 /tmp/hy4-long34/client/results.py "$LONG_OUTPUT"
```

每个实例先独立预热 80 条，再做两轮各 1,000 条。保留原始客户端内部预热和所有正式请求，
包含首尾波次。只比较相同输入、相同缓存条件且通过重复性检查的长测结果。
