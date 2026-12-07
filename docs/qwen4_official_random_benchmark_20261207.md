# Official vLLM random benchmark, 2026-12-07 09:37:10

User requested a native vllm bench serve rerun. Existing retained W8A8/native learned MTP2 server unchanged; no optimization or library modifications. FormalBS1,40requests,8192input/1024output,randomdataset,range0.0,temperature0,ignoreEOS,seed42. Exact CLI command and parsed Namespace preserved in /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/official-random-bench-093159. Native module entrypoint is equivalent to vllm bench serve. Server served-model-name Qwen4-35B-A3B on127.0.0.1:8000; modelpath is W8A8slimquant,tokenizer is original Qwen4-35B-A3B directory used by current server/client family. Two explicit warmups plus initial client connectivity request are outside the formal40.

| native metric | value |
|---|---:|
| successful formal requests | 40 |
| official output_throughput token/s | 187.297963805 |
| official total_token_throughput token/s | 1685.681674246 |
| official meanTPOT ms | 3.968026917 |
| 1000/official meanTPOT token/s | 252.014419460 |
| official meanTTFT ms | 1407.559198322 |
| official duration s | 218.688976473 |

Official output throughput divides output tokens by whole benchmark wall time, so prefill remains in that duration. Total token throughput additionally counts inputs and is not decode output throughput. Reciprocal meanTPOT excludes TTFT using the native client denominator output_len-1; it is not exactly the prior custom-client first-chunk-token-count convention. Raw perrequest outputs,errors,lengths,TTFT,ITL andlatencies are retained, all40 outputcounts1024 and client inputcounts8192, no omitted slowrows. The official client warns that /tokenize alignment was skipped for the modelpath alias; that warning is retained, not removed. RandomDataset's own local decode/reencode length accounting is used by the official client.

## Earlier workload provenance clarification

Previous257.249903314TPS is measured with a custom streaming client, using20fixed tasks repeated twice:10explanatory tasks and10code tasks, with actual repository source text as long context. It is a constructed workload from real text, not production user traffic or an independent public real-request dataset. Chat template is applied first and tokens are truncated as first4096+last4096; there is no random padding. Temperature0,seed42,ignoreEOSfalse. Its requestprompt hashes were fixed/reused across trials. Calling this only real data was imprecise; the exact provenance and tokenizer/client metric definition must accompany it.

The new native random workload also changes ignoreEOS and the input distribution. Its score must not be presented as an implementation optimization over257.25, and cannot by itself establish the goal of stable500TPS on real requests. All hardware/profiler/otherGPUtests were paused during formal requests. No HumanEval repeated because no inference implementation changed. Postbenchmark runtime confirms learned MTP and no periodic runtime modules; vLLM diffSHA256 032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b; plugin diffcheck passes; health200. Full raw stdout and JSON are preserved for the user.
