# HC norm reload, payload audit and direct register MMAC, 2026-12-07 08:51:37

Goal500 active/unmet. Current retained formal40:257.249903314 puredecodeTPS /3.887270654ms. BS1/8192input/1024output realrequests, prefill and firstSSEchunk excluded; slow requests retained. Currentcoldsmoke10/10. No new full164; historical158 is not currentconfiguration evidence. Health200; no servingrestart for any experiment here.

## Exact RMS scalar/reloaded tile fusion

96 changedgraph checks across6actualHCbanks, contiguous/strided, shared/perstreamnorms, scales0/.01/1/3. Fullresidual/normalized/full-down/mixed/injection bitexact. 82VGPR,0spills,8192BLDS. The implementation ends full2048vector lifetime after RMSstatistics and recomputes128column normalized tiles, avoiding prior tl.gather. This is different from the closed old full-vector normfusions.

82actualHCbanks rotated, complete norm/down/finish/up chain,12alternatingpairs: 20.027466->32.238027us, wins0/12. Closed; removing a launch/reducing spills alone did not produce a win. Zero spills do not prove absence of another bottleneck. Rawsource/TTIR/TTGIR/LLIR/ISA/checks:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/hc-norm-reload-083543.

## CPU-only payload and latest trace audit

# Decode weight-payload reference, 2026-12-07 08:41:25

Current retained formal40: 257.249903 puredecodeTPS /3.887271ms. Goal500 requires48.550% less decode time at the same output definition. No new speedup in this audit.

192 earlier actualM3 route positions across6layers: mean16.192708 distinct experts/24 route references; each expert gate+up+down INT8 payload3145728bytes. This is substantially less than24 disjoint experts; cache reuse should not be counted as already avoidable duplicate HBM traffic.

| Selected weight family | main bytes | MTP bytes/call | logical bytes/step |
|---|---:|---:|---:|
| MoE shared projection | 126320640 | 3158016 | 132636672 |
| Attention input projection | 953425920 | 18911232 | 991248384 |
| Other selected 2D projection | 41943040 | 8388608 | 58720256 |
| HC projection | 676331520 | 16908288 | 710148096 |
| MoE routing/gate | 42106880 | 1052672 | 44212224 |
| QSA indexer projection | 26214400 | 2621440 | 31457280 |
| Attention BF16 output projection | 671088640 | 16777216 | 704643072 |

Including extrapolated unique routed weights and two INT8 head payloads:5.806342GB/step. Streaming reference2074.565GB/s.

- Assumed acceptance2.0: reference payload time2.798824ms/step, quotient714.586tokens/s. Not achievableTPS or a proven upper bound.
- Assumed acceptance2.4: reference payload time2.798824ms/step, quotient857.503tokens/s. Not achievableTPS or a proven upper bound.
- Assumed acceptance3.0: reference payload time2.798824ms/step, quotient1071.879tokens/s. Not achievableTPS or a proven upper bound.

Trace/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/metadata-combination-serving-080135/prefix131072-restored/trace/real-code_dp0_pp0_tp0_pcp0_dcp0_ep0_rank0.1796603316287154101.pt.trace.json.gz: 952.0kernels/step,3.0graphs/step; HC21.095% of profile kernel-time sum.

Trace/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/metadata-combination-serving-080135/prefix131072-restored/trace/real-prose_dp0_pp0_tp0_pcp0_dcp0_ep0_rank0.1796603310759828073.pt.trace.json.gz: 952.0kernels/step,3.0graphs/step; HC21.112% of profile kernel-time sum.

- CPU only; no new GPU timing, HBM counter or model request. Existing realroute/counter/trace evidence is reused with attribution.
- Selected tensor payloads are logical weight bytes, not measured memorytransactions. L1/L2 reuse, cacheline overfetch and repeated CTAs change HBM traffic.
- Main40layer uniqueexpertbytes extrapolate only6layers/192savedpositions from an earlier realM3capture; not current40layer online route coverage.
- Shared/fullmatrix weights counted once per invocation; target verifyM3 plus two nativeMTPcalls assumed. Exact dynamic draftshape/cache residency not proven by this accounting.
- KV/gated-state/activation traffic, scale vectors, BF16 target candidate-refinement reads, embeddings/PLE accesses and all arithmetic/launch costs omitted. Some model2D records may have different call frequency. This is a reference payload scenario, not a rigorous hardware lower bound or achievableTPS prediction.
- Reference2074GB/s is separately measured streaming effective payload rate, not tool2662GB/s theoretical denominator.
- Acceptance2/2.4/3 is explicitly assumed for sensitivity, not newly measured per-request decode-only acceptance.
- Trace summedkernel durations are profiler perturbed, can include overlap and are not unprofiled step latency. HC fractions can prioritize research but cannot prove a clean Amdahlbound.


## Direct gfx938 INT8 register MMAC

Local D:/codes/ref/deepgemm-das and tilelang-das supplied the native builtin contract, hashes retained in local-source-references.json. This does not assert installeddependency binary identity. All new native code compiled solely inside plugin/native. Original checkpointNK layout, original INT8weights, no repacking/additional quantization; perexpert leader covers actualmatchingtokens; direct8byte register operands remove LDSstaging/transpose/barriers. Exactly the original INT32 and BF16/SiLU/weighting boundaries are used. Native topk entries must be unique within eachtoken; arbitrary duplicatepositiveids are outside this offline profile.

RawINT32 changedgraphs:18groups including disjoint/full-overlap/padded routes and random/-128/127 operands, independentCPUINT64oracle. Then216changedgraph wholeMoE cases across6actualcheckpointbanks/192savedactualM3positions pluszero/tiny/padding, plus48selectedindependentCPU dot-product checks. Both original and prefetch4 variants passed all these gates.

| design | complete baseline us | candidate us | wins/12 |
|---|---:|---:|---:|
| register MMAC,32column load/use loop | 59.518847 | 166.477124 | 0 |
| four independent loads before four MMAC uses | 57.249953 | 161.148773 | 0 |

Timing rotates6fullactualbanks/12realinputpairs and covers unchanged inputquant/router/pairedSiLUquant/outputsum too. GPU0idleownedservice, no concurrentformalbenchmark/counters; requestsuccesscountersunchanged. Source,commands,compiledbinarySHA and originalfailed/successfulsamples retained:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-register-mmac-084730;/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-register-mmac-prefetch4-084938. No profiler compute/BW fraction inferred from component timing. Source serialload/use dependence is a hypothesis behind prefetching, not hardwarestall proof.

Only plugin implementation modified; no commit/push; vLLMdiffSHA256032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b. HIP_GRAPH_ACCUMULATE_DISPATCH=0, nativelearnedMTP2, sharedstreamsoff, no periodic/synthetic proposals.

Close both directregisterMMAC mechanisms; no owner or extraHE for this loss. Ordinary tile/warp/prefetch sweeps are not justified by these samples. Continue with a distinct whole-submodule mechanism rather than interpreting low hardwareactivity as a guaranteed gain.
