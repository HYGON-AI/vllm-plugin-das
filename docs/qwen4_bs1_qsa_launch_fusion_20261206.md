# QSA launch reduction serving trial, 2026-12-06 evening

The task container had stopped again (exit137, OOMKilled=false); its cause is undetermined. Restarted the explicitly authorized same container at20:17:58. All implementation changes remain in the plugin. No commit/push. vLLM diff SHA256 remains `032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b`.

The plugin now has an opt-in `HCU_QWEN4_QSA_LAUNCH_FUSION=clear|combo` switch, default0. Clear preserves every active output write and clears only padded rows for the existing bounded small-row profile. Combo passes the gate through an opaque custom op to the original indexer/cache-update owner transaction, then combines the original split-K merge with FP32 sigmoid/multiply while preserving its BF16 attention cut. The outer gate is removed once. Shape dispatch stays inside the op so a dynamic prefill/decode graph is not specialized by a Python row-count branch. Larger row counts keep original attention and compiled-semantics gating. Octave and other unsupported owner configurations retain the original owner. Combo explicitly rejects enforce_eager because the precision reference is the compiled FP32 gate, rather than eager BF16 sigmoid.

Qualification:128 cases across FP8/BF16, rows1/2/3/4, original cache page stride, strided query, invalid request/pages, all-invalid indices, zero actual rows, padding, NaN output sentinels, and changed graph inputs. All exact, two replays/case. Synthetic indexer/cache-update fixtures verify that both owner paths execute the same transaction; this is not real-model state validation. Larger-row fallback5 is exact against the compiled-semantics reference, and a dynamic fullgraph Dynamo capture succeeds. Initial probe-context failure is retained; it was fixed by setting the actual process-local forward context, not by changing the production transaction.

Sequential serving trial:baseline -> clear -> combo, same physical GPU0, TP1/PP1/DP1, w8a8-slimquant, native learned MTP2, HIP_GRAPH_ACCUMULATE_DISPATCH=0. Each stage runs HE smoke10, two20-request real8192-input/1024-output BS1 rounds, then separate prose/code24-step traces. Decode metrics exclude prefill and first streamed token chunk. Full HumanEval is not repeated for every experiment.

Experiment directory: `/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/qsa-launch-fusion-serving-202531`.
Fresh baseline:40requests, decodeTPS248.8139032661818, TPOT4.019068013776534ms, smoke10/10. Two24-step traces each have982kernels/step,72hipGraphLaunch total. Profiled code leaders:joint_gate_ordered1.131ms/step, sparse QSA0.734ms, joint_down_ordered0.683ms, BF16 output GEMM0.658ms. These are profiler-perturbed kernel durations, not unprofiled worker latency.

Baseline exact output repetitions: 0/20 despite identical prompt hashes. Do not require40/40 cross-mode output identity or attribute all token differences to the new fusion. Maintain the strict operator numerical gate and actual HE smoke/full gates. See progress-review.json for common prefixes. No reason for this nondeterminism is established here.

Initial serving results,40 requests per mode:

| Mode | Decode TPS | TPOT ms | Smoke | Kernels/step | Fused merge-gate/step |
|---|---:|---:|---:|---:|---:|
| Baseline |248.813903266|4.019068014|10/10|982|0|
| Clear only |246.665169425|4.054078662|10/10|970|0|
| Initial combo (inactive hook) |245.941026972|4.066015387|10/10|982|0|

Clear really removes12 kernels/step but has no measured serving gain. Initial combo is **ineligible for fusion performance assessment**: the actual owner sets `use_fused_qsa_prepare=True`, while the first owner hook explicitly excluded that branch. Both runtime profiles are empty and raw traces retain all12 original merges/step. Preserve its output as an inactive-hook control, not a failed fusion result.

At21:08 the plugin was extended to the actual fused-prepare owner. A second opaque op preserves the original indexer/QKV/KV-update transaction and marks both output and gate as mutated, matching the original prepare boundary. Both op names are added to the initialized `compilation_config.splitting_ops` for each target/draft model config; the original attention boundaries remain. This prevents compilation from embedding request-specific metadata while retaining full decode graphs.

Both separate/fused owner fixtures now pass256 cases, including changed graph inputs, invalid metadata/page cases, padding/zero active rows, strided queries, and FP8/BF16. Larger-row fallback5 and dynamic fullgraph capture pass in both owner paths. These remain synthetic owner fixtures, not real-model cache-state evidence.

Actual retry directory: `/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/qsa-launch-fusion-serving-202531/fused-prepare-retry-211100`. It requires a nonempty fused-prepare runtime profile before formal benchmark and actual fused kernels/no original merges in both final traces. It automatically restores/revalidates baseline if measured gain is below0.5%; that threshold alone is not statistical significance. Read its live status before reporting a result.500TPS has not been achieved.



## Completed actual fusion and80-request confirmation

Actual fused-prepare combo40requests:250.424563319TPS/3.993218504ms. Two additional20-request rounds complete without concurrent GPU probes:251.744999462 and249.694607394TPS. Across all80requests,250.570002838puredecodeTPS/3.990900701ms,versus baseline248.813903266/4.019068014 (+0.705788%). All80outputs reach1024tokens. Fourrounds:249.506437478,251.349471096,251.744999462,249.694607394TPS. This is a small observed gain, not proof of a large stable improvement or progress to500.

Both raw24step traces confirm958kernels/step,72graphlaunches,288fused merge_gate calls and0original merges. Thus24actual kernels/step were removed. The worker still launches3graphs/step. Profiled code top kernels remainjoint_gate_ordered1.130ms,sparseQSA0.703ms,joint_down_ordered0.685ms,BF16outputGEMM0.673ms. These are profile-perturbed sums, not unprofiled worker-step time or servingTPOT. Hotspot tables are in trace-comparison.json and sibling.hotspots.json.

New candidate has smoke10/10 and256owner checks. Full164 is intentionally deferred for a substantial optimization per user instruction. The earlier158/164 belongs to the previous retained configuration and is NOT transferred to this candidate. The official latest-verified-experiment pointer remains separate. Current working candidate record: logs/w8a8-bs1/20261204_190112/qsa-launch-fusion-latest.json.

New offline draft-onlyW4A8 screen:BN4/rowwise253.309727→241.689757us;BN8/rowwise253.264755→201.294810us (7/7wins);group128253.404737→474.884510us (0/7wins). All24full-logit checks match the newly quantized INT4 oracle, not originalINT8/BF16logits. Four saved realTARGEThidden slices show matchingargmax, but are not actualdraftinputs. The initial failed packing check came from the independentCPUscalar-rdiv expression; directFP32division yields0differences. Failure and pre-fix source retained.

Opt-in private-draft integration(defaultOFF) passes12isolation/fallback/changed-graph fixtures:target module method/buffersunchanged,sharedBF16weightprivatecopy,existingM3INT8fallbackexact,dynamicopaquecompile. No target approximation is introduced. Actual learnedMTP proposal logits change. Servingtrial /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-int4-serving-214302 now measures smoke10,40fixedreal8K/1Krequests,acceptancecounterdeltas and actualrequest-updatedgraphinputrefs; restoresINT8draftifslower/invalid. A >=3% gain triggersfull164once. No servingresult forW4A8 is yet claimed.


## 2026-12-06 22:07 private W4A8 draft-head trial closed

Full40 fixed real8K/1K/BS1 requests:250.848173488 puredecodeTPS/3.986475110ms, versus preceding80-request250.570002838:only+0.111015%. Candidate smoke10/10; no full164 repeated for negligible gain. Raw MTP counters: prior80requests mean acceptance length2.420785056 (48068accepted/33832drafts), W4A8 2.385695148 (23791/17169). These are full bracketing metric-window deltas including workload warmup as implemented, not per-request clean decode-only acceptance. The lower observed acceptance offsets head savings; do not transfer component20.5% to serving.

Actual24-step traces confirm48W4A8project_packed calls and288QSAmerge_gate calls each. Profiled W4A8 head~388.5us/step plus unrelated packed_dense~15-16us, versus restoredINT8 packed_dense~533us/step(threecalls). These are profiler-perturbed durations, not unprofiled worker-step latency. Both958kernels and3graphs/step.

Actual draft-input provenance gate failed: first16 retained references were startup/dummy graph inputs, all hashes unchanged after real requests. This does not show stale inference data; the collector excluded later addresses. Those tensors are NOT qualified real draft inputs. Collector now retains128 recent addresses and refreshes recency;161-address CPU bookkeeping fixture passes, but no new real-input provenance pass is claimed. Original failed gate, snapshots, source and trials preserved.

INT8 private draft head restored with QSA combo retained. Fresh smoke10/10,40realrequests249.519722939TPS/4.007699224ms; separate new prose/code traces. Current active directory:`/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-int4-serving-214302/int8-draft-restored`. Current249.52 versus earlier80-request250.57 is within observed run variation; no new gain claimed. Official latest-verified-experiment pointer kept separate from smoke-only working candidate.

New distinct offline MoE->HC candidate shares one eight-route BF16-rounded sum among2/4HC streams in a CTA, unlike prior repeated per-stream sum fusion. All retained router/Group32/MoE arithmetic unchanged. Strict residual/norm bitexactness before whole-chain timing. First synthetic fixture mistakenly expanded actual8192 norm to32768; corrected fixture uses one2048 stream then explicitly constructs shared/per-stream banks. No candidate arithmetic change for this fixture error. Initial failed artifacts retained. No serving hook.

500puredecodeTPS remains active and unmet. All implementation edits stay in plugin; vLLM diff SHA256 invariant remains032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b. No commit/push or unrelated workload stopped.


## 2026-12-06 22:30 distinct fusion and instruction-path screens

MoE->HC routed-sum reuse passes270bitexact residual/norm checks, including changed graphs/strides/shared-versus-per-stream norms and three real checkpoint banks with captured realM3MoEhidden. HC residual/injection are synthetic fixtures. Bestgroup2/warps8 completeMoE+HC:layer0 63.906585->63.426584us,layer16 62.546665->62.186584us,layer32 62.386582->61.986665us,7/7wins each. Otherfourconfigs regress. Best43registers/0spills/8192Bshared. Keep as a small composable offline candidate; median0.400us perlayer is not a servingTPS result. No owner integration, HE, or servingrestart for this tiny economic gain. Source and first norm-fixture failure retained in`/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-hc-reuse-220555/fixture-retry-221010`.

New exactINT8 instruction mechanism: convert INT8 operands to exactly representedBF16, accumulate atmost512integer products inFP32 (worst magnitude8388608), convert each chunk back toINT32 before summing fourchunks.40fullINT32checks against independentCPUinteger matmul pass, including random/extreme/mixed/odd-large sums.768actual-input and384boundary fullMoEchecks pass over six complete checkpoint banks. All24 bank/config timing rows0/7wins:original58.66–62.58us versus candidate100.70–151.30us. Closed, no servinghook. This differs from earlier nativeINT8MMAC and vectorHIP approaches. Compilation failures and fixes preserved. Tested on idle ownedGPU0 residualVRAM, peak813720064bytes; service request counters unchanged, no formalservingbenchmark overlap. Evidence`/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-bf16-integer-221822/store-shape-retry-222358`.

Next distinct QSA candidate: QKV projection and indexerQK projection read the same hidden states and join before fusedprepare. Actual eleven QSA bank shapes:W8A8QKV9216x2048 and BF16indexer640x2048. Evaluate graph-captured fork/join of both stream assignments before any owner rewrite; fullprojectionpair timings must include streamjoin. Synthetic changedQSAhidden, not actualcapturedQSAhidden. No online claim while probe pending. Pointer`qsa-projection-overlap-job.json`.

Working service remains QSAcombo+INT8privateMTP2,smoke10/10,fresh40real8K/1K/BS1requests249.519722939puredecodeTPS. Earlier80-request250.570002838 retained as a distinct observation.500notmet. All implementation changes in plugin and vLLM diff invariant preserved.


## 2026-12-06 22:35 QSA parallel projections closed

Corrected graph-capture scaffold uses the actual current capture stream per call, prewarms/reuses an explicit capture stream, and joins sidework to that stream. Initial captureUnsupported was a wrong benchmark stream dependency, not evidence of an unsupported backend or regression.

264changedgraph comparisons pass bitexactQKV and indexeroutputs over eleven realcheckpointbanks,syntheticQSAhidden,M1/3/4,strided inputs and0/.01/1/3scales. All six wholeprojectionpair comparisons0/9wins. M1oneMTPbank27.13->39.08us(indexer-side),27.08->37.33us(QKV-side). M3elevenbanks29.7430->35.3345us and29.7394->34.3697us. M4elevenbanks31.1685->35.4812us and31.2654->34.5491us. Both stream assignments closed; no servinghook. These are independentprojectionpair timings, not fullQSA or servingTPOT. No independentstreamtrace was collected, so the loss is not uniquely attributed to join overhead or resourcecontention.

Idle ownedGPU0 scope,339003392peakbytes; service request counters unchanged. Artifacts:`/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/qsa-projection-overlap-223013/capture-stream-retry-223421`. Next distinct mechanism to screen is horizontal inputquant+BF16indexerprojection fusion, retaining originalQKV/int8math and complete fusedprepare transaction; strict quant/indexer equivalence before timing. Not an existing optimization or online gain.


## 2026-12-06 input quant and indexer horizontal fusion screening

All six shape/config pairs failed strict BF16 indexer bitwise equivalence; quantized input, scale and QKV remained exact. No timings, HumanEval or serving hook. This does not establish model accuracy failure. Evidence: `/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/qsa-indexer-quant-223954/ssa-retry-224233`.


## 2026-12-06 23:05 private native MTP vocabulary-prefix experiment

Distinct proposal-only mechanism, defaultOFF HCU_QWEN4_DRAFT_VOCAB_LIMIT=0. The existing learned MTP model computes its normal hidden states; only its private INT8 vocabulary head uses prefix65536/131072/196608. Full248320 output shape retained with excluded proposal logits -inf. Target BF16/certified head and target parameters/method stay independent. This changes proposal distribution and can lower acceptance; it is not periodic/synthetic speculation, and no precision equivalence to the original full proposal distribution is claimed. Prefix is a global experiment setting, not selected from benchmark answers.

Real checkpoint head/synthetic changed hidden:54 includedlogit/mask/argmax checks exact. Seven paired whole projection+fullmask rounds perconfig:full253.7865->77.7466us(V65536),253.6132->141.5733us(V131072),253.6798->205.2932us(V196608),7/7wins each. Idle ownedGPU0,requestcounterunchanged,peak1527719936bytes. This is not online TPS. Owner module fixture12cases x2changedgraph replays, dynamic fullgraph, M3fallback pass; targetmodule/buffers/method preserved. Evidence: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-vocab-225803.

Actual serving trial pending: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-vocab-serving-230440. Same nativeMTP2+QSAcombo, V131072; smoke10 then40fixed8K/1K/BS1realrequests, excludingprefill, rawacceptancewindowdeltas andactualtraces, request-updateddraftreferencequalification. Full164 onlyafter>3pctgain; restorefullproposalvocab ifinvalid or<=.5pctgain. Previous249.519722939TPS remains a historical baseline while the service restarts; do not call it current online throughput during startup.

CPU-only lossless weight feasibility from eight experts each in layers0/16/32/39:entropy6.866..7.303bits/weight. Simple perblock signedrange bitpacking with32bitpointer costs8.03..8.48bits/weight for64..256 blocks; not useful versus8bitstorage. Close that simple representation, not all possible compression schemes. Raw: `moe-lossless-weight-feasibility-2255.json`.


## 2026-12-06 23:17 private native MTP V131072 first serving result

40fixedreal8K/1K/BS1requests,all1024outputs,prefill/firstSSEexcluded:252.922477519TPS/3.953780660ms; rounds251.351617/254.513096. Precedingfullvocab40request249.519722939,+1.363722%observed; earlierfullvocab80request250.570002838 remains an independent reference. Small provisional gain, no new full164 and no confirmed stable1.36%causal speedup claim. Smoke10/10. Greedy outputs differ from baseline (0/40exactresponses), so do not claim bitwise final-text equivalence from private target-weight isolation. Working pointer updated, official last-full-verified pointer preserved.

Raw metric-window acceptance length2.415035377->2.405649850;accepted23999/16960drafts versus23934/17027. Windows include benchmarkwarmup, not cleanper-requestdecodeacceptance. Actual prose/code traces:960kernels/step(2newmaskkernels),2draftmask/step,3packed_dense/step,12QSAmerge/step,3graphs/step. Request-updated privateMTPinput provenance passes for2references; original W4A8 failedstartuprefs remain unqualified and distinct. These2samples are not a population recall guarantee. Actualprivateaudit confirmslimit131072,targetmethodpreserved,sharedBF16parameter. Evidence: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-vocab-serving-230440.

Next offline candidate is an approximate partial-feature screen of ALL vocabulary IDs, perblock selection, then original full-dimensionalINT8 refinement on selectedrows; otherproposal logits -inf. This differs from dropping a fixed half-vocabulary. Exact selectedlogits/mask/uniqueIDs and smallactualinputfullgreedycoverage plus wholechain timing before anyownerhook; no target precision change or periodic/synthetic speculation. Currentservingtrial has finished before componentGPU work starts.500puredecodeTPS remains active/unmet.


## 2026-12-06 23:34 V131072 independent repeat and cascade economics

Independent40real8K1KBS1 repeat254.325916924puredecodeTPS. Combinedall80requests253.622255725TPS/3.942871642ms,all1024outputs,slowrequestsretained,prefill/firstchunkexcluded. Fourrounds are recorded in original/reconfirmation summaries. WorkingQSAcombo/nativeMTP2/privateV131072 remainsprovisional,smoke10passed,no full164forcurrentconfig; officiallastfullverifiedpointer unchanged. Compared precedingfullvocab40request249.519722939,+1.644%observed; compared earlierfullvocab80request250.570002838,+1.218%observed. This is not an interleavedconfigA/B confidence interval. /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-vocab-serving-230440/reconfirmation.

New all-vocabulary proposal cascade firstversion passes32 selectedlogit/mask/uniqueIDs/CPUblock-topk checks plus fullselectioncontrol248320logits exact. Twoactualdraftinputs and6syntheticinputs eachconfig; allfullargmaxcovered in this small sample. FullINT8~252.7us vs cascade164.0/181.4/175.1/192.1us; no ownerhook.

Distinct exact implementation improvement replaces full512sort with partialtopk and matches screenCTA weightpayload to fullhead's baseline tile.40checks pass exactsameproposal logits as firstcascade;4qualifiedreal draft samples from post40/post80 plus6syntheticfixtures,allgreedycovered. Full252.7198->112.9066us(PK512,keep32),prefix141.5199us,oldcascade164.5332us. PK512/keep64=130.8133us;PK1024variants173.3865/191.2265us. All7/7wins versusfullhead; no end-to-endgainclaim. IdleownedGPU0 requestcounterunchanged,peak1527719936bytes. Compiler signed32literal firstfailure and correctedsource preserved. Do not infer broadrecall from4samples.

Next20real8K/128requests are diagnostic privateMTPinput capture ONLY, followed by offline proposalrecall against originalfullprivateINT8head andcurrentprefix control. They are not a newTPSbenchmark or HumanEval run. NoGPUcomponent overlaps formal80requests. TargetBF16/certifiedhead unchanged; nativelearnedMTP, no periodic/syntheticdrafts. Goal500active/unmet.


## 2026-12-06 23:47 cascade recall qualification and bounded serving trial

20diagnostic8K/128realrequests ->40known-privateMTPpointer snapshots changed after their respective requests. Offline originalfullprivateINT8head oracle: cascadekeep32/keep64 each39/40argmaxmatches, currentprefix39/40, differentmisses. Bothcascade variants miss codeinput35/fulltoken97893;prefixmatches thatinput butmisses another. Selectedlogits exact in all80cascadechecks. This is not HumanEval failure or a servingacceptance metric, and no broadrecall guarantee follows from40states. Rawrequesttimings were deliberately excluded from TPSreporting because outputlimit128 isdiagnostic. Noformal80requestGPUoverlap. Evidence: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-cascade-calibration-233821.

Privatecascade ownerfixture12casesx2changedgraphreplays, dynamicfullgraph andexistingM3fallback pass; targetmodule/buffers/method remain independent and BF16weight parameter shared. DefaultOFF HCU_QWEN4_DRAFT_CASCADE=0;512x32 requires INT8draftmode, W4proposaldisabled and fixedprefixdisabled. Runtimeopaqueop only changes M1privateproposalhead; otherrowsretainexistingINT8fallback. No synthetic/periodicdrafts; learnedMTPnetwork still computes eachproposalhiddenstate.

Actualservingtrial pending: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-cascade-serving-234719. Baseline is completedprefix80requests253.622255725puredecodeTPS. Freshcandidate smoke10/40real8K1KBS1requests/actualheadpath/changedinputprovenance/trace/acceptancewindowdeltas. Full164 onlyif cumulativegainexceeds3pct overlastfullHEverified248.636399070; no fullHEclaim untilobserved. Restoreprefix ifinvalid or<=.5pctend-to-endgain. Whilecoldstarting,253.622 is the latestcompletedmeasurement, not a readinessclaim. Goal500active/unmet, vLLM diff invariant unchanged, no commit/push.


## 2026-12-07 00:05 cascade first serving result and GDN rank expansion

Private nativeMTP2 all-vocabulary partial512/keep32/refine2048 head completes40real8K1KBS1requests:255.128307174puredecodeTPS/3.919596422ms,all1024outputs;previousprefix80requests253.622255725,+0.593817%observed,notinterleavedA/Bconfidence. Smoke10/10, no newfull164 because cumulative gain<3pct overlastfullverified248.636399070. Finaltexts0/40exactversusprecedingconfiguration; targetweightisolation isnot text-equivalenceproof. Qualifiedchangedprivateinputs:2. Acceptancelengthwindow prefix2.406474926->cascade2.412381457,includeswarmup. Both24-steptraces actualcascade screen/select/refine2each/step,962kernels/step,QSAmerge12/step,3graphs/step;profiler durationsnotunprofiledstepcost. Retainedprovisionally; independent40repeatrunning afterallofflineGPUworkcompleted. Evidence:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-cascade-serving-234719.

DistinctofflineGDNshort-sequence rankexpansion compares sameinitialstate projections acrossallfourtimes,solvestriangularrankcoefficients,andmaterializesdestinationstates together. Unlikepriorunrolling/prefetch/tilework,it changesFP32association. 80independentCPUFP64algebrachecks and264changedinputallstates/gatedoutputtolerancechecks pass; no bitexactclaim. Actualmodeldimensions/syntheticinputs,notrealGDNcapture. All8wholeupdate+normcomparisonrows0/7wins: baselineM3~15.8-16.3us vs30.4-50.9us; M4~19.9-20.3us vs31.0-51.4us. Metadata110/126/162/101registers,0spills,2/4/8/4KiBshared. No unique rootcause inferred withoutinstruction/counteranalysis. Closedthisimplementation,noownerhook,noHE,noservingrestart. IdleownedGPU0,requestcounterunchanged,peak176414720bytes. Evidence:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/gdn-time-rank-000143.

500puredecodeTPS remainsactive/unmet; onlyplugincodechanged,vLLMdiffSHA256032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b,nocommit/push.


## 2026-12-07 00:13 independent cascade rejection; scalar GDN closed

Cascadeindependent40requests251.691692639puredecodeTPS. Combinedall80requests253.398348512TPS/3.946355633ms,versusprefix80requests253.622255725(-0.08828%). First40provisional255.128307174(+0.5938%)didnotsurviverepeat. Allfourrounds1024outputs,prefill/firstchunkexcluded,slowrequestsretained. NoUsefulServingGain;rejectcascadeandrestorepreviousprefix131072. Newrestorationstartup/40requestvalidationrunning via cascade-reconfirmation-restore-job.json; do not call historicalTPS a restoredmeasurement untilcomplete. No newfull164. Keeporiginal40resultandaudits,markfinaldecision/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-cascade-serving-234719/final-reconfirmation-decision.json.

GDNscalar-tuple rankexpansionfollowupremoves3Dtimegatherlayouts andmaterializeseachstatesliceindividually. 80CPUFP64algebrachecks,198changedgraph/allstates/gatedoutputtolerancecheckspass. Notbitexact,notrealGDNcapture. All6wholeupdate+normcomparisonrows0/7wins: M3best16.011985->16.815491us;otherM318.759/17.416us. M4best20.003484->22.240484us. Metadata84/129/215registers,0spills,32/64/128BLDS. Original3Dversion2-8KiBLDSand30-51us. Resourcechangeandcostdifferenceareobservations,notuniquehardwarecounterattribution. ISA/TTGIRretained. Closedbothrankexpansionimplementations,noservinghook,smoke/HEunnecessarybecauseeconomicloss. IdleownedGPU0,176402432peakbytes,servicecountersunchanged. Evidence:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/gdn-rank-scalar-000749.

Goal500active/unmet. NextCPU-onlyQSAeconomics:measurecross-validation-positionselectedKVoverlapfromqualifiedreal8Kcapturessafelybeforeproposingcross-rowreuse;sourceinspectionorupperboundisnotakerneloptimization. Do not rerunpreviousclosedpartial-up,MMAC,cache/warp/tile,MTP3experimentswithoutdistinctmechanism.


## 2026-12-07 00:37 restored long tails; ideal cross-row QSA bound

Prefix131072restorationcompleted40real8K1KBS1requests247.408081228puredecodeTPS/4.041905159ms. Rounds240.583759145and254.630858856;smoke10/10;all1024outputs. SavedclientSSEchunksconfirmrequest9first-round154.127869TPScontains204.605/154.756/145.201mschunkgaps,normalmedianchunk~9.366ms. Keepallslowrequests. ClientSSEtimingcannotaloneidentifyCPUvsGPUvsIOcause. No causalregressionorimprovementclaimfromnoisymeans. Both24-steptraces960kernels/step,2prefixmask/step,QSAmerge12/step,3graphs/step. Artifacts:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/cascade-reconfirmation-restore-001006.

DistinctQSAcross-querypackingidealbound:two8headquerygroupsfill16MMACrows,thirdqueryhasusual8activeheads. RequiresidenticalORDEREDselectedindicesandsamerequestwithineachpair. Notgeneralarbitraryoverlap,notpreviousindexerheadpacking. 192changedgraphchecksbitexact,FP8/BF16,originalpage2176and25276416bytestride,stridedqueries,bad/empty/invalidrequest/pagecases. 11syntheticbankscompletesparse+merge+gate:retainedBN64/split16 53.259379936->40.574536179us9/9wins;matchedBN64/split3245.384233648->37.721196810;BN32/split3245.176953980->37.305438157. Nooverlaptest/unioncostincluded;notservingTPS. Metadata234/234/186registers,0spills,16KiBLDS. Peak1122319360bytes,idleownedGPU0,requestcounterunchanged. Keepresearchpendingactualcoverage,defaultunhooked. Artifacts:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/qsa-pairrows-002248.

NewRPCqwen4_qsa_indices_snapshotexportsper-layerPERSISTENTtopk_indices_buffer[:rows]onlyonexplicitidlecall;nodynamicactivationreferencecollector,nonewsteadykernel/hook. Target3rows/draft1explicitBS1MTP2scope;pointer/hashchangeacrossknownrealrequestsqualifiessnapshots. Allbuffersmustbeuniqueperlayer. Diagnosticservicecoldstartsameinferenceconfigviaqsa-overlap-diagnostic-serving-job.json. Freshsmoke/40formalrequestswith0.25sread-onlyCPUprocess/schedstats/pressure sampling,then20separate8K/128diagnosticrequestsandsnapshots;128timingsnotTPSreport. Newbenchmarkwall/perfstarttimestampsonlyaddmeasurementmetadata,streaminganddecodeformulaunchanged. Nofull164fornewreadonlyRPC. Noactualoverlapreportuntilbufferscollected.

CompletedphasearchiveD:/archive/qwen4/w8a8/nmz30_bs1_vocab_cascade_gdn_pairrows_20261207_003407,4577filesSHA/sizeverified,zeroomitted,zip27637304bytes,SHA2564b57ee855e386e48547d06ab292df26dbbaf7bbe923043cfac899bb0201642d4. Newdiagnosticfutureoutcomesandthislateauditnotinthatsnapshot; needsupplementaftercomplete. Goal500active/unmet. Onlypluginimplementationedits,vLLMdiffinvariantunchanged,nocommit/push.


## 2026-12-07 00:56 formal40 and real-selection coverage complete

Same QSAcombo/privateINT8prefix131072/learnedMTP2 cold service:40real8K1KBS1 requests, all1024outputs,253.897437586puredecodeTPS/3.938598237ms. Rounds253.974907641/253.820014777TPS. Prefill/firstSSE excluded,allslowrequestsretained,smoke10/10,no newfull164. This is another measurement of the same inference configuration,not new optimization gain. API112615/Engine113403. Fresh24step prose/code traces and kernel rankings saved in/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/qsa-overlap-diagnostic-serving-003142.

After formal40/trace,20real8K128 diagnosticrequests produced200qualified target-layer snapshots plus20draft; same per-layer persistent pointer, changed hashes, minimumvalidunique>=1024, all10targetlayers changed perrequest. Original controller incorrectly expected11targetlayers; actualconfig40layers/fullattentionevery4=>10target+1draft. Corrected controller and resumed ONLY20diagnostics without service restart; failure/source/config evidence retained.600target positionpairs:0ordered_equal,0set_equal,median overlap0.7407858063,min0.419921875,max0.92138671875,medianunion2581tokens. These are first3persistent rows after each request,not all active decode positions/steps; terminal partial verification can leave older rows. Identical-selection ideal kernel is unqualified for deployment. General membership/multiplicity-masked union remains separate research.

Read-only0.25s hostsampling900records,medianinterval0.250981s,max0.251471s. Formal40 has onlyone SSEgap>30ms:35.128720ms in first-roundrequest1 afterfirstchunk. Bracketingleader runqueuewait0ms,CPUpressureavg10=0.00. No evidence for a repeated CPU scheduling stall in this run; coarse process sampling cannot uniquely attribute CPU/GPU/network delays or exclude shorter bubbles. Earlier247.408 run's204ms gaps remain real and included.

Generic16384token-bin exacthistogram union:200actual per-layer membership+duplicate-count oracles and4changedgraph fixtures passed. Cost39.6133us(w8),59.0092us(w4),50.4512us(w16),64KiBLDS and spills; exceeds ideal~12.68us attention saving.32768bins requires128KiBLDS>64KiB hardware and aborted remainingprobe; keep partial timings/failure,do not call complete. Close generic fullhist implementation. Native four-token group union is a distinct metadata-only screen now running,not a serving optimization. Goal500active/unmet; vLLMdiff unchanged.


## 2026-12-07 01:23 cross-query union full-chain closure; new deferred-state screen

Native4token-group union confirms group layout and per-query duplicate multiplicity on200actual persistent last-request buffers.4K-bin monolithicmetadata best12.5893us,102regs/0spill/16KiBLDS. Parallel disjoint-range segmentation reducesmetadata to4.605329us (16segments,256bins,4warps),21regs/0spill/1KiBLDS;200actual membership/count oracles and24changedgraph fixtures exact. No GPU data-dependent comparison/copy offloaded toCPU. These are metadata costs,not attention or serving speedup.

Full union+pairedattention+merge+gate tested16configs across two probes,ten actualselected-index banks/synthetic QgateKV at original2176page25276416bytestride. Eachprobe192changedgraph checks passes tolerance (.002atol/.02rtol),72bitexact,12independentFP32 repeated-selection oracle comparisons,maxabs0.001953125. Not bitexact algorithm: sortedunion and log-multiplicity reassociate softmax. First8configs all0/9wins,best52.703976->67.959952us. Followup64/128splits all0/9wins,best52.373302->55.119952us. This reduces but does not remove the loss; do not uniquely attribute it without counters. Close both implementations;no owner integration,restart,HumanEval or servingTPS claim. Ideal identical-selection kernel remains unqualified by0/600actualsamplecoverage. Source,ISA,graphs,fixtures,metrics unchanged and original failures retained.

Distinct CPU losslessINT8 codec: low4/5/6bits plus exception-highbits,128weightblocks,16Bexceptionmask,4Bpointer,4Balignment and rawfallback all counted.96MiBactual weights (eight experts each in gate/up and down for layers0/16/32/39).81exact codec roundtrips including extreme/zero/boundary. Aggregate4bitcodec8.20548bits/weight;5bit8.09220;6bit7.98057,only0.242885%storage reduction. Close before implementing GPU decode. This differs from previous min/max block packing; no target quantization/precision change or bandwidth gain claim.

New offline GDN mechanism is deferred speculative-state materialization,not prior triangular rank expansion: preserve FP32 decays,normalizedkeys,and per-value update vectors; next invocation replays only accepted prefix in the original operation order, publishes base once, runs normal recurrence and saves new factors. Goal is fewer speculative fullstate writes,with replay arithmetic included. Requires distinct previous/new factor banks. No owner/cache/request lifecycle/prefill integration; these are mandatory before deployment, not achieved by a component test. Pluginprobe gdn-deferred-state-job.json now running strictbitwise allstates/output/base checks before complete update+norm30bank economics. Production retains same253.897437586puredecodeTPS/3.938598237ms40request configuration andsmoke10/10;no newfull164. Goal500active/unmet.


## 2026-12-07 01:32 deferred-state rounding repair and small component gain

First deferredGDN probe failed all six configs at secondcycle with~6e-8..1.2e-7FP32state errors,not a servingaccuracy result. Original recurrence consumes decayedstate in a key dot before rank-oneupdate,forcing a float32rounding. Replay lacked that intermediate consumer and allowed a different FMA contraction. Explicit nativev_mul_f32 rounding followed bytl.fma yields120/123bitexact checks;admittedBV16/M3,BV32/M3,andBV32/M4 pass bothcontiguous/strided16cycle allstate/gatedoutput/committedbase tests. Other configs remain rejected; do not say all123pass. Bothinitialsource/failure and explicitrounding retry retained.

Thirtysyntheticbanks actualGDNdimensions128x128x32,full accepted-prefix reconstruction/basepublication/newfactors/update+gatednorm,acceptedprefix2:BV32M3 18.607987960->17.656654119us,9/9wins;BV32M4 21.697320541->20.688652992us,9/9. BV16M3 18.620322148->19.091987610,0/9.0spills. Offline small composable result,not modelinput/servingTPS. DEBUGallstate stores enabled only forqualification;economic statecontract intentionallystoresbase+factors instead of every fullspeculativestate. Ownerintegration must implement lifecycle/prefill/fallback/cachepublication before anycoldservice;noneimplemented. Candidate defaultunhooked. Artifacts:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/gdn-deferred-state-012118/explicit-rounding-012458.

Distinct combination now screened:twofullstatebanks keep priorwindowbase andfinalstate. Onfullacceptance,load exactfinalcheckpoint directly with nofactorreplay;otherwise replayacceptedprefix andpublishbase. Storeonlycurrentfinalstate/newfactors. PerCTAbankflag avoids globalflagupdate race or extra launch; factorbanks remain distinct. Testallacceptedlengths1..T and fullstate/output/basebitwise gates. No owner/servingclaim whilegdn-selective-checkpoint-job.json runs. Production remains253.897437586puredecodeTPS/3.938598237ms over40real8K1KBS1;500unmet.


## 2026-12-07 01:39 selective GDN checkpoint candidate disposition

Selective two-fullstate-bank/factor-combination completes123qualificationchecks,120bitexact;only admittedBV16M3/BV32M3/BV32M4 configurations pass bothstrided/contiguous16changingcycles of allstates/gatedoutput/committedbase. Rejectedconfigs remain rejected. PerCTAstatebankflag has exclusive ownership,distinct factorbanks prevent cross-CTA previous/newkey races;no extra flag-update launch. No prefill/lifecycle/cachemanagement integration or full-model accuracy claim.

Thirtysyntheticbanks atactualmodeldimensions,fullupdate+norm including bankflags/finalcheckpoint/factors and conditional basepublication/replay. M3BV32 accepted1:18.599651->18.181654us9/9wins;accepted2:18.608322->18.669655us0/9;accepted3:18.625321->16.271654us9/9. M4BV32 accepted1/2/3/4 candidate21.468651/21.996651/22.479985/19.303654 versusbaseline~21.71-21.75;onlyaccepted1/full4win9/9. M3BV16 loses1/2,wins3. Allactualservice request counters unchanged;459656192peakbytes. Artifacts:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/gdn-selective-checkpoint-013009.

Saved MTP2 formal40 fullmetricwindows: draftwindows17073,position0accepted14692,position1accepted9184;implied acceptedcount1/2/3 probabilities{1: 0.13945996602823174, 2: 0.3226146547179757, 3: 0.5379253792537926}. Thiswindowincludeswarmup andisnot a clean per-requestdecode distribution. Heuristic weighting ofsyntheticM3BV32 component:baseline18.616256885->candidate17.311652627us;30layersabout39.138128us saved before anymandatoryowner/cache/prefill/fallbackoverhead. Keepas lowpriority composable research;do not perform a complex statecache rewrite for an unproven subpercent wholemodel gain. Productionunchanged253.897437586puredecodeTPS/3.938598237ms40realrequests,smoke10/10,no newfull164.500active/unmet.


## 2026-12-07 01:55:15 paired target-screen / native MTP evidence collection

Latest formal measurement remains253.897437586puredecodeTPS/3.938598237ms over40real8K1KBS1 requests,smoke10/10;no newfull164,no500claim. Previous selection/union/deferred phase capsule now verified locally:D:/archive/qwen4/w8a8/nmz30_bs1_selection_union_deferred_20261207_014008,1246files,zeroomitted,ZIP7834852bytes,SHA256ad62689d9ae3e09855ac17b680bbc0383c7dc4e63a0436af37a43639efac5fd5.

Distinct candidate mechanism:reuse target certified head INT8 screen centers to shortlist private learned-MTP vocabulary,then compute ordinary full-dimensional privateINT8 projections only on admitted IDs. No implementation or benefit claim yet. Existing final-request references do not establish paired same-proposal inputs,so a separate defaultOFF HCU_QWEN4_TARGET_DRAFT_PAIR_DIAGNOSTIC first collects genuine pairs. A singleCTA copies each of two actual private draft hidden states inside their captured graphs; following eager target projection exports the prior target center and draft banks only if exactlytwo interveningprivate head calls occurred. Other counts are explicitly rejected. Perrequest eight earlywindow samples,max80;ten existing real8K prompts,128output diagnostic only. Every accepted item has requestID/epoch and actualgraphcopied inputs;not allstep/populationcoverage. CPUcopies/synchronization and extraGPUkernels invalidate diagnostic timings. Existing targetweights/logits and learnedMTP computation remain independent;no periodic/synthetic proposals.

Service controller /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/target-reuse-pair-serving-014826 automatically restores diagnosticOFF prefix131072 configuration and runs smoke10. Offline recall job waits for this restoration before usingGPU;noGPUcomponent overlapwithformalbenchmarks. Analyze optimisticunionofall3targetrows across token/block shortlists,including staticprefix budget,against currentprivateINT8prefix top1. Strictlygreater rank treats ties optimistically,so it can reject insufficient recall but cannot prove exact shortlist coverage. Metadata/projection economics and actualservingacceptance are mandatory before anyenabled candidate.500active/unmet. Pluginonlyedits,nocommit/push,vLLMdiff invariant retained.


## 2026-12-07 02:42:31 real paired shortlist closure, expert pitch and GPU0 counters

Fresh restored diagnosticOFF serviceAPI161525/Engine162267:40realBS1/8Kinput/1Koutput requests,all1024outputs, puredecode254.339623616TPS / 3.931750727ms. Prefill/firstSSEexcluded,slowrequestsretained,noGPUcomponent overlap. Same-process smoke10reused rather thanrerun;no newfull164. Originalformal40was253.897437586;recent two identicalconfiguration40runs combined80=254.118338241TPS. This is a repeat,not a new optimization gain. Goal500active/unmet;lastfullverifiedpointerunchanged.

Paired diagnostic recovery collected80target-center/two-native-draft-input pairs across10real8K128requests,8earlywindows each,160privateinputs. Exactlytwo interveninggraph-recorded calls qualify eachpair. First32real same-input targetshadows pass interval/candidate-logit/argmaxexactness. Historicalcold-process outputtext equality0/10retained as evidence;it is not a same-input arithmetic comparison. Originalguard failure,8partialpairs andallsource retained separately. DiagnosticGPUcopies/CPUwait timingsexcluded. Pairraw tensors/privatequantizedweights stayin /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/target-reuse-pair-recovery-020212/paired-input-diagnostic/paired-target-draft.

Offline prefix131072private argmax matches fullprivateINT8head160/160inthisearly-step sample only. Optimisticunionof3targetrows has token-shortlistbest158/160below65536budget;block256/keep64/staticprefix16384=156/160. Theseare limitedsample recall bounds,not broadaccuracy or actualacceptancerate. Fullmetadata(topk/sort/dedup)+twooriginal-dimensionalINT8projections,deviceflag0full-prefixfallbackcapacity included:72exact selectedlogit/mask/unique/tie-awaremetadata/fallbackchecks. Two configurations regress279.175806->415.727758us and279.511857->403.343678us,each0/9wins. Close thisimplementation;noownerhook,servicecandidate,HEorTPSgain. Artifacts:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/target-reuse-analysis-020438.

New expert-address pitch changesonlybytesbetweenexpert payloads,allweightsand FP32/BF16arithmeticpreserved. Sixfullcheckpointbanks x32actualsavedrouteinputs x4configs=768wholeMoEgraphchecksbitexact. Baseline/variantus:pad0sourcecontrol58.638624->60.369300(0/8wins),pad25658.673300->58.754626(1/8),pad409658.646634->58.822625(1/8),pad6553658.779958->59.737299(0/8). No usefulgain;unhooked. Attempttoaddcontiguous-copycontrolwasblockedbyourpre-executionguardbecauseprobealreadyran;no source changedbythatattempt. Do notcallthis5configs/960checks. No improvementclaimrelativeonlytoslowerno-opcontrol. Artifacts:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-expert-pitch-021450.

Actualsavedprompt0/layer0/step64independent counters now on SAMEphysicalGPU0. Serialmemory/compute/util/xprof,6qualificationlaunchesthen6formaloriginal/noop/pad256gate/down,1GiBflushbeforeeachformal;12filteredrowsalignedacrosspasses. OriginalgateHBM1453.953591GB/s54.610637pct,down1063.926400GB/s39.961178pct,toolpeak2662.4GB/s. CU66.075205/58.661515pct,VALU25.224958/30.223153pct. EffectiveusefulvectorINT83.905042/2.831155TOPSfromseparatecompute29/20us;architecturalcomputepeakfractionunquantified. MMOPzeroisexpectedforvector dot4. NotonlinecachebehaviororTPS. Original/noopnormalizedISAidentical611gate/551downinstructionsinall4passes,VGPR72/48,spills0,LDS8/64B. Thusnoextra-instruction/spill explanationforthewholechainno-opdifference. Pad256bandwidth1438.21/1039.14GB/salsodoesnotbeatretained. Before/aftermanualclocks1350/875/1300/1200MHzunchanged;noonline successcounterchanged. Raw.perf,text,commands,ISAandinterpretation:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-pitch-counters-023336.

Two fresh24-stepactualtraces both23040kernels=960/step,72graphs=3/step,12QSAmerge/step,2privateprefixexpand/step;zero record_draft/sparse_packedcandidatekernelsconfirmsdiagnostic/candidateoff. Codeprofiletopus/step:orderedgate1131.69,QSA747.23,ordereddown689.77,BF16output651.45,HCdown619.76,QKVconv578.34,HCup566.96,GDNupdate458.58,HCcombine448.51,HCfinish442.35. Kernel-uniongap2.7264pctinfirst-to-lastprofiledkernelwindow;notcleandecodeCPUwalloverheadornotable2xCPUbubbleevidence. Rankingsandrawtraces:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/target-reuse-pair-recovery-020212/prefix131072-restored. No500claimfromprofileddurations.

NextPROPOSEDONLY:checkwhether moving sharedexpertprojectionintoexistingindependentquant/routerproducer groups can remove the M3shared branch from routedgate/down and lower register residency,whilepreserving everyquantization/BF16cut andincludingduplicatedquantization/producerresourcecost. This is not implemented/launched/qualified. Do not simplyrepeatclosedmulti-streamoverlap,cache/warp/minortileorMMACsweeps. DeferredGDNcheckpoint andMoE->HCsumreuse remain small offlinecomposablecandidates requiring lifecycle/ownerwork,notacceptedservinggains.

Onlypluginimplementationedited;vLLMdiffSHA256032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b,nocommit/push. Currentonline head distribution unchangedfromretainedprefix131072/nativelearnedMTP2;periodic/syntheticspeculationforbidden.


## 2026-12-07 02:54:43 shared-expert producer and split-launch economics

Working configuration unchanged: BS1 real8K/1K native learnedMTP2, recent80 puredecode254.118338241TPS, latest40=254.339623616 /3.931750727ms,smoke10/10,no new full164. Prefill/firstSSEexcluded. Goal500 active/unmet.

Horizontal shared-expert projection into existing quant/router and pairedactivation producers implemented and closed. GateVGPR72->46,down48->30,all0spills. ProducerupVGPR101(BN16)/189(BN32),producerdown60(BN32)/75(BN64). Complete six-bank realcheckpoint chains with duplicatedquantization/packing/producercosts: moveup59.745291->63.106624us; movedown57.670633->60.739958us; both16/32 57.786633->64.713275us; both32/64 57.806616->71.683943us. All4admittedcandidates0/8pairedwins. Control59.711958->59.711951us.192bitexactchangedrealinputchecks perconfig,960total includingcontrol. First run stopped on TritonSSA q int8/uint32typecollision after384checks; originalsource/log/failurepreserved. Retry renamed onlynewpacktemporary,then576checks passed. Initialfailedcontroller has no postmetricsaudit; completedretry countersunchanged. Artifacts:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-shared-producer-024851; retry:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-shared-producer-024851/distinct-ssa-retry-025031.

Separate serialsharedprojection control removesduplicatequantizationandstill lowersroutedVGPR46/30,butcountsadditional1or2launches. Fullchains up57.785299->60.505291us,down57.822634->62.677301us,both57.810633->63.133282us,all0/8wins.576wholeMoEbitexactchangedinputchecks across6fullbanksx32realpositionsx3configs. Servicecounterunchanged. Closed,noownerhook,norestart/noHE/noTPSgain. Artifacts:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-split-shared-025233.

Nextdistinctresearch:retainoriginaljointgridandalllaunchesbutlimitsharedtokenloopstaticunrolling. This may avoidnewproducer/seriallaunchcostwhileloweringlivevalues. Fourconfigscontrol/gate/down/both now in moe-shared-loop-job.json; not qualified or serving gain until actual results.


## 2026-12-07 03:02:29 shared token loop independent recheck closes

Same256x25/64x25jointgridsandlaunchcount, onlyreplace sharedtokenstaticunrollingwithtl.range(loop_unroll_factor=1). First6fullbanksx32changedrealinputpositionsx4configs=768wholeMoEbitexactchecks:control58.438633->58.455967us;gateonly58.450633->58.005301us8/8wins;downonly58.515967->58.217300us8/8;both58.479966->58.807966us0/8. Independentnewprocesssame6banksand32realpositions/controlplusgate/down576bitexactchecks, all32positionsmeasuredalternatingeach:control57.074641->57.107983us16/32;gateonly57.169325->57.973325us0/32;downonly57.191992->57.646641us0/32. Initialtinybenefitdidnotrepeat;closed,noowner/noHE/noTPSgain. GateVGPR72->73(notlower),down48->46,0spills; compilerISA/LLIR/TTGIR/staticcountsretained,notdynamicutilizationevidence. Bothcontrollersservicecountersunchanged. Artifacts:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-shared-loop-025400; independent:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-shared-loop-025400/independent-recheck-025634.

DistinctHCup-output-to-nativeINT8quantfusionnowoffline hc-up-quant-drain-job.json. OriginalupMMAC/BF16mix preserved; lastcompletedCTAperformsoriginaldensequant, hierarchicalnonspinningacqrelarrivalsandmonotonicpersistentint64countersavoidresetlaunch. Includesallcounter/resourcecost. Requires exactoutput/INT8/scale repeatedchangedgraphproof, strided/M1/M3/M4,82fullHCweightbankrotatedchainbeforeanyownerconsideration. Notyetqualifiedorservinggain. Workingrecent80puredecode254.118338241TPS,latest40254.339623616,smoke10/10,no newfull164,500active/unmet. Allimplementationchangespluginonly.


## 2026-12-07 03:08:53 HC output-to-quant fusion closes after complete-chain checks

OriginalHCupmixMMACgrid256/BN8/two-warps preserved. Publishallwavesstores then acqrelarrival; finalCTA performs dense native dynamicINT8quant onBF16output. Tried16/64hierarchicalgroups and256singlecounter. M1/M3/M4 xcontiguous/strided x6scales x6actualHCcheckpointbanks=216checks/config,648total,eachthreechangedgraphreplays;output/INT8/scalesallbitexact. Inputs aresyntheticresidualswithactualcheckpoint-derivedlowrank,notcapturedmodelHCactivations. Complete82weightbankup+nativequantcost:group16 9.918042->10.578724us;group64 9.923505->10.591209us;group256 9.919210->10.066722us;all0/9wins.60VGPR/0spills/8192BLDS. Explicitpersistentint64monotoniccounters,notactivationcache;noresetlaunch. Artifact:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/hc-up-quant-drain-030142.

Bounded32bit singlecounter256 variant reset byfinalCTA afterallarrivals,serialstreamreplayonly.216additionalbitexactchecks andzero-resetcounteroraclepassed. Same82bankcompletechain9.917651->10.369164us0/9wins,same60VGPR/0spills/8192BLDS. No hiddenresetkernel. Artifact:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/hc-up-quant-drain-030142/bounded32-counter-030442. Both servicecounterauditsunchanged. Closeboth,noproductionhook,norestart,noHE/noTPSgain. Fewerlaunchesdoesnotalonejustifyretention.

NextdistinctQSAresearch runningqsa-multiplicity-weight-job.json: originalarbitraryselectionmembership preserved,move countweight fromscore+log2(count) toexp2(score-max)*count. Mathematicallysame repeatedselectionsoftmaxbutdifferentFP32/FP16rounding;mustpasssameindependentFP32oracleand.002/.02referencecriteria. Removesinnerlooplogarithms,not arepeatofoldbin/split tuning. Completeunionmetadata+attention+merge+gatetimingisrequired;noneclaimedbeforecompletion.

Workingconfiguration/latestformalresult unchanged:recent80puredecode254.118338241TPS,latest40254.339623616TPS/3.931750727ms,8K1KBS1,prefill/firstSSEexcluded,smoke10/10,currentconfig no newfull164. Goal500active/unmet. Onlypluginimplementationedits,no commit/push.


## 2026-12-07 03:15:23 count-weighted union attention closes; common/private partition screen

Move repeatedtokenmultiplicityfromscore+log2(count) toexp2(score-max)*count;originalselection/membershipand.002atol/.02rtolcriteria retained.192changedgraphchecks(72bitexact),12independentFP32oracles,maxabs.001953125. Complete10bankactualselection/syntheticQgateKV/originalFP8page/stride metadata+attention+merge+gate: BN64/32splits52.457309->78.502623us;BN64/12852.439960->66.574625us;BN32/3252.510635->94.123952us;BN32/12852.483976->63.318626us. All0/9wins,registers249(BN64)/188(BN32),0spills,16KiBLDS. Closed,noowner/noHE/noTPSgain. Rawkernel/TTGIR/numerics/metrics:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/qsa-multiplicity-weight-030748. No claim of causalrootbottleneckfromregisters alone.

Distinctcommon/privatefullgroup partition nowqsa-intersection-partition-job.json. Native512topk fullgroupsmustbeunique(aligned4tokenexpansion);negativepadding mayrepeat. Commonfullgroupscomputedwithpairedqueries;privategroupsperquery;threeoriginaltailtokenskept inprivatepath evenifduplicatedinfullgroups,so multisetcontributionspreserved. No countlogarithms orperquerymembershipmaskinsideattentionloops. Requires200real-sourceuniqueadmission+metadataCPUhistogrammultisetoracle,changedFP8/BF16/strided/invalidpage/nativeuniquefullgroupgraphs,independentFP32attentionoraclesandwholechaincostincludingtwoattentionlaunches. Duplicatepositivefullgroupselectionsareoutsideadmittedofflineprofile;nodeployedfallbackorownerclaim. Firstcontrollerfailedbeforeimportonduplicatedprivate_splitskeywordinbenchmarkresultdict;preservedandrepaired,py_compilepassedbefore retry. No servingrestartorprecisionresultfromthatfailure.

ProductionremainsnativeMTP2/privateINT8prefix131072/QSAcombo,recent80puredecode254.118338241TPS,latest40254.339623616;goal500active/unmet,currentconfigurationnofreshfull164. Onlypluginimplementationchanges.


## 2026-12-07 03:18:23 common/private QSA partition closes; six direction phase complete

All200actualsnapshot sources have uniquealignednonnegative native512fullgroups;200metadataoracles/600querymultiset histograms reconstruct original2051selectedtoken multiplicitiesexactly. Originalthree localtailsremaininprivatepath,includingduplicateswithcommongroups. Commonfullgroupsusepairedqueries;privategroupsseparatequeryprograms. Noinnerperquerycount/log/membershipcalculations.192changedgraphattentionchecks(72bitexact),12independentFP32oracles,maxabs.0001220703125,unchanged.002/.02criteria. Nativeuniquepositivefullgroupsonly;nodeployedfallbackfornon-nativefullduplicates,not a generalunqualifiedreplacement. Q/gate/KVremainexplicitlysynthetic;actualselectionbuffersandphysicalFP8cachegeometry.

Complete10bank metadata+commonattention+privateattention+merge+gate fourconfigs:BN64/bin256/common1/private1 52.327959->186.391846us;BN64/bin256/common2/private1 52.313292->157.117208us;BN64/bin512/common4/private2 52.326624->126.847895us;BN32/bin256/common4/private2 52.322626->114.178570us. All0/9wins. Metadata19/26regs,commonattention162..229,private164..229;all0spills,attention16KiBLDS. Firstpre-importduplicatedbenchmarkkeywordfailurepreserved;repairedsourcepy_compilepassedandallactualnumericscompleted. Closed,noowner/noHE/noTPSgain. Artifacts:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/qsa-intersection-partition-031213/probe-keyword-retry-031440.

Thisphase materially tested six source-level mechanisms: sharedexpertproducerfusion,serialsharedsplit,sharedloopunrolling(with independentrecheck),HCup-to-nativequantdrain(two countercontracts),QSAcountweightedexp2,andQSAcommon/privatepartition. No acceptedservingchange.3744strictbitexactMoE/HCcasechecks plus384QSAreferencechecks/24FP32oracles (not all384bitexact),600actualquerymultisetmetadataoracles. No components ran alongside formal8K1Kbenchmarks; completedcontrollerrequestauditsunchanged. Earlyfailedcontrollerlogsretainedwithoutpretendingcompletedpostaudits.

UnchangedworkingserviceAPI161525/Engine162267,privateINT8prefix131072/QSAcombo/nativelearnedMTP2,latest40puredecode254.339623616TPS/3.931750727ms,recenttwo80=254.118338241TPS,all1024outputs,prefill/firstSSEexcluded,smoke10/10,currentconfignofreshfull164. Freshhealth200requiredbyfinalizer. Goal500active/unmet. Currenttracepathsunchangedandremainlisted latest-candidate-traces.json. No diagnostic kernels enabled.

Remaining previouslyqualified small research: MoE-to-HC routed-sum reuse~.4us/layer andGDNselectivecheckpointweighted~39us/30layers requireowner/lifecycleintegrationandwholemodelmeasurements. None is a demonstrated500TPSpath; do not repeatclosedkernel/cache/tile/MMAC/loop/sharedstream/union experimentswithout anewmechanism. Prior fullmodelverifiedresult248.636399070 anditsqualitypointerremainseparate; do not transferhistoric158/164to currentprefixconfiguration.


## 2026-12-07 03:23:33 actual packed activation sparsity feasibility screen

Sixfullcheckpointbanks x32actualsavedM3hiddenpositions=192positions deriveexactretainedrouter/quant/orderedgate/pairedSiLUquant,saveqCPUrawtensorseachlayer. Routeddown4608rows/2359296INT8elements:248589zeros=10.5365753pctscalarzeros,butonly1266/589824fourbytepackedinputsallzero=0.2146403pct. CurrentNK128bytecachelinewholezero0/18432. Dense/routedinputpackedzeros14/294912=0.00474718pct. Sharedown302/73728packs=0.4096137pct;packssimultaneouslyzeroacrossall3sharedrowsmean0.00406901pct,importantbecausecurrentjointsharedprojectionreusesloadedweightsacross3rows. OriginalNK128bytewholezerolines0foralldatasets. Aggregatedup/downpayloadskippingboundisnotmeasuredHBMtraffic;duplicateexpert/L2reuse/unmodelledpointer/predicatecostsareexcluded. No TPSgainclaim.

Close existingdot4pack zero-skippingmechanismbeforeweightprepack/sparsekernelimplementation;too littleadmitted4bytepayloadtoskip. Thisdoesnotclaimthatthe10.54pctindividualzerosareunexploitableunderallpossiblebyte-sparselayouts. Changingtoindividualbyte-sparsewouldneedadifferentlayout/computepackingcontractandcompleteeconomicproof. No productionhook/noHE. Controllerrequestcounterunchanged. RawquantizedCPUtensors,192detailedrecords,commands/source/audits:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-zero-pack-audit-032110.

Currentservicehealth200requiredbyfinalizer,API161525/Engine162267. Same workingrecent80puredecode254.118338241TPS/latest40254.339623616TPS,BS1/8K1K,prefill/firstSSEexcluded,smoke10/10,nofreshcurrentconfigfull164. Goal500active/unmet;thisphasehasnoacceptednewservingoptimization. Onlypluginimplementation/sourceedits,vLLMdiffinvariantunchanged,nocommit/push.


## 2026-12-07 compact private learned-MTP vocabulary full-model rejection

New static interval head packs retained private INT8 vocabulary columns once after loading, then performs one original packed projection and one logits-expansion kernel; no extra projection/quantization launch. Target BF16 head remains independent and shared BF16 Parameter preserved. Ranges intentionally change proposal distribution; excluded logits are -inf. 495 complete changed-graph masked-logit/argmax checks over160 actual native private inputs from10 early request windows plus5synthetic boundaries perconfiguration. Prefix114688 matches160/160,141.332392->125.602391us; intervals[0,32768)+[65536,131072) match159/160,141.382389->109.709922us; [0,49152)+[65536,114688) match160/160,141.269885->109.757422us. All16/16 paired wins. Sample is used to screen configurations; not independent general-recall evidence. Initial multi-interval Triton compile failed on repeated constexpr annotation; original log/source retained, renamed to inferred loop constants and reran all495 checks in /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-compact-034158/constexpr-retry-034403.

Private-owner module fixture passed36 configurations, each3 changed graph replays, M1/M3/M4, contiguous/strided, six activation scales, original INT8 fallback and target-module isolation. This is fixture validation, not whole-model exact output or independent accuracy. Evidence:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-compact-034158/constexpr-retry-034403/owner-034551.

Cold full-model compact98304 smoke10/10 passed. Two clean20-request rounds, all1024 outputs, BS1/8192input, prefill/firstSSE excluded: 249.126877924TPS, TPOT4.014018914ms versus last clean40 254.339623616TPS, relative0.979504783. Close this tested configuration; component gain did not transfer. No independent80 or full164 was triggered for a failed performance gate. 0/40 cross-cold output equality retained, not a same-input arithmetic test or proof of target-head mutation. Full metric acceptance windows include warmup, saved separately in acceptance-comparison.json; do not infer a unique slowdown cause solely from the160 early top1 samples.

Restoration to prefix131072 is currently controlled by /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-compact-serving-034827/status.json. Do not claim health/smoke/formal results for the restoring process until observed. Goal500 active/unmet. Previous80 result254.118338241TPS and latest40=254.339623616 remain historical valid measurements while restoration proceeds. No new production optimization retained by this negative candidate.

New MoE-HC graph-fusion owner uses explicit call arguments, not activation/pointer caches, and targets sole direct custom-op MoE->HC combine/norm edges. CPU structural tests:1positive +7negative cases (multiple consumers, parallel, HCcount, kwargs, otherproducer, nonconstant key, intermediary view), unchanged negative graphs and contiguous fake metadata. First CPU test missed HC registration import; originalfailure retained, explicit import fixes fixture registration and retry passes. Actual model config has40layers, PLE only at1-based layer2; skip that nonmatching combine boundary. Current online service does not enable this fusion. A queued6fullbank/32actualM3positions/padding/custom-op-fixture GPU test waits for all serving timings/restoration to finish. Parameter-registry lookup and context in that fixture are explicitly mocked; it cannot prove full-model compiler matches or production owner compatibility. No new TPS gain from this pending work.

Only plugin implementation/source edited; vLLM diff SHA256032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b; no commit/push. HIP_GRAPH_ACCUMULATE_DISPATCH=0, native learned MTP2, periodic/synthetic proposals forbidden.


## 2026-12-07 04:21 compact trial restoration, graph-fusion closure and learned-head precision screen

Prefix131072 restored in a new cold process at /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-compact-serving-034827/prefix131072-restored; freshsmoke10/10, two clean20 rounds253.663542992 and253.839251494TPS, combined40=253.751366826TPS /TPOT3.940865472ms, all1024 outputs, BS1/8192input, prefill/firstSSE excluded. Health200 verified. Currentconfiguration still has no newfull164; do not transfer prior158/164. Goal500 remainsactive/unmet. Compact98304 negative249.126877924TPS stands; no retainedoptimizationgain thisphase.

Actual compact-code trace confirms24steps/23040kernels/72graphs,48compact expansionkernels and0oldprefix expansion. Baseline is same960kernels/step,3graphs/step. Firstnative draft graph packedprojection138.758917->104.679000us, graphsum553.076->519.6365us; secondgraphsum440.681->406.201us. These are perturbed profiler durations, not cleanstep time/TPS; targetgraph sum8321.651->8340.2105us. Clear actualhead path/cost evidence, no unique causal attribution from profiles. Fullresults:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-compact-serving-034827/actual-compact-vs-prefix-phases.json.

Explicit-registry/custom-op MoE-HC fixture:6full checkpointbanks x32actualM3positions x2GPU paddingmasks=384changedgraph residual/norm bitexact checks, plus6unsupported-profile exactfallback checks. Parameter lookup/context are explicitly mocked, HC residual/injection synthetic; not production compatibility. Sixbankrotating completechain370.979706446->377.773046494us, 0/16wins. Close: previoussinglebank~.4us advantage did not survive thisdifferent sixbank completechain. CPU8structuraltests passed, but no ownerenablehook deployed, no actualmodelcompilermatches, no servingrestart/HEfor thisfusion. Source/lint/fake metadata evidence retained:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-hc-graph-owner-040137.

Separate actual-private BF16rank screen:stage0 INT8/fullBF16 top1 matches79/80,stage1=78/80; fullBF16winners allwithin131072prefix. OfflineINT8top4/16/64 plusBF16scores recovers160/160inthisearly-window sample.12independentCPUFP64 selected-row checks pass; no fullFP64-head claim, no measuredacceptancechange. Evidence:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-bf16-rank-041514.

New learnedprivateproposal offlineprototype retainsfull131072INT8screen and refineslocaltop4ofeach512/1024vocabularyblock withoriginal BF16M1 GEMV arithmetic, then emits onlythebestlearned candidate. Remainingproposal logits -inf, so distributiondeliberatelychanges; not acertifiedfullBF16argmax. No periodic/synthetic tokens; targethead independent.330changedgraph/oracle cases:160actualinputs+5syntheticboundaries perconfig, stableCPUlocaltop4 oracle andselectedBF16logit exact;160/160actual fullBF16argmax matches perconfig,3changedfromoriginalINT8. Fullquant+INT8+top4/refinement+expansion included: block512147.529900->156.619906us,block1024147.489876->155.949906us, each0/16speedwins. The extra~8.46us/head may be considered only against measurednativeacceptance; no component speedup claim and no servingquality/TPS result. Candidate remainsunhooked pending private-owner/admission/wholemodel economics. Evidence:/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-bf16-refine-041958.

No independentGPU component overlappedformalrequests, successfulcontrollers requestcountersunchanged; early failedTriton/CPUregistration logs retained separately. Onlyplugin implementationedited; vLLMdiffSHA256032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b; no commit/push. Currentactualservice flags: HIP_GRAPH_ACCUMULATE_DISPATCH=0, nativelearnedMTP2, sharedmulti-streamoff, pairdiagnostic0, staticcompactrangesempty.


## 2026-12-07 04:55:36 learned private BF16 refinement full-model disposition

Owner fixture:36 profiles with3 changed graph replays each, M1/M3/M4, strided/contiguous,6 scales;3 unsupported proposal owner admissions preserve original INT8 prefix. Speculative config mocked in fixture. Target BF16 parameter/method/buffers preserved. New custom op opt-in HCU_QWEN4_DRAFT_BF16_REFINE=1024; greedy draft and no adaptive verification required. No synthetic/periodic proposal.

Clean result /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-compact-serving-034827/prefix131072-restored: 253.751366826 TPS, TPOT3.940865472ms, 40 requests, smoke10/10. Prefill/firstSSE excluded.

Clean result /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-bf16-refine-serving-043007/bf16-refine1024: 252.746268503 TPS, TPOT3.956537147ms, 40 requests, smoke10/10. Prefill/firstSSE excluded.

Acceptance window correction: this client performs both warmups BEFORE metrics-before.prom and samples metrics-after after formal20. Previous helper scope text includes warmup is inaccurate for this source; global published counters may lag boundary sampling. Combined saved windows baseline69.4387725pct/length2.38877545, candidate70.1267085pct/length2.40253417. Slight window improvement is not a serving gain or unique causal attribution. See acceptance-window-contract-correction.json, including client SHA/excerpt.

Retained: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-bf16-refine-serving-043007/prefix131072-restored; reason: BF16-refined proposal did not exceed 0.5pct end-to-end and independent repeat gate. Current measurement 256.914672120TPS. New full164: False; no prior quality score transferred. Goal500 remains active/unmet.

Actual kernel path/phase evidence and honest candidate/restoration result: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/draft-bf16-refine-serving-043007/final-interpretation.json. Phase timings are profiler perturbed, not clean step/TPS predictions. CPU interval budget/ranking refreshed in docs/qwen4_bs1_launch_budget_20261207.md and JSON. No component GPU test overlapped these formal requests. Only plugin edited, no commit/push, vLLMdiffSHA256032e2ecdf7e6d9d906f57c267cb37c073282d0fa695dc54de2c53c8edb4c888b.


## 2026-12-07 04:58:04 fresh GPU0 sustained HBM reference

BW1100 / gfx938，64 CU，设备报告L2为8MiB。保持原服务在线但无推理请求，等待正式压测、独立trace和控制任务全部结束后，才运行本次独立采集。前后成功请求计数完全一致。

事件计时：1GiB/2GiB随机INT32输入，4/8 waves、4096/16384元素block；图中8个调用，4次replay、9轮事件计时。纯读最佳2074.565 GB/s；copy按读+写payload计算最佳1762.307 GB/s。纯读包含归约到小sink，sink写不计入有效字节分子。另有逐块读归约及完整copy相等检查。

硬件memory计数器为另外的独立进程，只测2GiB，每组2次编译/预热后3次正式调用。20条报告按kernel名、总work-item grid、workgroup和调用顺序严格核对，以下只汇总每组最后3次：

| 模式 | block/waves | HBM GB/s，中位数 | 工具峰值% | 推算工具分母GB/s |
|---|---:|---:|---:|---:|
| read | 4096/4 | 2064.464 | 77.541% | 2662.400 |
| copy | 4096/4 | 1764.635 | 66.280% | 2662.400 |
| read | 16384/8 | 2061.233 | 77.420% | 2662.400 |
| copy | 16384/8 | 1738.917 | 65.314% | 2662.400 |

有效payload、硬件HBM交易字节和工具理论峰值三个口径分别保留，不能替换分母。历史实际MoE gate约1453.95GB/s、down约1063.93GB/s，相对这次2074.56GB/s流式有效参照约70.1%/51.3%，仅作为不同独立采集的粗略参照，不能认定剩余29.9%/48.7%都可恢复，更不能直接推算TPS提升。原工具口径54.61%/39.96%仍保持原样。

数据说明当前流式读可稳定超过2TB/s，gate/down确实未达到这个流式参照。但源代码中的dot4、归约、路由和较小权重窗口，与纯流式读的指令和访存方式不同；下一步需要同路由、同地址映射的访存对照和ISA/资源证据来归因，不能以CU活跃度当有效算力百分比。

xprof文件：/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/hbm-sustained-calibration-044645/xprof/231255_python3.12.perf，包含speed_of_light、memory_workload、occupancy。它有独立的多次replay，不当作无profiler的时延。原始memory报告、命令、每次事件时延和调用标签均在/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/hbm-sustained-calibration-044645。采集结束后另存GPU0时钟/温度，只是采集后观测，不冒充逐kernel遥测。

当前保留服务最新40请求256.914672120TPS/TPOT3.892342900ms，smoke10/10，没有新增保留优化或新full164。BF16局部重算252.746268503TPS关闭。目标500仍active、未达成。只改插件，无commit/push，vLLMdiff不变。

Machine-readable counter selection: /pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/hbm-sustained-calibration-044645/counter-interpretation.json.


## 2026-12-07 05:10:15 retained MoE same-address memory diagnostic

独立GPU0测试，服务在线空闲，前后请求计数不变；不与正式压测重叠。使用真实保存的一组M3路由（24条路由、19个不同专家），权重、量化输入和scale为合成数据，6套完整257专家权重轮换。保留group32调度、相同expert/token寻址、grid和waves。原投影函数直接从当前插件源AST复制，文件及函数哈希存source-provenance.json。不是新的线上优化。

108个检查涵盖选中地址/INT32归约以及独立INT64点积→FP32尺度→BF16存储的选中输出；未声称完整模型精度。无profiler图事件计时：

| 类别 | 原投影µs | 同地址只读µs | 下降% | 原/只读寄存器数 |
|---|---:|---:|---:|---:|
| gate | 27.967479 | 26.464984 | 5.372 | 72/34 |
| down | 17.185823 | 15.844156 | 7.807 | 47/19 |

只读路径保留INT32校验和归约，删除dot4、尺度/路由权重和输出处理，并同时改变寄存器占用，因此差值不是某条指令的独立因果开销。结果说明即使删掉这些计算，当前寻址/调度形态仍有较高耗时；不能因为纯流式参照超过2TB/s就假设投影一定能直接达到该数值。

独立memory/compute/util采集，每个配置2次预热后3次正式调用，正式调用前1GiB flush。三轮20条目标调用按名称和geometry严格对齐，以下只取各组最后3次中位数。HBM和硬件活跃度分别来自不同采集轮次：

| 类别 | 原/只读 | HBM GB/s | 工具HBM% | CU活跃% | VALU活跃% | MMOP I8 Giops |
|---|---|---:|---:|---:|---:|---:|
| gate | 原投影 | 1453.983 | 54.612 | 65.682 | 25.213 | 0.000 |
| gate | 只读 | 1592.804 | 59.826 | 66.101 | 14.367 | 0.000 |
| down | 原投影 | 1047.512 | 39.345 | 58.059 | 29.498 | 0.000 |
| down | 只读 | 1214.730 | 45.625 | 56.885 | 13.376 | 0.000 |

有效GEMM算力按实际24条路由+3条共享输入、2*M*N*K与无profiler原投影时长计算：gate 4.049 TOPS；down 3.295 TOPS；不是峰值利用率。dot4走向量指令，MMOP I8为0正常；CU活跃度不能当作有效算力百分比。寄存器纯dot4参考41.21TOPS不等于这些访存核可达到的峰值。

xprof包含speed_of_light、memory_workload、compute_workload、occupancy。产物也有初始化/flush/replay，必须按kernel名称和geometry选择目标；重放随机初始化可能改变合成值，不能声称各轮输入逐位相同。原始xprof文件：[{'path': '/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-memory-pattern-050324/counters-050657/xprof/232019_python3.12.perf', 'bytes': 249491}]。

结论：本次对照不支持靠减少dot4/尺度算术就把整机吞吐翻倍。下一项不同的诊断是对比相同20/40MiB有效权重窗口的顺序访存与现有路由寻址，区分小工作量固定成本、寻址布局及寄存器/occupancy影响；这项尚未实现/测量，不是优化收益。不要重复已关闭的tile/cache/MMAC/路由复用扫参。

完整事件样本、108项oracle、源哈希及逐pass字段：/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-memory-pattern-050324；机器可读正式调用选择：/pod/workspace/qwen4/logs/w8a8-bs1/20261204_190112/moe-memory-pattern-050324/counters-050657/formal-counter-interpretation.json。当前模型配置未改、无新HE/TPS，500目标仍active未达成。
