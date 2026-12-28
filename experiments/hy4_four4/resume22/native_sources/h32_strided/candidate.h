#pragma once
// Verified scheduling candidate; QK/PV arithmetic order remains unchanged.
#include <cstdint>
#include <type_traits>
#include <utility>
namespace flash {

using MlsU32x2 = uint32_t __attribute__((ext_vector_type(2)));
using MlsLdsByte = char __attribute__((address_space(3)));
using MlsBf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using MlsLdsBf16x8 = MlsBf16x8 __attribute__((address_space(3)));
using MlsLdsHalf = __fp16 __attribute__((address_space(3)));

// Keep MLS's 16-head wave ownership; share one resident K/V tile between GEMMs.
template<int HeadDim = 576, bool HasSink = false, int Heads = 64>
__global__ void __launch_bounds__(Heads * 4, 1)
hy4_mls_resident_heads(const Flash_fwd_mla_params_dsa params) {
#if defined(__gfx938__)
    static_assert(HeadDim == 576);
    using E = BFloat16;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const int lane = threadIdx.x % 64;
    const int64_t query = blockIdx.x;
    extern __shared__ E mls_smem[];
    const int shared_base = static_cast<int>(reinterpret_cast<size_t>(mls_smem));
    const E* q = static_cast<const E*>(params.q_ptr)
        + query * params.q_token_stride
        + int64_t(wave * 16 + lane % 16) * params.q_head_stride;
    union_vec4_f16x2<E> q_reg[18];
    vec4_uint descriptor;
    const uint64_t base = reinterpret_cast<uint64_t>(params.k_ptr);
    descriptor[0] = static_cast<uint32_t>(base);
    descriptor[1] = static_cast<uint32_t>(base >> 32)
        | ((params.k_row_stride * 2) << 16) | 0x40000000;
    descriptor[2] = params.seqlen_k;
    descriptor[3] = 0x00020000;
    const int* indices = params.sparse_indices + query * params.sparse_indices_row_stride;
    const int voffset = (lane / 32) * 64 + (((lane % 32 / 8) ^ (lane % 4)) & 3) * 16;
    const int k_lane = ((lane % 16) / 8) * 1024 + (lane % 8) * 64
        + ((((lane % 16) / 2) ^ (lane / 16)) & 3) * 16;
    const int v_lane = 16 * (lane ^ ((lane >> 3) & 3)) + (lane >= 32 ? 512 : 0);

    uint32_t loaded_valid_mask = 0xffff;
    int cached_index_batch=0;
    int current_index_batch_slot=0;
    auto fetch_indices = [&](int tile) {
        current_index_batch_slot=tile&3;
        if((tile&3)==0) {
            int value=0;
            if(lane<64) value=__ldg(indices+(tile&~3)*16+lane);
            cached_index_batch=value;
        }
        return cached_index_batch;
    };
    auto arrange_indices = [&](int value) {
        const uint64_t invalid=static_cast<uint64_t>(__ballot(static_cast<uint32_t>(value)>=static_cast<uint32_t>(params.seqlen_k)));
        loaded_valid_mask=static_cast<uint32_t>((~invalid)>>(current_index_batch_slot*16))&0xffffu;
        return __shfl(value,current_index_batch_slot*16+(wave&1)*8+(lane&31)/4,64);
    };
    auto load_indices = [&](int tile) { return arrange_indices(fetch_indices(tile)); };
    auto issue = [&](auto pair_c, MlsU32x2 io) {
        constexpr int pair = decltype(pair_c)::value;
        if (Heads == 32 || (wave >> 1) == ((8 - pair) & 1)) {
            const int address = __builtin_amdgcn_readfirstlane(
                shared_base + (8 - pair) * 2048 + (wave & 1) * 1024 - ((((238u >> pair) & 1u) != 0) ? pair*128 : 0));
            const int column = pair * 128;
            __builtin_amdgcn_sched_barrier(0);
            if constexpr(((238u >> pair) & 1u) != 0) {
            asm volatile(
                "s_mov_b32 m0, %1\n\ts_nop 0\n\t"
                "buffer_load_dwordx4 %0, %2, 0, idxen offen offset:%3, lds\n"
                :: "v"(io), "s"(address), "s"(descriptor), "n"(column)
                : "m0", "memory");
            } else {
            asm volatile(
                "s_mov_b32 m0, %1\n\ts_nop 0\n\t"
                "buffer_load_dwordx4 %0, %2, %3, idxen offen offset:0, lds\n"
                :: "v"(io), "s"(address), "s"(descriptor), "s"(column)
                : "m0", "memory");
            }
            __builtin_amdgcn_sched_barrier(0);
        }
    };
    auto read_k = [&](auto chunk_c) {
        constexpr int chunk = decltype(chunk_c)::value;
        const MlsLdsByte* address = reinterpret_cast<const MlsLdsByte*>(
            shared_base + k_lane + (8 - chunk / 2) * 2048 + (chunk % 2) * 512);
        union {
            MlsBf16x8 raw;
            union_vec4_f16x2<E> value;
        } k;
        k.raw = *reinterpret_cast<const MlsLdsBf16x8*>(address);
        return k.value;
    };
    auto consume_k = [&](auto chunk_c, union_vec4_f16x2<E> k, vec4_fp32& scores) {
        constexpr int chunk = decltype(chunk_c)::value;
        scores = mmac_4interleave<E, float>(q_reg[chunk].f16x4[0], k.f16x4[0], scores);
        scores = mmac_4interleave<E, float>(q_reg[chunk].f16x4[1], k.f16x4[1], scores);
    };
    vec4_Accum<float> acc_o[16][2];
    #pragma unroll
    for (int chunk = 0; chunk < 16; ++chunk) {
        acc_o[chunk][0].f32 = vec4_fp32{0, 0, 0, 0};
        acc_o[chunk][1].f32 = vec4_fp32{0, 0, 0, 0};
    }
    float row_max = -INFINITY;
    float row_sum = 0;
    MlsU32x2 io = {static_cast<uint32_t>(load_indices(0)), static_cast<uint32_t>(voffset)};
    #define MLS_ISSUE(P) issue(std::integral_constant<int, P>{}, io)
    q_reg[17] = *reinterpret_cast<const union_vec4_f16x2<E>*>(
        q + 17 * 32 + (lane / 16) * 8);
    q_reg[16] = *reinterpret_cast<const union_vec4_f16x2<E>*>(
        q + 16 * 32 + (lane / 16) * 8);
    q_reg[15] = *reinterpret_cast<const union_vec4_f16x2<E>*>(
        q + 15 * 32 + (lane / 16) * 8);
    q_reg[14] = *reinterpret_cast<const union_vec4_f16x2<E>*>(
        q + 14 * 32 + (lane / 16) * 8);
    q_reg[13] = *reinterpret_cast<const union_vec4_f16x2<E>*>(
        q + 13 * 32 + (lane / 16) * 8);
    q_reg[12] = *reinterpret_cast<const union_vec4_f16x2<E>*>(
        q + 12 * 32 + (lane / 16) * 8);
    q_reg[11] = *reinterpret_cast<const union_vec4_f16x2<E>*>(
        q + 11 * 32 + (lane / 16) * 8);
    q_reg[10] = *reinterpret_cast<const union_vec4_f16x2<E>*>(
        q + 10 * 32 + (lane / 16) * 8);
    q_reg[9] = *reinterpret_cast<const union_vec4_f16x2<E>*>(
        q + 9 * 32 + (lane / 16) * 8);
    q_reg[8] = *reinterpret_cast<const union_vec4_f16x2<E>*>(
        q + 8 * 32 + (lane / 16) * 8);
    MLS_ISSUE(8);
    MLS_ISSUE(7);
    MLS_ISSUE(6);
    MLS_ISSUE(5);
    MLS_ISSUE(4);
    MLS_ISSUE(3);
    MLS_ISSUE(2);
    MLS_ISSUE(1);
    MLS_ISSUE(0);
    q_reg[7] = *reinterpret_cast<const union_vec4_f16x2<E>*>(
        q + 7 * 32 + (lane / 16) * 8);
    q_reg[6] = *reinterpret_cast<const union_vec4_f16x2<E>*>(
        q + 6 * 32 + (lane / 16) * 8);
    q_reg[5] = *reinterpret_cast<const union_vec4_f16x2<E>*>(
        q + 5 * 32 + (lane / 16) * 8);
    q_reg[4] = *reinterpret_cast<const union_vec4_f16x2<E>*>(
        q + 4 * 32 + (lane / 16) * 8);
    q_reg[3] = *reinterpret_cast<const union_vec4_f16x2<E>*>(
        q + 3 * 32 + (lane / 16) * 8);
    q_reg[2] = *reinterpret_cast<const union_vec4_f16x2<E>*>(
        q + 2 * 32 + (lane / 16) * 8);
    q_reg[1] = *reinterpret_cast<const union_vec4_f16x2<E>*>(
        q + 1 * 32 + (lane / 16) * 8);
    q_reg[0] = *reinterpret_cast<const union_vec4_f16x2<E>*>(
        q + 0 * 32 + (lane / 16) * 8);





        auto read_v_uncached = [&](auto chunk_c) {
            constexpr int chunk = decltype(chunk_c)::value;
            constexpr int offset = (8 - chunk / 2) * 2048 + (chunk % 2) * 512;
            using Raw = decltype(__builtin_amdgcn_ds_read_m32x16f16_alt(
                reinterpret_cast<MlsLdsHalf*>(shared_base + v_lane), offset));
            union {
                Raw raw;
                union_vec4_f16x2<E> value;
            } v;
            v.raw = __builtin_amdgcn_ds_read_m32x16f16_alt(
                reinterpret_cast<MlsLdsHalf*>(shared_base + v_lane), offset);
            return v.value;
        };

    auto xor16=[](float x) {
        union { float f; int i; } value;
        value.f=x;
        value.i=__builtin_amdgcn_ds_swizzle(value.i,0x401f);
        return value.f;
    };
    auto xor32=[&](float x) {
        union { float f; int i; } value;
        value.f=x;
        value.i=__builtin_amdgcn_ds_permute((lane^32)*4,value.i);
        return value.f;
    };
    auto process_tile=[&](auto next_c,int tile) __attribute__((always_inline)) {
        constexpr bool next=decltype(next_c)::value;
        // The ring refill loads the next mask before this tile's softmax.
        const uint32_t valid_mask = loaded_valid_mask;
        vec4_fp32 scores = {0, 0, 0, 0};
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(2)\n\ts_barrier\n" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        // Hide the next index load behind the current tile's first QK group.
        const int next_indices = next ? fetch_indices(tile + 1) : 0;
        auto qk_group=[&]<size_t... I>(std::index_sequence<I...>,auto first_c) __attribute__((always_inline)) {
            constexpr int first=decltype(first_c)::value;
            union_vec4_f16x2<E> operands[sizeof...(I)];
            ((operands[I]=read_k(std::integral_constant<int,first-static_cast<int>(I)>{})),...);
            __builtin_amdgcn_sched_barrier(0);
            (consume_k(std::integral_constant<int,first-static_cast<int>(I)>{},operands[I],scores),...);
        };
        qk_group(std::make_index_sequence<4>{},std::integral_constant<int,17>{});
        qk_group(std::make_index_sequence<4>{},std::integral_constant<int,13>{});
        qk_group(std::make_index_sequence<2>{},std::integral_constant<int,9>{});
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier\n" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        if constexpr(next) {
            io[0]=arrange_indices(next_indices);
            MLS_ISSUE(8);
        }
        qk_group(std::make_index_sequence<3>{},std::integral_constant<int,7>{});
        qk_group(std::make_index_sequence<1>{},std::integral_constant<int,4>{});
        qk_group(std::make_index_sequence<4>{},std::integral_constant<int,3>{});

        if (__builtin_expect(valid_mask != 0xffff,0)) {
            const uint32_t mask4=valid_mask >> ((lane / 16) * 4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                scores[i] = (mask4 & (1u << i)) ? scores[i] : -INFINITY;
            }
        }

        auto mx2=[](float a,float b){float c;asm("v_max_f32 %0,%1,%2":"=v"(c):"v"(a),"v"(b));return c;};
        auto mx3=[](float a,float b,float c){float d;asm("v_max3_f32 %0,%1,%2,%3":"=v"(d):"v"(a),"v"(b),"v"(c));return d;};
        float alpha=1.0f;
        // Skip the cross-lane reduction when this tile cannot increase any maximum.
        const float local_max=mx2(mx3(scores[0],scores[1],scores[2]),scores[3]);
        const bool do_rescale=__ballot(local_max>row_max)!=0;
        if(__builtin_expect(do_rescale,0)) {
            float maximum=local_max;
            maximum=mx2(maximum,xor16(maximum));
            maximum=mx3(maximum,xor32(maximum),row_max);
            alpha=__builtin_amdgcn_exp2f((row_max-maximum)*params.scale_softmax_log2);
            row_sum *= alpha;
            row_max=maximum;
        }
        __builtin_amdgcn_sched_barrier(0);
        auto early_v15=read_v_uncached(std::integral_constant<int,15>{});
        auto early_v14=read_v_uncached(std::integral_constant<int,14>{});
        union_vec4_f16x2<E> bottom_v[2];
        auto read_v=[&](auto c) {
            constexpr int chunk=decltype(c)::value;
            if constexpr(chunk==15) return early_v15;
            else if constexpr(chunk==14) return early_v14;
            else if constexpr(chunk==7) return bottom_v[0];
            else if constexpr(chunk==5) return bottom_v[1];
            else return read_v_uncached(c);
        };
        float sum = 0;
        union_vec2_f16x2<E> probability;
        const float shifted_max = row_max == -INFINITY ? 0.0f : row_max;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            scores[i] = __builtin_amdgcn_exp2f(scores[i] * params.scale_softmax_log2
                                             - shifted_max * params.scale_softmax_log2);

        }
        // Preserve R6's tile sum followed by its single row-sum update.
        asm volatile("v_add_f32 %0,%2,%3\n\t"
                     "v_add_f32 %0,%0,%4\n\t"
                     "v_add_f32 %0,%0,%5\n\t"
                     "v_add_f32 %1,%0,%1"
                     : "=&v"(sum),"+v"(row_sum)
                     : "v"(scores[1]),"v"(scores[0]),"v"(scores[2]),"v"(scores[3]));
        const __float2 low = {scores[0], scores[1]};
        const __float2 high = {scores[2], scores[3]};
        probability.f16x2[0] = DownCastPair<float, E>(low);
        probability.f16x2[1] = DownCastPair<float, E>(high);

        auto consume_v = [&](auto chunk_c, union_vec4_f16x2<E> v) {
            constexpr int chunk = decltype(chunk_c)::value;
            acc_o[chunk][0].f32 = mmac_4interleave<E, float>(
                probability.f16x4, v.f16x4[0], acc_o[chunk][0].f32);
            acc_o[chunk][1].f32 = mmac_4interleave<E, float>(
                probability.f16x4, v.f16x4[1], acc_o[chunk][1].f32);
        };
        auto pv_group=[&]<size_t... I>(std::index_sequence<I...>,auto first_c) __attribute__((always_inline)) {
            constexpr int first=decltype(first_c)::value;
            union_vec4_f16x2<E> operands[sizeof...(I)];
            ((operands[I]=read_v(std::integral_constant<int,first-static_cast<int>(I)>{})),...);
            // Overlap LDS reads with scaling only the outputs consumed by this group.
            if(__builtin_expect(do_rescale,0)) {
                const __float2 factor={alpha,alpha};
                ([&] {
                    constexpr int chunk=first-static_cast<int>(I);
                    #pragma unroll
                    for(int half=0;half<2;++half) {
                        #pragma unroll
                        for(int pair=0;pair<2;++pair) {
                            acc_o[chunk][half].u64[pair]=__builtin_hcu_pk_mul_f32(acc_o[chunk][half].u64[pair],factor);
                        }
                    }
                }(),...);
            }
            __builtin_amdgcn_sched_barrier(0);
            (consume_v(std::integral_constant<int,first-static_cast<int>(I)>{},operands[I]),...);
        };
        pv_group(std::make_index_sequence<4>{},std::integral_constant<int,15>{});
        pv_group(std::make_index_sequence<4>{},std::integral_constant<int,11>{});
        __builtin_amdgcn_sched_barrier(0);
        bottom_v[0]=read_v_uncached(std::integral_constant<int,7>{});
        bottom_v[1]=read_v_uncached(std::integral_constant<int,5>{});
        __builtin_amdgcn_sched_barrier(0);
        __builtin_amdgcn_sched_barrier(0);
        if constexpr(next) { asm volatile("s_barrier\n" ::: "memory"); }
        __builtin_amdgcn_sched_barrier(0);
        if constexpr(next) { MLS_ISSUE(7); MLS_ISSUE(6); MLS_ISSUE(5); MLS_ISSUE(4); }
        pv_group(std::make_index_sequence<4>{},std::integral_constant<int,7>{});
        pv_group(std::make_index_sequence<4>{},std::integral_constant<int,3>{});
        __builtin_amdgcn_sched_barrier(0);
        if constexpr(next) { asm volatile("s_barrier\n" ::: "memory"); }
        __builtin_amdgcn_sched_barrier(0);
        if constexpr(next) { MLS_ISSUE(3); MLS_ISSUE(2); MLS_ISSUE(1); MLS_ISSUE(0); }
    };
    #pragma unroll 12
    for(int tile=0;tile<120;++tile) process_tile(std::true_type{},tile);
    #pragma unroll 1
    for(int tile=120;tile<127;++tile) process_tile(std::true_type{},tile);
    process_tile(std::false_type{},127);
    #undef MLS_ISSUE
    row_sum += xor16(row_sum);
    row_sum += xor32(row_sum);
    const int64_t head = wave * 16 + lane % 16;
    float inverse = row_sum == 0 ? 0.0f : 1.0f / row_sum;
    if constexpr (HasSink) {
        if (row_sum != 0.0f) {
            const float delta = (row_max * params.scale_softmax + logf(row_sum)
                                 - params.attn_sink[head]) * CUDART_L2E_F;
            const float exp_neg_abs = __builtin_amdgcn_exp2f(-__builtin_fabsf(delta));
            inverse *= (delta >= 0.0f ? 1.0f : exp_neg_abs) / (1.0f + exp_neg_abs);
        }
    }
    E* output = static_cast<E*>(params.o_ptr) + query * params.o_row_stride + head * params.o_head_stride;
    #pragma unroll
    for (int chunk = 0; chunk < 16; ++chunk) {
        union_vec4_f16x2<E> packed;
        const __float2 factor={inverse,inverse};
        #pragma unroll
        for(int h=0;h<2;++h) {
            acc_o[chunk][h].u64[0]=__builtin_hcu_pk_mul_f32(acc_o[chunk][h].u64[0],factor);
            acc_o[chunk][h].u64[1]=__builtin_hcu_pk_mul_f32(acc_o[chunk][h].u64[1],factor);
        }
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const __float2 pair = {acc_o[chunk][0].f32[e],acc_o[chunk][1].f32[e]};
            packed.f16x2[e] = DownCastPair<float, E>(pair);
        }
        __builtin_nontemporal_store(packed.f32,reinterpret_cast<vec4_fp32*>(output + chunk * 32 + (lane / 16) * 8));
    }
    if (lane < 16) {
        if (params.softmax_lse_ptr) {
            static_cast<float*>(params.softmax_lse_ptr)[query * Heads + head] =
                row_sum == 0.0f ? INFINITY : row_max * params.scale_softmax + logf(row_sum);
        }
        if (params.scores_max_ptr) {
            params.scores_max_ptr[query * Heads + head] = row_max * params.scale_softmax;
        }
    }
#endif
}

}  // namespace flash
