// Optional gfx936 vision LayerNorm + INT8 library built by tools/build_vision_norm_quant.py.
// Welford/vectorization reference: PyTorch v2.11.0 layer_norm_kernel.cu.
#include <hip/hip_runtime.h>
#include <c10/util/BFloat16.h>
#include <cmath>
#include <cstdint>

using BF = c10::BFloat16;
struct alignas(8) Pack4 { BF value[4]; };
struct Moments { float average, centered, size; };

__device__ __forceinline__ Moments append(Moments a, float value) {
  float difference = value - a.average;
  float count = a.size + 1.f;
  float average = a.average + difference * __builtin_amdgcn_rcpf(count);
  return {average, a.centered + difference * (value - average), count};
}

__device__ __forceinline__ Moments merge(Moments left, Moments right) {
  float count = left.size + right.size;
  if (count == 0.f) return {0.f, 0.f, 0.f};
  float inverse = __builtin_amdgcn_rcpf(count);
  float right_fraction = right.size * inverse;
  float left_fraction = left.size * inverse;
  float difference = left.average - right.average;
  return {right_fraction * right.average + left_fraction * left.average,
          right.centered + left.centered + difference * difference * right.size * left_fraction,
          count};
}

__global__ void vision_norm_quant(const BF* input, const BF* gamma, const BF* beta,
    BF* output, int8_t* quanted, float* scales, float* means, float* reciprocals,
    int width, float epsilon) {
  __shared__ float temporary[16];
  int lane = threadIdx.x, wave = threadIdx.y;
  int thread = lane + wave * blockDim.x;
  int threads = blockDim.x * blockDim.y;
  int64_t offset = static_cast<int64_t>(blockIdx.x) * width;
  const Pack4* source = reinterpret_cast<const Pack4*>(input + offset);
  Moments state{0.f, 0.f, 0.f};
  for (int group = thread; group < width / 4; group += threads) {
    Pack4 values = source[group];
    #pragma unroll
    for (int component = 0; component < 4; ++component)
      state = append(state, static_cast<float>(values.value[component]));
  }
  for (int distance = 32; distance; distance >>= 1) {
    Moments other{__shfl_down(state.average, distance),
                  __shfl_down(state.centered, distance),
                  __shfl_down(state.size, distance)};
    state = merge(state, other);
  }
  for (int distance = 2; distance; distance >>= 1) {
    if (lane == 0 && wave >= distance && wave < 2 * distance) {
      int target = wave - distance;
      temporary[target * 2] = state.average;
      temporary[target * 2 + 1] = state.centered;
      temporary[4 + target] = state.size;
    }
    __syncthreads();
    if (lane == 0 && wave < distance)
      state = merge(state, {temporary[wave * 2], temporary[wave * 2 + 1], temporary[4 + wave]});
    __syncthreads();
  }
  if (thread == 0) {
    temporary[0] = state.average;
    temporary[1] = state.centered / static_cast<float>(width);
  }
  __syncthreads();
  float average = temporary[0];
  float reciprocal = rsqrtf(temporary[1] + epsilon);
  float retained[8];
  float maximum = 0.f;
  for (int part = 0; part < 2; ++part) {
    int group = thread + part * threads;
    if (group < width / 4) {
      Pack4 values = source[group];
      const Pack4 weights = reinterpret_cast<const Pack4*>(gamma)[group];
      const Pack4 biases = reinterpret_cast<const Pack4*>(beta)[group];
      Pack4 result;
      #pragma unroll
      for (int component = 0; component < 4; ++component) {
        float normalized = static_cast<float>(weights.value[component]) *
            (reciprocal * (static_cast<float>(values.value[component]) - average)) +
            static_cast<float>(biases.value[component]);
        result.value[component] = BF(normalized);
        float rounded = static_cast<float>(result.value[component]);
        retained[part * 4 + component] = rounded;
        maximum = fmaxf(maximum, fabsf(rounded));
      }
      reinterpret_cast<Pack4*>(output + offset)[group] = result;
    }
  }
  for (int distance = 32; distance; distance >>= 1)
    maximum = fmaxf(maximum, __shfl_xor(maximum, distance));
  if (lane == 0) temporary[8 + wave] = maximum;
  __syncthreads();
  maximum = fmaxf(fmaxf(temporary[8], temporary[9]), fmaxf(temporary[10], temporary[11]));
  maximum = fmaxf(maximum, 1e-10f);
  float factor = 127.f / maximum;
  for (int part = 0; part < 2; ++part) {
    int group = thread + part * threads;
    if (group < width / 4) {
      #pragma unroll
      for (int component = 0; component < 4; ++component)
        quanted[offset + group * 4 + component] = static_cast<int8_t>(nearbyintf(retained[part * 4 + component] * factor));
    }
  }
  if (thread == 0) {
    means[blockIdx.x] = average;
    reciprocals[blockIdx.x] = reciprocal;
    scales[blockIdx.x] = maximum / 127.f;
  }
  return;
}

extern "C" int launch_vision_norm_quant(const void* x, const void* gamma, const void* beta,
    void* y, void* q, void* scales, void* means, void* reciprocals, int rows,
    void* stream) {
  hipLaunchKernelGGL(vision_norm_quant, dim3(rows), dim3(64, 4), 0,
      reinterpret_cast<hipStream_t>(stream), static_cast<const BF*>(x),
      static_cast<const BF*>(gamma), static_cast<const BF*>(beta),
      static_cast<BF*>(y), static_cast<int8_t*>(q), static_cast<float*>(scales),
      static_cast<float*>(means), static_cast<float*>(reciprocals), 1152, 1e-6f);
  return static_cast<int>(hipGetLastError());
}

// Preserve the original logical Welford tree; pin fast reciprocal counts
// to prevent compiler constant folding from changing DTK rounding.
__device__ __forceinline__ Moments append_runtime(Moments a, float value) {
  float difference = value - a.average;
  float count = a.size + 1.f;
  asm volatile("" : "+v"(count));
  float average = a.average + difference * __builtin_amdgcn_rcpf(count);
  return {average, a.centered + difference * (value - average), count};
}

__device__ __forceinline__ Moments merge_runtime(Moments left, Moments right) {
  float count = left.size + right.size;
  if (count == 0.f) return {0.f, 0.f, 0.f};
  asm volatile("" : "+v"(count));
  float inverse = __builtin_amdgcn_rcpf(count);
  float right_fraction = right.size * inverse;
  float left_fraction = left.size * inverse;
  float difference = left.average - right.average;
  return {right_fraction * right.average + left_fraction * left.average,
          right.centered + left.centered + difference * difference * right.size * left_fraction,
          count};
}


__device__ __forceinline__ Moments materialize(Moments state) {
  asm volatile("" : "+v"(state.average), "+v"(state.centered), "+v"(state.size));
  return state;
}

template<int Waves>
__global__ void vision_norm_waves(const BF* input, const BF* gamma, const BF* beta,
    BF* output, int8_t* quanted, float* scales, float* means, float* reciprocals) {
  constexpr int width=1152, threads=64*Waves, states_count=4/Waves;
  constexpr int parts=(width/4+threads-1)/threads;
  constexpr float epsilon=1e-6f;
  __shared__ float temporary[16];
  int lane=threadIdx.x, wave=threadIdx.y, thread=lane+64*wave;
  int64_t offset=static_cast<int64_t>(blockIdx.x)*width;
  const Pack4* source=reinterpret_cast<const Pack4*>(input+offset);
  Moments states[states_count];
  #pragma unroll
  for(int slot=0;slot<states_count;++slot) {
    Moments state{0.f,0.f,0.f};
    int logical_thread=thread+slot*threads;
    for(int group=logical_thread;group<width/4;group+=256) {
      Pack4 values=source[group];
      #pragma unroll
      for(int c=0;c<4;++c) state=append_runtime(state,static_cast<float>(values.value[c]));
    }
    for(int distance=32;distance;distance>>=1) {
      Moments other{__shfl_down(state.average,distance),__shfl_down(state.centered,distance),__shfl_down(state.size,distance)};
      state=merge_runtime(state,other);
    }
    states[slot]=materialize(state);
  }
  Moments state=states[0];
  if constexpr(Waves==2) state=materialize(merge_runtime(states[0],states[1]));
  if constexpr(Waves==1) state=materialize(merge_runtime(materialize(merge_runtime(states[0],states[2])),materialize(merge_runtime(states[1],states[3]))));
  if constexpr(Waves>1) {
    for(int distance=Waves/2;distance;distance>>=1) {
      if(lane==0 && wave>=distance && wave<2*distance) {
        int target=wave-distance;
        temporary[target*2]=state.average;
        temporary[target*2+1]=state.centered;
        temporary[Waves+target]=state.size;
      }
      __syncthreads();
      if(lane==0 && wave<distance)
        state=merge_runtime(state,{temporary[wave*2],temporary[wave*2+1],temporary[Waves+wave]});
      __syncthreads();
    }
    if(thread==0) {
      temporary[0]=state.average;
      temporary[1]=state.centered/static_cast<float>(width);
    }
    __syncthreads();
  }
  float average,variance;
  if constexpr(Waves==1) {
    average=__shfl(state.average,0);
    variance=__shfl(state.centered,0)/static_cast<float>(width);
  } else { average=temporary[0]; variance=temporary[1]; }
  float reciprocal=rsqrtf(variance+epsilon);
  float retained[parts*4];
  float maximum=0.f;
  #pragma unroll
  for(int part=0;part<parts;++part) {
    int group=thread+part*threads;
    if(group<width/4) {
      Pack4 values=source[group];
      const Pack4 weights=reinterpret_cast<const Pack4*>(gamma)[group];
      const Pack4 biases=reinterpret_cast<const Pack4*>(beta)[group];
      Pack4 result;
      #pragma unroll
      for(int c=0;c<4;++c) {
        float normalized=static_cast<float>(weights.value[c])*(reciprocal*(static_cast<float>(values.value[c])-average))+static_cast<float>(biases.value[c]);
        result.value[c]=BF(normalized);
        float rounded=static_cast<float>(result.value[c]);
        retained[part*4+c]=rounded;
        maximum=fmaxf(maximum,fabsf(rounded));
      }
      reinterpret_cast<Pack4*>(output+offset)[group]=result;
    }
  }
  for(int distance=32;distance;distance>>=1) maximum=fmaxf(maximum,__shfl_xor(maximum,distance));
  if constexpr(Waves>1) {
    if(lane==0)temporary[8+wave]=maximum;
    __syncthreads();
    maximum=temporary[8];
    #pragma unroll
    for(int w=1;w<Waves;++w) maximum=fmaxf(maximum,temporary[8+w]);
  }
  maximum=fmaxf(maximum,1e-10f);
  float factor=127.f/maximum;
  #pragma unroll
  for(int part=0;part<parts;++part) {
    int group=thread+part*threads;
    if(group<width/4) {
      #pragma unroll
      for(int c=0;c<4;++c) quanted[offset+group*4+c]=static_cast<int8_t>(nearbyintf(retained[part*4+c]*factor));
    }
  }
  if(thread==0) {
    means[blockIdx.x]=average; reciprocals[blockIdx.x]=reciprocal; scales[blockIdx.x]=maximum/127.f;
  }
  return;
}
template<int Waves>
int launch_waves(const void* x,const void* gamma,const void* beta,void* y,void* q,void* scales,void* means,void* reciprocals,int rows,void* stream) {
  hipLaunchKernelGGL(vision_norm_waves<Waves>,dim3(rows),dim3(64,Waves),0,reinterpret_cast<hipStream_t>(stream),static_cast<const BF*>(x),static_cast<const BF*>(gamma),static_cast<const BF*>(beta),static_cast<BF*>(y),static_cast<int8_t*>(q),static_cast<float*>(scales),static_cast<float*>(means),static_cast<float*>(reciprocals));
  return static_cast<int>(hipGetLastError());
}

extern "C" int launch_vision_norm_quant_waves(const void* x, const void* gamma, const void* beta,
    void* y, void* q, void* scales, void* means, void* reciprocals, int rows,
    void* stream) {
  return launch_waves<1>(x,gamma,beta,y,q,scales,means,reciprocals,rows,stream);
}
