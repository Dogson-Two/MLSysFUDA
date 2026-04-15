#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <float.h>

// Helper: reinterpret at::BFloat16 pointer as __nv_bfloat16 pointer
inline __device__ const __nv_bfloat16* to_nv_bf16(const at::BFloat16* p) {
    return reinterpret_cast<const __nv_bfloat16*>(p);
}
inline __device__ __nv_bfloat16* to_nv_bf16(at::BFloat16* p) {
    return reinterpret_cast<__nv_bfloat16*>(p);
}

// Helper: load 4 bfloat16 and convert to float4
inline __device__ float4 ld_bfloat164(const at::BFloat16* p, int idx) {
    const __nv_bfloat162* ptr = reinterpret_cast<const __nv_bfloat162*>(to_nv_bf16(p) + idx);
    __nv_bfloat162 v01 = ptr[0];
    __nv_bfloat162 v23 = ptr[1];
    return make_float4(
        __bfloat162float(v01.x), __bfloat162float(v01.y),
        __bfloat162float(v23.x), __bfloat162float(v23.y)
    );
}

// Helper: store 4 floats as bfloat16
inline __device__ void st_bfloat164(at::BFloat16* p, int idx, float4 v) {
    __nv_bfloat162* ptr = reinterpret_cast<__nv_bfloat162*>(to_nv_bf16(p) + idx);
    ptr[0] = make_bfloat162(__float2bfloat16(v.x), __float2bfloat16(v.y));
    ptr[1] = make_bfloat162(__float2bfloat16(v.z), __float2bfloat16(v.w));
}

// Warp-level reduction sum using shuffle
__device__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// Block-wide reduction sum: reduce across warps, result broadcasted to all threads
__device__ float block_reduce_sum(float val) {
    __shared__ float sdata[32];
    int tid = threadIdx.x;
    int warpId = tid / 32;
    int laneId = tid % 32;
    int numWarps = (blockDim.x + 31) / 32;

    // Warp-level reduction
    val = warp_reduce_sum(val);

    if (laneId == 0) {
        sdata[warpId] = val;
    }
    __syncthreads();

    // Final reduction by warp 0
    if (tid < 32) {
        val = (tid < numWarps) ? sdata[tid] : 0.0f;
        val = warp_reduce_sum(val);
        if (tid == 0) {
            sdata[0] = val;
        }
    }
    __syncthreads();
    return sdata[0];
}

__global__ void dsa_sparse_attention_kernel(
    const at::BFloat16* __restrict__ q_nope,
    const at::BFloat16* __restrict__ q_pe,
    const at::BFloat16* __restrict__ ckv_cache,
    const at::BFloat16* __restrict__ kpe_cache,
    const int* __restrict__ sparse_indices,
    float sm_scale,
    at::BFloat16* __restrict__ output,
    float* __restrict__ lse,
    int num_tokens,
    int num_heads,
    int head_dim_ckv,
    int head_dim_kpe,
    int num_pages,
    int page_size,
    int topk
) {
    int b_idx = blockIdx.x;  // token index
    int h_idx = blockIdx.y;  // head index
    int tid = threadIdx.x;

    if (b_idx >= num_tokens || h_idx >= num_heads) return;

    // Query pointers for this (token, head)
    const at::BFloat16* q_nope_ptr = q_nope + (b_idx * num_heads + h_idx) * head_dim_ckv;
    const at::BFloat16* q_pe_ptr   = q_pe   + (b_idx * num_heads + h_idx) * head_dim_kpe;

    // Shared memory layout: q_nope + q_pe + acc
    extern __shared__ char smem[];
    float* sq_nope = (float*)smem;
    float* sq_pe   = sq_nope + head_dim_ckv;
    float* sacc    = sq_pe   + head_dim_kpe;

    // Load queries into shared memory with vectorized loads (4 elements per iteration)
    int dim_ckv_vec = head_dim_ckv / 4;
    for (int i = tid; i < dim_ckv_vec; i += blockDim.x) {
        float4 v = ld_bfloat164(q_nope_ptr, i * 4);
        sq_nope[i * 4]     = v.x;
        sq_nope[i * 4 + 1] = v.y;
        sq_nope[i * 4 + 2] = v.z;
        sq_nope[i * 4 + 3] = v.w;
    }
    // Scalar tail
    int tail_ckv = head_dim_ckv & 3;
    if (tid == 0 && tail_ckv) {
        int base = head_dim_ckv - tail_ckv;
        #pragma unroll
        for (int j = 0; j < tail_ckv; ++j) {
            sq_nope[base + j] = static_cast<float>(q_nope_ptr[base + j]);
        }
    }

    int dim_kpe_vec = head_dim_kpe / 4;
    for (int i = tid; i < dim_kpe_vec; i += blockDim.x) {
        float4 v = ld_bfloat164(q_pe_ptr, i * 4);
        sq_pe[i * 4]     = v.x;
        sq_pe[i * 4 + 1] = v.y;
        sq_pe[i * 4 + 2] = v.z;
        sq_pe[i * 4 + 3] = v.w;
    }
    int tail_kpe = head_dim_kpe & 3;
    if (tid == 0 && tail_kpe) {
        int base = head_dim_kpe - tail_kpe;
        #pragma unroll
        for (int j = 0; j < tail_kpe; ++j) {
            sq_pe[base + j] = static_cast<float>(q_pe_ptr[base + j]);
        }
    }

    // Initialize accumulator
    for (int i = tid; i < head_dim_ckv; i += blockDim.x) {
        sacc[i] = 0.0f;
    }
    __syncthreads();

    float max_val = -FLT_MAX;
    float sum_exp = 0.0f;

    const int* indices_ptr = sparse_indices + b_idx * topk;

    // Each thread keeps partial dot products in registers for vectorized key loads
    for (int k = 0; k < topk; k++) {
        int sparse_idx = indices_ptr[k];
        bool valid = (sparse_idx >= 0);

        int page_idx = 0, page_offset = 0;
        if (valid) {
            page_idx = sparse_idx / page_size;
            page_offset = sparse_idx % page_size;
            if (page_idx >= num_pages) valid = false;
        }

        float dot_ckv = 0.0f;
        float dot_kpe = 0.0f;

        if (valid) {
            const at::BFloat16* k_ckv_ptr = ckv_cache + (page_idx * page_size + page_offset) * head_dim_ckv;
            const at::BFloat16* k_kpe_ptr = kpe_cache + (page_idx * page_size + page_offset) * head_dim_kpe;

            // Vectorized dot product for ckv (4 elements per iteration)
            for (int i = tid; i < dim_ckv_vec; i += blockDim.x) {
                float4 kvec = ld_bfloat164(k_ckv_ptr, i * 4);
                float q0 = sq_nope[i * 4];
                float q1 = sq_nope[i * 4 + 1];
                float q2 = sq_nope[i * 4 + 2];
                float q3 = sq_nope[i * 4 + 3];
                dot_ckv += q0 * kvec.x + q1 * kvec.y + q2 * kvec.z + q3 * kvec.w;
            }
            // Scalar tail
            if (tid == 0 && tail_ckv) {
                int base = head_dim_ckv - tail_ckv;
                #pragma unroll
                for (int j = 0; j < tail_ckv; ++j) {
                    dot_ckv += sq_nope[base + j] * static_cast<float>(k_ckv_ptr[base + j]);
                }
            }

            // Vectorized dot product for kpe
            for (int i = tid; i < dim_kpe_vec; i += blockDim.x) {
                float4 kvec = ld_bfloat164(k_kpe_ptr, i * 4);
                float q0 = sq_pe[i * 4];
                float q1 = sq_pe[i * 4 + 1];
                float q2 = sq_pe[i * 4 + 2];
                float q3 = sq_pe[i * 4 + 3];
                dot_kpe += q0 * kvec.x + q1 * kvec.y + q2 * kvec.z + q3 * kvec.w;
            }
            if (tid == 0 && tail_kpe) {
                int base = head_dim_kpe - tail_kpe;
                #pragma unroll
                for (int j = 0; j < tail_kpe; ++j) {
                    dot_kpe += sq_pe[base + j] * static_cast<float>(k_kpe_ptr[base + j]);
                }
            }
        }
        // For invalid entries, dot products remain 0.0f and logit will be masked later

        dot_ckv = block_reduce_sum(dot_ckv);
        dot_kpe = block_reduce_sum(dot_kpe);

        float logit = (dot_ckv + dot_kpe) * sm_scale;
        if (!valid) logit = -FLT_MAX;

        // Online softmax update (only thread 0 computes, then broadcast via shared memory)
        __shared__ float s_rescale, s_weight, s_sum_exp;
        if (tid == 0) {
            float new_max = fmaxf(max_val, logit);
            s_rescale = expf(max_val - new_max);
            s_weight  = valid ? expf(logit - new_max) : 0.0f;
            s_sum_exp = sum_exp * s_rescale + s_weight;
            max_val = new_max;
            sum_exp = s_sum_exp;
        }
        __syncthreads();

        float rescale = s_rescale;
        float weight  = s_weight;

        // Update accumulator (vectorized if valid, otherwise just rescale)
        if (valid) {
            const at::BFloat16* k_ckv_ptr = ckv_cache + (page_idx * page_size + page_offset) * head_dim_ckv;
            for (int i = tid; i < dim_ckv_vec; i += blockDim.x) {
                float4 kvec = ld_bfloat164(k_ckv_ptr, i * 4);
                int i0 = i * 4;
                int i1 = i * 4 + 1;
                int i2 = i * 4 + 2;
                int i3 = i * 4 + 3;
                sacc[i0] = sacc[i0] * rescale + weight * kvec.x;
                sacc[i1] = sacc[i1] * rescale + weight * kvec.y;
                sacc[i2] = sacc[i2] * rescale + weight * kvec.z;
                sacc[i3] = sacc[i3] * rescale + weight * kvec.w;
            }
            if (tid == 0 && tail_ckv) {
                int base = head_dim_ckv - tail_ckv;
                #pragma unroll
                for (int j = 0; j < tail_ckv; ++j) {
                    sacc[base + j] = sacc[base + j] * rescale + weight * static_cast<float>(k_ckv_ptr[base + j]);
                }
            }
        } else {
            for (int i = tid; i < head_dim_ckv; i += blockDim.x) {
                sacc[i] = sacc[i] * rescale;
            }
        }
        __syncthreads();
    }

    // Broadcast sum_exp to all threads
    __shared__ float s_sum_exp_final;
    if (tid == 0) {
        s_sum_exp_final = sum_exp;
    }
    __syncthreads();
    float final_sum_exp = s_sum_exp_final;

    // Write output with vectorized stores (4 elements per iteration)
    at::BFloat16* out_ptr = output + (b_idx * num_heads + h_idx) * head_dim_ckv;
    if (final_sum_exp > 0) {
        float inv_sum = 1.0f / final_sum_exp;
        for (int i = tid; i < dim_ckv_vec; i += blockDim.x) {
            int i0 = i * 4;
            float4 v;
            v.x = sacc[i0] * inv_sum;
            v.y = sacc[i0 + 1] * inv_sum;
            v.z = sacc[i0 + 2] * inv_sum;
            v.w = sacc[i0 + 3] * inv_sum;
            st_bfloat164(out_ptr, i0, v);
        }
        if (tid == 0 && tail_ckv) {
            int base = head_dim_ckv - tail_ckv;
            #pragma unroll
            for (int j = 0; j < tail_ckv; ++j) {
                out_ptr[base + j] = static_cast<at::BFloat16>(sacc[base + j] * inv_sum);
            }
        }
    } else {
        for (int i = tid; i < dim_ckv_vec; i += blockDim.x) {
            int i0 = i * 4;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            st_bfloat164(out_ptr, i0, v);
        }
        if (tid == 0 && tail_ckv) {
            int base = head_dim_ckv - tail_ckv;
            #pragma unroll
            for (int j = 0; j < tail_ckv; ++j) {
                out_ptr[base + j] = static_cast<at::BFloat16>(0.0f);
            }
        }
    }

    // Write LSE (log2 base)
    if (tid == 0) {
        const float ln2 = 0.6931471805599453f;
        float lse_val = (sum_exp > 0) ? (max_val + logf(sum_exp)) / ln2 : -INFINITY;
        lse[b_idx * num_heads + h_idx] = lse_val;
    }
}

// Host wrapper using PyTorch tensors
void kernel(
    at::Tensor q_nope, at::Tensor q_pe,
    at::Tensor ckv_cache, at::Tensor kpe_cache,
    at::Tensor sparse_indices, double sm_scale,
    at::Tensor output, at::Tensor lse
) {
    q_nope = q_nope.contiguous();
    q_pe = q_pe.contiguous();
    ckv_cache = ckv_cache.contiguous();
    kpe_cache = kpe_cache.contiguous();
    sparse_indices = sparse_indices.contiguous();
    output = output.contiguous();
    lse = lse.contiguous();

    int num_tokens   = q_nope.size(0);
    int num_heads    = q_nope.size(1);
    int head_dim_ckv = q_nope.size(2);
    int head_dim_kpe = q_pe.size(2);
    int num_pages    = ckv_cache.size(0);
    int page_size    = ckv_cache.size(1);
    int topk         = sparse_indices.size(1);

    const at::BFloat16* q_nope_ptr = q_nope.data_ptr<at::BFloat16>();
    const at::BFloat16* q_pe_ptr   = q_pe.data_ptr<at::BFloat16>();
    const at::BFloat16* ckv_ptr    = ckv_cache.data_ptr<at::BFloat16>();
    const at::BFloat16* kpe_ptr    = kpe_cache.data_ptr<at::BFloat16>();
    at::BFloat16* out_ptr = output.data_ptr<at::BFloat16>();
    float* lse_ptr = lse.data_ptr<float>();

    at::Tensor sparse_indices_int32;
    if (sparse_indices.dtype() == at::kInt) {
        sparse_indices_int32 = sparse_indices;
    } else if (sparse_indices.dtype() == at::kLong) {
        sparse_indices_int32 = sparse_indices.to(at::kInt);
    } else {
        TORCH_CHECK(false, "sparse_indices must be int32 or int64, got ", sparse_indices.dtype());
    }
    const int* indices_ptr = sparse_indices_int32.data_ptr<int>();

    dim3 grid(num_tokens, num_heads);
    dim3 block(128);

    int smem_size = (head_dim_ckv * 2 + head_dim_kpe) * sizeof(float);

    dsa_sparse_attention_kernel<<<grid, block, smem_size>>>(
        q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, indices_ptr,
        static_cast<float>(sm_scale), out_ptr, lse_ptr,
        num_tokens, num_heads, head_dim_ckv, head_dim_kpe,
        num_pages, page_size, topk
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        TORCH_CHECK(false, "CUDA kernel failed: ", cudaGetErrorString(err));
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("kernel", &kernel, "DSA Sparse Attention CUDA kernel v2.1 (4-wide vectorized loads)");
}
