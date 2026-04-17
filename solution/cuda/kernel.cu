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
    int tid = threadIdx.x;   // 0..31

    if (b_idx >= num_tokens || h_idx >= num_heads) return;

    const at::BFloat16* q_nope_ptr = q_nope + (b_idx * num_heads + h_idx) * head_dim_ckv;
    const at::BFloat16* q_pe_ptr   = q_pe   + (b_idx * num_heads + h_idx) * head_dim_kpe;

    // Shared memory layout: q_nope + q_pe + acc + k_ckv + k_kpe
    extern __shared__ char smem[];
    float* sq_nope = (float*)smem;
    float* sq_pe   = sq_nope + head_dim_ckv;
    float* sacc    = sq_pe   + head_dim_kpe;
    float* sk_ckv  = sacc    + head_dim_ckv;
    float* sk_kpe  = sk_ckv  + head_dim_ckv;

    int dim_ckv_vec = head_dim_ckv / 4;
    int tail_ckv = head_dim_ckv & 3;
    int dim_kpe_vec = head_dim_kpe / 4;
    int tail_kpe = head_dim_kpe & 3;

    // Load queries into shared memory (4-wide)
    for (int i = tid; i < dim_ckv_vec; i += 32) {
        float4 v = ld_bfloat164(q_nope_ptr, i * 4);
        sq_nope[i * 4]     = v.x;
        sq_nope[i * 4 + 1] = v.y;
        sq_nope[i * 4 + 2] = v.z;
        sq_nope[i * 4 + 3] = v.w;
    }
    if (tid == 0 && tail_ckv) {
        int base = head_dim_ckv - tail_ckv;
        #pragma unroll
        for (int j = 0; j < tail_ckv; ++j) sq_nope[base + j] = static_cast<float>(q_nope_ptr[base + j]);
    }
    for (int i = tid; i < dim_kpe_vec; i += 32) {
        float4 v = ld_bfloat164(q_pe_ptr, i * 4);
        sq_pe[i * 4]     = v.x;
        sq_pe[i * 4 + 1] = v.y;
        sq_pe[i * 4 + 2] = v.z;
        sq_pe[i * 4 + 3] = v.w;
    }
    if (tid == 0 && tail_kpe) {
        int base = head_dim_kpe - tail_kpe;
        #pragma unroll
        for (int j = 0; j < tail_kpe; ++j) sq_pe[base + j] = static_cast<float>(q_pe_ptr[base + j]);
    }

    // Initialize accumulator
    for (int i = tid; i < head_dim_ckv; i += 32) {
        sacc[i] = 0.0f;
    }
    // No explicit sync needed: whole block is one warp and all threads participate uniformly

    float max_val = -FLT_MAX;
    float sum_exp = 0.0f;

    const int* indices_ptr = sparse_indices + b_idx * topk;

    for (int k = 0; k < topk; ++k) {
        int sparse_idx = indices_ptr[k];
        bool valid = (sparse_idx >= 0);

        int page_idx = 0, page_offset = 0;
        if (valid) {
            page_idx = sparse_idx / page_size;
            page_offset = sparse_idx % page_size;
            if (page_idx >= num_pages) valid = false;
        }

        // Load key into shared memory (cache for dot product + acc update)
        if (valid) {
            const at::BFloat16* k_ckv_ptr = ckv_cache + (page_idx * page_size + page_offset) * head_dim_ckv;
            const at::BFloat16* k_kpe_ptr = kpe_cache + (page_idx * page_size + page_offset) * head_dim_kpe;
            for (int i = tid; i < dim_ckv_vec; i += 32) {
                float4 v = ld_bfloat164(k_ckv_ptr, i * 4);
                sk_ckv[i * 4]     = v.x;
                sk_ckv[i * 4 + 1] = v.y;
                sk_ckv[i * 4 + 2] = v.z;
                sk_ckv[i * 4 + 3] = v.w;
            }
            if (tid == 0 && tail_ckv) {
                int base = head_dim_ckv - tail_ckv;
                #pragma unroll
                for (int j = 0; j < tail_ckv; ++j) sk_ckv[base + j] = static_cast<float>(k_ckv_ptr[base + j]);
            }
            for (int i = tid; i < dim_kpe_vec; i += 32) {
                float4 v = ld_bfloat164(k_kpe_ptr, i * 4);
                sk_kpe[i * 4]     = v.x;
                sk_kpe[i * 4 + 1] = v.y;
                sk_kpe[i * 4 + 2] = v.z;
                sk_kpe[i * 4 + 3] = v.w;
            }
            if (tid == 0 && tail_kpe) {
                int base = head_dim_kpe - tail_kpe;
                #pragma unroll
                for (int j = 0; j < tail_kpe; ++j) sk_kpe[base + j] = static_cast<float>(k_kpe_ptr[base + j]);
            }
        } else {
            for (int i = tid; i < head_dim_ckv; i += 32) sk_ckv[i] = 0.0f;
            for (int i = tid; i < head_dim_kpe; i += 32) sk_kpe[i] = 0.0f;
        }
        // No __syncthreads(): single warp, implicit lockstep after loops

        // Dot products using cached key
        float dot_ckv = 0.0f;
        float dot_kpe = 0.0f;
        for (int i = tid; i < dim_ckv_vec; i += 32) {
            float4 kvec = make_float4(sk_ckv[i * 4], sk_ckv[i * 4 + 1], sk_ckv[i * 4 + 2], sk_ckv[i * 4 + 3]);
            float q0 = sq_nope[i * 4];
            float q1 = sq_nope[i * 4 + 1];
            float q2 = sq_nope[i * 4 + 2];
            float q3 = sq_nope[i * 4 + 3];
            dot_ckv += q0 * kvec.x + q1 * kvec.y + q2 * kvec.z + q3 * kvec.w;
        }
        if (tid == 0 && tail_ckv) {
            int base = head_dim_ckv - tail_ckv;
            #pragma unroll
            for (int j = 0; j < tail_ckv; ++j) dot_ckv += sq_nope[base + j] * sk_ckv[base + j];
        }
        for (int i = tid; i < dim_kpe_vec; i += 32) {
            float4 kvec = make_float4(sk_kpe[i * 4], sk_kpe[i * 4 + 1], sk_kpe[i * 4 + 2], sk_kpe[i * 4 + 3]);
            float q0 = sq_pe[i * 4];
            float q1 = sq_pe[i * 4 + 1];
            float q2 = sq_pe[i * 4 + 2];
            float q3 = sq_pe[i * 4 + 3];
            dot_kpe += q0 * kvec.x + q1 * kvec.y + q2 * kvec.z + q3 * kvec.w;
        }
        if (tid == 0 && tail_kpe) {
            int base = head_dim_kpe - tail_kpe;
            #pragma unroll
            for (int j = 0; j < tail_kpe; ++j) dot_kpe += sq_pe[base + j] * sk_kpe[base + j];
        }

        dot_ckv = warp_reduce_sum(dot_ckv);
        dot_kpe = warp_reduce_sum(dot_kpe);
        float logit = (dot_ckv + dot_kpe) * sm_scale;
        if (!valid) logit = -FLT_MAX;

        // Online softmax update (lane 0 computes, shuffle broadcast)
        float rescale, weight;
        if (tid == 0) {
            float new_max = fmaxf(max_val, logit);
            rescale = expf(max_val - new_max);
            weight  = valid ? expf(logit - new_max) : 0.0f;
            sum_exp = sum_exp * rescale + weight;
            max_val = new_max;
        }
        rescale = __shfl_sync(0xffffffff, rescale, 0);
        weight  = __shfl_sync(0xffffffff, weight,  0);

        // Update accumulator using cached key
        if (valid) {
            for (int i = tid; i < dim_ckv_vec; i += 32) {
                int i0 = i * 4;
                sacc[i0]     = sacc[i0]     * rescale + weight * sk_ckv[i0];
                sacc[i0 + 1] = sacc[i0 + 1] * rescale + weight * sk_ckv[i0 + 1];
                sacc[i0 + 2] = sacc[i0 + 2] * rescale + weight * sk_ckv[i0 + 2];
                sacc[i0 + 3] = sacc[i0 + 3] * rescale + weight * sk_ckv[i0 + 3];
            }
            if (tid == 0 && tail_ckv) {
                int base = head_dim_ckv - tail_ckv;
                #pragma unroll
                for (int j = 0; j < tail_ckv; ++j) {
                    sacc[base + j] = sacc[base + j] * rescale + weight * sk_ckv[base + j];
                }
            }
        } else {
            for (int i = tid; i < head_dim_ckv; i += 32) {
                sacc[i] = sacc[i] * rescale;
            }
        }
    }

    float final_sum_exp = __shfl_sync(0xffffffff, sum_exp, 0);

    // Write output
    at::BFloat16* out_ptr = output + (b_idx * num_heads + h_idx) * head_dim_ckv;
    if (final_sum_exp > 0.0f) {
        float inv_sum = 1.0f / final_sum_exp;
        for (int i = tid; i < dim_ckv_vec; i += 32) {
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
            for (int j = 0; j < tail_ckv; ++j) out_ptr[base + j] = static_cast<at::BFloat16>(sacc[base + j] * inv_sum);
        }
    } else {
        for (int i = tid; i < dim_ckv_vec; i += 32) {
            int i0 = i * 4;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            st_bfloat164(out_ptr, i0, v);
        }
        if (tid == 0 && tail_ckv) {
            int base = head_dim_ckv - tail_ckv;
            #pragma unroll
            for (int j = 0; j < tail_ckv; ++j) out_ptr[base + j] = static_cast<at::BFloat16>(0.0f);
        }
    }

    if (tid == 0) {
        const float ln2 = 0.6931471805599453f;
        float lse_val = (sum_exp > 0.0f) ? (max_val + logf(sum_exp)) / ln2 : -INFINITY;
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
    dim3 block(32);

    int smem_size = (head_dim_ckv * 3 + head_dim_kpe * 2) * sizeof(float);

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
    m.def("kernel", &kernel, "DSA Sparse Attention CUDA kernel v3 (single-warp block + key cache)");
}
