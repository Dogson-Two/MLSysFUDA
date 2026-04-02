#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>
#include <float.h>

// Simple block-wide reduction sum using warp shuffle
__device__ float block_reduce_sum(float val) {
    __shared__ float sdata[32];
    int tid = threadIdx.x;
    int warpId = tid / 32;
    int laneId = tid % 32;
    int numWarps = (blockDim.x + 31) / 32;

    // Warp-level reduction
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }

    if (laneId == 0) {
        sdata[warpId] = val;
    }
    __syncthreads();

    // Final reduction by warp 0
    if (tid < 32) {
        val = (tid < numWarps) ? sdata[tid] : 0.0f;
        for (int offset = 16; offset > 0; offset /= 2) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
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
    const at::BFloat16* q_pe_ptr = q_pe + (b_idx * num_heads + h_idx) * head_dim_kpe;

    // Shared memory layout: q_nope + q_pe + k_ckv + k_kpe + acc
    extern __shared__ char smem[];
    float* sq_nope = (float*)smem;
    float* sq_pe = sq_nope + head_dim_ckv;
    float* sk_ckv = sq_pe + head_dim_kpe;
    float* sk_kpe = sk_ckv + head_dim_ckv;
    float* sacc = sk_kpe + head_dim_kpe;

    // Load queries into shared memory
    for (int i = tid; i < head_dim_ckv; i += blockDim.x) {
        sq_nope[i] = static_cast<float>(q_nope_ptr[i]);
    }
    for (int i = tid; i < head_dim_kpe; i += blockDim.x) {
        sq_pe[i] = static_cast<float>(q_pe_ptr[i]);
    }
    // Initialize accumulator
    for (int i = tid; i < head_dim_ckv; i += blockDim.x) {
        sacc[i] = 0.0f;
    }
    __syncthreads();

    float max_val = -FLT_MAX;
    float sum_exp = 0.0f;

    const int* indices_ptr = sparse_indices + b_idx * topk;

    for (int k = 0; k < topk; k++) {
        int sparse_idx = indices_ptr[k];
        bool valid = (sparse_idx >= 0);

        int page_idx = 0, page_offset = 0;
        if (valid) {
            page_idx = sparse_idx / page_size;
            page_offset = sparse_idx % page_size;
            if (page_idx >= num_pages) valid = false;
        }

        // Load key vectors into shared memory
        if (valid) {
            const at::BFloat16* k_ckv_ptr = ckv_cache + (page_idx * page_size + page_offset) * head_dim_ckv;
            const at::BFloat16* k_kpe_ptr = kpe_cache + (page_idx * page_size + page_offset) * head_dim_kpe;
            for (int i = tid; i < head_dim_ckv; i += blockDim.x) {
                sk_ckv[i] = static_cast<float>(k_ckv_ptr[i]);
            }
            for (int i = tid; i < head_dim_kpe; i += blockDim.x) {
                sk_kpe[i] = static_cast<float>(k_kpe_ptr[i]);
            }
        } else {
            for (int i = tid; i < head_dim_ckv; i += blockDim.x) {
                sk_ckv[i] = 0.0f;
            }
            for (int i = tid; i < head_dim_kpe; i += blockDim.x) {
                sk_kpe[i] = 0.0f;
            }
        }
        __syncthreads();

        // Compute dot products
        float dot_ckv = 0.0f;
        for (int i = tid; i < head_dim_ckv; i += blockDim.x) {
            dot_ckv += sq_nope[i] * sk_ckv[i];
        }
        float dot_kpe = 0.0f;
        for (int i = tid; i < head_dim_kpe; i += blockDim.x) {
            dot_kpe += sq_pe[i] * sk_kpe[i];
        }

        dot_ckv = block_reduce_sum(dot_ckv);
        dot_kpe = block_reduce_sum(dot_kpe);

        float logit = (dot_ckv + dot_kpe) * sm_scale;
        if (!valid) logit = -FLT_MAX;

        // Online softmax update (only thread 0 computes, then broadcast via shared memory)
        __shared__ float s_max, s_rescale, s_weight, s_sum_exp;
        if (tid == 0) {
            float new_max = fmaxf(max_val, logit);
            s_rescale = expf(max_val - new_max);
            s_weight = valid ? expf(logit - new_max) : 0.0f;
            s_sum_exp = sum_exp * s_rescale + s_weight;
            s_max = new_max;
            max_val = new_max;
            sum_exp = s_sum_exp;
        }
        __syncthreads();

        float rescale = s_rescale;
        float weight = s_weight;

        // Update accumulator
        for (int i = tid; i < head_dim_ckv; i += blockDim.x) {
            sacc[i] = sacc[i] * rescale + weight * sk_ckv[i];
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

    // Write output
    at::BFloat16* out_ptr = output + (b_idx * num_heads + h_idx) * head_dim_ckv;
    if (final_sum_exp > 0) {
        for (int i = tid; i < head_dim_ckv; i += blockDim.x) {
            out_ptr[i] = static_cast<at::BFloat16>(sacc[i] / final_sum_exp);
        }
    } else {
        for (int i = tid; i < head_dim_ckv; i += blockDim.x) {
            out_ptr[i] = static_cast<at::BFloat16>(0.0f);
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
    // Ensure tensors are contiguous and on CUDA
    q_nope = q_nope.contiguous();
    q_pe = q_pe.contiguous();
    ckv_cache = ckv_cache.contiguous();
    kpe_cache = kpe_cache.contiguous();
    sparse_indices = sparse_indices.contiguous();
    output = output.contiguous();
    lse = lse.contiguous();

    int num_tokens = q_nope.size(0);
    int num_heads = q_nope.size(1);
    int head_dim_ckv = q_nope.size(2);
    int head_dim_kpe = q_pe.size(2);
    int num_pages = ckv_cache.size(0);
    int page_size = ckv_cache.size(1);
    int topk = sparse_indices.size(1);

    const at::BFloat16* q_nope_ptr = q_nope.data_ptr<at::BFloat16>();
    const at::BFloat16* q_pe_ptr = q_pe.data_ptr<at::BFloat16>();
    const at::BFloat16* ckv_ptr = ckv_cache.data_ptr<at::BFloat16>();
    const at::BFloat16* kpe_ptr = kpe_cache.data_ptr<at::BFloat16>();
    at::BFloat16* out_ptr = output.data_ptr<at::BFloat16>();
    float* lse_ptr = lse.data_ptr<float>();

    // Handle sparse_indices dtype (int32 or int64)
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

    int smem_size = (head_dim_ckv * 3 + head_dim_kpe * 2) * sizeof(float);

    dsa_sparse_attention_kernel<<<grid, block, smem_size>>>(
        q_nope_ptr, q_pe_ptr, ckv_ptr, kpe_ptr, indices_ptr,
        static_cast<float>(sm_scale), out_ptr, lse_ptr,
        num_tokens, num_heads, head_dim_ckv, head_dim_kpe,
        num_pages, page_size, topk
    );
    
    // Check for CUDA errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        TORCH_CHECK(false, "CUDA kernel failed: ", cudaGetErrorString(err));
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("kernel", &kernel, "DSA Sparse Attention CUDA kernel");
}
