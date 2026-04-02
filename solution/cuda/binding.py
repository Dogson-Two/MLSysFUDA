"""
PyTorch CUDA Extension Bindings for DSA Sparse Attention.

Uses torch.utils.cpp_extension to compile the CUDA kernel at runtime.
The entry point function matches the `entry_point` setting in config.toml.
"""

import torch
import os

# Get the directory of this file
CUDA_DIR = os.path.dirname(os.path.abspath(__file__))

_kernel_module = None

def _get_kernel():
    global _kernel_module
    if _kernel_module is None:
        from torch.utils.cpp_extension import load as load_cuda
        _kernel_module = load_cuda(
            name="dsa_sparse_attention",
            sources=[os.path.join(CUDA_DIR, "kernel.cu")],
            extra_cuda_cflags=["-gencode=arch=compute_100,code=sm_100",
                               "-O3", "--use_fast_math",
                               "-DFLASHINFER_BF16"],
            verbose=False,
        )
    return _kernel_module


def kernel(
    q_nope,       # [num_tokens, num_heads, head_dim_ckv], bfloat16
    q_pe,         # [num_tokens, num_heads, head_dim_kpe], bfloat16
    ckv_cache,    # [num_pages, page_size, head_dim_ckv], bfloat16
    kpe_cache,    # [num_pages, page_size, head_dim_kpe], bfloat16
    sparse_indices,  # [num_tokens, topk], int32
    sm_scale,     # float
    output,       # [num_tokens, num_heads, head_dim_ckv], bfloat16 (pre-allocated)
    lse,          # [num_tokens, num_heads], float32 (pre-allocated)
):
    """
    DSA Sparse Attention kernel (Destination-Passing Style).
    Matches the interface of the Triton kernel.
    """
    # Ensure tensors are contiguous and on CUDA
    q_nope = q_nope.contiguous()
    q_pe = q_pe.contiguous()
    ckv_cache = ckv_cache.contiguous()
    kpe_cache = kpe_cache.contiguous()
    sparse_indices = sparse_indices.contiguous()
    output = output.contiguous()
    lse = lse.contiguous()
    
    # Handle sparse_indices dtype (int32 or int64)
    if sparse_indices.dtype != torch.int32:
        sparse_indices = sparse_indices.to(torch.int32)
    
    # Get the compiled module and call kernel
    mod = _get_kernel()
    mod.kernel(
        q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices,
        float(sm_scale), output, lse
    )
