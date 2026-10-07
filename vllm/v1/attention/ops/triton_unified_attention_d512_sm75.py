# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM75-specific prefill attention kernel for head_size 512 (Gemma4 global layers).

Not upstream vLLM behavior. The generic ``kernel_unified_attention`` holds whole
Q/K/V tiles of ``HEAD_SIZE_PADDED`` columns in shared memory; at head_size 512
that exceeds the 64 KB Turing limit as soon as BLOCK_M > 16, which forces
2 query tokens per program (8 q heads / KV head) and makes each program
re-stream the whole KV prefix. This kernel splits the head dimension into four
128-wide chunks (QK^T accumulates over chunks, PV keeps four accumulators), so
shared-memory use is small and BLOCK_M / TILE_SIZE can be larger.

Scope (the caller falls back to the generic kernel otherwise): 2D prefill path,
unquantized KV cache, causal, no sliding window, no sinks / alibi / qq_bias /
softcap / mm_prefix / chunked attention.
"""

from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.triton_attention_helpers import (
    resolve_seq_and_query_len,
    softmax_step,
)

DC = 128  # head-dim chunk; HEAD_SIZE == 4 * DC


@triton.jit
def kernel_unified_attention_d512_sm75(
    output_ptr,
    query_ptr,
    key_cache_ptr,
    value_cache_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    query_start_len_ptr,
    scale,
    num_query_heads: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    block_table_stride: tl.int64,
    query_stride_0: tl.int64,
    query_stride_1: tl.int64,
    output_stride_0: tl.int64,
    output_stride_1: tl.int64,
    stride_k_cache_0: tl.int64,
    stride_k_cache_1: tl.int64,
    stride_k_cache_2: tl.int64,
    stride_v_cache_0: tl.int64,
    stride_v_cache_1: tl.int64,
    stride_v_cache_2: tl.int64,
    num_seqs: tl.int32,
    BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    DC: tl.constexpr,
):
    q_block_global_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)

    (
        seq_idx,
        q_block_local_idx,
        cur_batch_in_all_start_index,
        cur_batch_query_len,
        seq_len,
    ) = resolve_seq_and_query_len(
        query_start_len_ptr, seq_lens_ptr, q_block_global_idx, num_seqs, BLOCK_Q
    )

    if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
        return

    offs_m = tl.arange(0, BLOCK_M)
    offs_c = tl.arange(0, DC)
    offs_t = tl.arange(0, TILE_SIZE)
    query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv
    query_offset_0 = cur_batch_in_all_start_index + query_pos
    query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
    q_mask = (query_pos < cur_batch_query_len)[:, None] & (
        query_offset_1 < num_query_heads
    )[:, None]

    q_ptrs = (
        query_ptr
        + query_offset_0[:, None] * query_stride_0
        + query_offset_1[:, None] * query_stride_1
        + offs_c[None, :]
    )

    block_table_offset = seq_idx * block_table_stride
    context_len = seq_len - cur_batch_query_len

    M = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    L = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_M, DC], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_M, DC], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_M, DC], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_M, DC], dtype=tl.float32)

    # Causal: last visible kv position for this block is its last query's.
    max_seq_prefix_len = tl.minimum(
        context_len + (q_block_local_idx + 1) * BLOCK_Q, seq_len
    )
    num_tiles = (max_seq_prefix_len + TILE_SIZE - 1) // TILE_SIZE
    query_abs_pos = context_len + query_pos[:, None]

    for j in range(0, num_tiles):
        seq_offset = j * TILE_SIZE + offs_t
        tile_mask = seq_offset < max_seq_prefix_len
        physical_block_idx = tl.load(
            block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE
        ).to(tl.int64)
        slot = seq_offset % BLOCK_SIZE
        k_base = (
            key_cache_ptr
            + physical_block_idx[None, :] * stride_k_cache_0
            + kv_head_idx * stride_k_cache_2
            + slot[None, :] * stride_k_cache_1
            + offs_c[:, None]
        )
        v_base = (
            value_cache_ptr
            + physical_block_idx[:, None] * stride_v_cache_0
            + kv_head_idx * stride_v_cache_2
            + slot[:, None] * stride_v_cache_1
            + offs_c[None, :]
        )
        kmask = tile_mask[None, :]
        vmask = tile_mask[:, None]

        S = tl.dot(tl.load(q_ptrs, mask=q_mask, other=0.0), tl.load(k_base, mask=kmask, other=0.0))
        S = tl.dot(tl.load(q_ptrs + DC, mask=q_mask, other=0.0), tl.load(k_base + DC, mask=kmask, other=0.0), S)
        S = tl.dot(tl.load(q_ptrs + 2 * DC, mask=q_mask, other=0.0), tl.load(k_base + 2 * DC, mask=kmask, other=0.0), S)
        S = tl.dot(tl.load(q_ptrs + 3 * DC, mask=q_mask, other=0.0), tl.load(k_base + 3 * DC, mask=kmask, other=0.0), S)
        S = S * scale

        seq_mask = seq_offset[None, :] <= query_abs_pos
        S = tl.where(q_mask & seq_mask & tile_mask[None, :], S, float("-inf"))

        M, L, P, alpha = softmax_step(S, M, L)
        P16 = P.to(tl.float16)
        acc0 = acc0 * alpha[:, None]
        acc1 = acc1 * alpha[:, None]
        acc2 = acc2 * alpha[:, None]
        acc3 = acc3 * alpha[:, None]
        acc0 = tl.dot(P16, tl.load(v_base, mask=vmask, other=0.0), acc0)
        acc1 = tl.dot(P16, tl.load(v_base + DC, mask=vmask, other=0.0), acc1)
        acc2 = tl.dot(P16, tl.load(v_base + 2 * DC, mask=vmask, other=0.0), acc2)
        acc3 = tl.dot(P16, tl.load(v_base + 3 * DC, mask=vmask, other=0.0), acc3)

    inv_l = 1.0 / L
    o_ptrs = (
        output_ptr
        + query_offset_0[:, None] * output_stride_0
        + query_offset_1[:, None] * output_stride_1
        + offs_c[None, :]
    )
    tl.store(o_ptrs, (acc0 * inv_l[:, None]).to(output_ptr.dtype.element_ty), mask=q_mask)
    tl.store(o_ptrs + DC, (acc1 * inv_l[:, None]).to(output_ptr.dtype.element_ty), mask=q_mask)
    tl.store(o_ptrs + 2 * DC, (acc2 * inv_l[:, None]).to(output_ptr.dtype.element_ty), mask=q_mask)
    tl.store(o_ptrs + 3 * DC, (acc3 * inv_l[:, None]).to(output_ptr.dtype.element_ty), mask=q_mask)


def unified_attention_d512_sm75(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    seqused_k,
    block_table,
    softmax_scale,
    block_m,
    tile_size,
    num_warps,
    num_stages,
):
    block_size = v.shape[1]
    num_seqs = len(seqused_k)
    num_query_heads = q.shape[1]
    num_kv_heads = k.shape[2]
    num_queries_per_kv = num_query_heads // num_kv_heads
    block_q = block_m // num_queries_per_kv
    total_num_q_blocks = q.shape[0] // block_q + num_seqs
    kernel_unified_attention_d512_sm75[(total_num_q_blocks, num_kv_heads)](
        output_ptr=out,
        query_ptr=q,
        key_cache_ptr=k,
        value_cache_ptr=v,
        block_tables_ptr=block_table,
        seq_lens_ptr=seqused_k,
        query_start_len_ptr=cu_seqlens_q,
        scale=softmax_scale,
        num_query_heads=num_query_heads,
        num_queries_per_kv=num_queries_per_kv,
        block_table_stride=block_table.stride(0),
        query_stride_0=q.stride(0),
        query_stride_1=q.stride(1),
        output_stride_0=out.stride(0),
        output_stride_1=out.stride(1),
        stride_k_cache_0=k.stride(0),
        stride_k_cache_1=k.stride(1),
        stride_k_cache_2=k.stride(2),
        stride_v_cache_0=v.stride(0),
        stride_v_cache_1=v.stride(1),
        stride_v_cache_2=v.stride(2),
        num_seqs=num_seqs,
        BLOCK_SIZE=block_size,
        TILE_SIZE=tile_size,
        BLOCK_Q=block_q,
        BLOCK_M=block_m,
        DC=DC,
        num_warps=num_warps,
        num_stages=num_stages,
    )
