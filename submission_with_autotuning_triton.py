#!POPCORN leaderboard amd-mxfp4-mm
#!POPCORN gpu MI355X
import torch
import triton
import triton.language as tl
from task import input_t, output_t

@triton.jit
def inline_quantize_mxfp4_optimized(x, BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_K: tl.constexpr):
    x_reshaped = tl.reshape(x, [BLOCK_SIZE_M, BLOCK_SIZE_K // 32, 32])

    x_abs = tl.abs(x_reshaped)
    amax = tl.max(x_abs, axis=2)
    
    x_u32 = x_reshaped.to(tl.uint32, bitcast=True)
    sign = x_u32 & 0x80000000

    amax_bits = amax.to(tl.uint32, bitcast=True)
    amax_rounded = ((amax_bits + 0x200000) & 0xFF800000)
    exp_biased = (amax_rounded >> 23).to(tl.int32)
    scale_unbiased = tl.minimum(tl.maximum(exp_biased - 129, -127), 127)
    quant_scale_bits = ((127 - scale_unbiased).to(tl.uint32) << 23)
    quant_scale = quant_scale_bits.to(tl.float32, bitcast=True)

    qx_abs = x_abs * tl.expand_dims(quant_scale, 2)

    denorm_val = ((qx_abs + 4194304.0).to(tl.int32, bitcast=True) - 0x4A800000)
    norm_bits = qx_abs.to(tl.int32, bitcast=True)
    mant_lsb = (norm_bits >> 22) & 1
    norm_val = ((norm_bits - 1054867457 + mant_lsb) >> 22)

    e2m1 = tl.where(qx_abs < 1.0, denorm_val, norm_val)
    e2m1 = tl.where(qx_abs >= 6.0, 7, e2m1)
    
    e2m1_packed = ((sign >> 28).to(tl.int32) | e2m1).to(tl.uint8)
    e2m1_pairs = tl.reshape(e2m1_packed, [BLOCK_SIZE_M, BLOCK_SIZE_K // 2, 2])
    evens, odds = tl.split(e2m1_pairs)
    x_fp4 = evens | (odds << 4)

    bs_e8m0 = (scale_unbiased + 127).to(tl.uint8)
    return x_fp4, bs_e8m0

def get_autotune_configs():
    """Combined: sub18 (BLOCK_M=8 for small M) + sub17 (BLOCK_M=32 for K=512, M=32)"""
    # BLOCK_M=8 priority configs for K=512 small M shapes (from sub18)
    small_m_configs = [
        (8, 256, 512, 4, 1, 1),
        (8, 256, 256, 4, 2, 2),
        (8, 128, 512, 4, 1, 1),
        (8, 128, 256, 4, 2, 2),
        (8, 64, 512, 4, 1, 1),
        (8, 64, 256, 4, 2, 2),
    ]

    # BLOCK_M=32 priority configs for K=512 shapes (from sub17)
    bm32_configs = [
        (32, 256, 512, 8, 1, 1),
        (32, 128, 512, 4, 1, 1),
        (32, 256, 256, 8, 2, 2),
        (32, 128, 256, 4, 2, 2),
        (32, 64, 256, 4, 2, 2),
    ]

    # BLOCK_M=16 for medium shapes (from sub18)
    medium_configs = [
        (16, 256, 512, 8, 1, 1),
        (16, 128, 512, 4, 1, 1),
        (16, 256, 256, 8, 2, 2),
        (16, 128, 256, 4, 2, 2),
        (16, 64, 256, 4, 2, 2),
        (16, 32, 256, 4, 2, 2),
    ]

    # Large K/M configs (from sub18)
    large_configs = [
        (16, 64, 256, 4, 3, 2),
        (16, 128, 256, 4, 3, 2),
        (16, 256, 256, 8, 2, 2),
        (32, 128, 256, 4, 2, 2),
        (32, 64, 256, 4, 2, 2),
    ]

    all_priority = small_m_configs + bm32_configs + medium_configs + large_configs
    configs = []
    for bm, bn, bk, warps, stages, loop_stage in all_priority:
        configs.append(
            triton.Config(
                {'BLOCK_M': bm, 'BLOCK_N': bn, 'BLOCK_K': bk, 'GROUP_M': 8, 'LOOP_STAGES': loop_stage},
                num_stages=stages,
                num_warps=warps
            )
        )

    # Focused broader search over all key block sizes
    for bm in [16, 32]:
        for bn in [64, 128, 256]:
            for bk in [256, 512]:
                for warps in [4, 8]:
                    for stages in [1, 2]:
                        for loop_stage in [1, 2, 3]:
                            if (bm, bn, bk, warps, stages, loop_stage) in all_priority:
                                continue
                            if (bm * bk + bn * bk) * stages > 512 * 1024:
                                continue
                            if bk == 512 and stages > 1:
                                continue
                            if bm == 8 and warps == 8:
                                continue
                            if bm * bn <= 64 * 64 and warps == 8:
                                continue
                            if bm * bn >= 128 * 256 and warps == 4:
                                continue
                            configs.append(
                                triton.Config(
                                    {'BLOCK_M': bm, 'BLOCK_N': bn, 'BLOCK_K': bk, 'GROUP_M': 8, 'LOOP_STAGES': loop_stage},
                                    num_stages=stages,
                                    num_warps=warps
                                )
                            )
    return configs

def get_quantize_configs():
    return [
        # Small tile, standard warps
        triton.Config({'BLOCK_M': 16, 'BLOCK_K': 64}, num_warps=4),
        triton.Config({'BLOCK_M': 32, 'BLOCK_K': 64}, num_warps=4),
        triton.Config({'BLOCK_M': 64, 'BLOCK_K': 64}, num_warps=4),
        
        # Medium tile, sweet spot for K-dimension vectorization
        triton.Config({'BLOCK_M': 16, 'BLOCK_K': 128}, num_warps=4),
        triton.Config({'BLOCK_M': 32, 'BLOCK_K': 128}, num_warps=4),
        triton.Config({'BLOCK_M': 64, 'BLOCK_K': 128}, num_warps=8),
        
        # Large K-tile to maximize sequential memory throughput 
        triton.Config({'BLOCK_M': 16, 'BLOCK_K': 256}, num_warps=8),
        triton.Config({'BLOCK_M': 32, 'BLOCK_K': 256}, num_warps=8),
    ]

@triton.autotune(
    configs=get_quantize_configs(),
    key=['M', 'K'],
)
@triton.jit
def quantize_a_kernel(
    A_ptr, A_q_ptr, A_scale_ptr,
    M, K,
    stride_am, stride_ak,
    stride_aqm, stride_aqk,
    stride_asm, stride_ask,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    # Load A
    a_ptrs = A_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
    a = tl.load(a_ptrs, mask=mask, other=0.0)

    # Re-use your highly optimized inline function
    a_q, a_scale = inline_quantize_mxfp4_optimized(a.to(tl.float32), BLOCK_M, BLOCK_K)

    # Store A_q (packed to 4-bit, so K dimension is halved)
    offs_k_q = pid_k * (BLOCK_K // 2) + tl.arange(0, BLOCK_K // 2)
    a_q_ptrs = A_q_ptr + (offs_m[:, None] * stride_aqm + offs_k_q[None, :] * stride_aqk)
    q_mask = (offs_m[:, None] < M) & (offs_k_q[None, :] < K // 2)
    tl.store(a_q_ptrs, a_q, mask=q_mask)

    # Store A_scale (1 scale per 32 elements)
    offs_k_s = pid_k * (BLOCK_K // 32) + tl.arange(0, BLOCK_K // 32)
    a_scale_ptrs = A_scale_ptr + (offs_m[:, None] * stride_asm + offs_k_s[None, :] * stride_ask)
    s_mask = (offs_m[:, None] < M) & (offs_k_s[None, :] < K // 32)
    tl.store(a_scale_ptrs, a_scale, mask=s_mask)

@triton.autotune(
    configs=get_autotune_configs(),
    key=['M', 'N', 'K'],
)
@triton.heuristics({
    'EVEN_M': lambda args: args['M'] % args['BLOCK_M'] == 0,
    'EVEN_N': lambda args: args['N'] % args['BLOCK_N'] == 0,
    'EVEN_K': lambda args: args['K'] % args['BLOCK_K'] == 0,
    'USE_SHUFFLED_B': lambda args: (args['M'] == 64 and args['N'] == 7168 and args['K'] == 2048) or args['M'] == 256,
    'EVICT_B_FIRST': lambda args: args['K'] >= 1536,
    'USE_CG_C': lambda args: args['M'] * args['N'] > 128 * 128,
    'K_IS_BLOCK_K': lambda args: args['K'] == args['BLOCK_K'],
})
@triton.jit
def fused_mxfp4_dot_scaled_kernel(
    A_ptr, A_q_ptr, A_scale_ptr, B_ptr, B_scale_ptr, C_ptr, Workspace_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_aqm, stride_aqk,
    stride_asm, stride_ask,
    stride_bn, stride_bk,
    stride_bsn, stride_bsk,
    stride_cm, stride_cn,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr, EVEN_N: tl.constexpr, EVEN_K: tl.constexpr, LOOP_STAGES: tl.constexpr,
    USE_SHUFFLED_B: tl.constexpr, EVICT_B_FIRST: tl.constexpr, USE_CG_C: tl.constexpr, K_IS_BLOCK_K: tl.constexpr,
    UNFUSED_A: tl.constexpr
):
    pid = tl.program_id(axis=0)
    pid_k = tl.program_id(axis=1)

    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    # Row-major for small K, grouped for larger K
    if K == 512:
        pid_m = pid % num_pid_m
        pid_n = pid // num_pid_m
    else:
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)

    if USE_SHUFFLED_B:
        offs_bn_shuf = pid_n * (BLOCK_N // 16) + tl.arange(0, BLOCK_N // 16)
        offs_k_shuf = tl.arange(0, (BLOCK_K // 2) * 16)
        b_ptrs = B_ptr + (offs_bn_shuf[:, None] * stride_bn + offs_k_shuf[None, :] * stride_bk)
    else:
        offs_bk_q = tl.arange(0, BLOCK_K // 2)
        b_ptrs = B_ptr + (offs_bk_q[:, None] * stride_bk + offs_n[None, :] * stride_bn)

    offs_bsn = pid_n * (BLOCK_N // 32) + tl.arange(0, BLOCK_N // 32)
    offs_bks = tl.arange(0, (BLOCK_K // 32) * 32)
    b_scale_ptrs = B_scale_ptr + (offs_bsn[:, None] * stride_bsn + offs_bks[None, :] * stride_bsk)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    a_ptrs += pid_k * BLOCK_K * stride_ak
    b_ptrs += pid_k * ((BLOCK_K // 2) * (16 if USE_SHUFFLED_B else 1)) * stride_bk
    b_scale_ptrs += pid_k * BLOCK_K * stride_bsk

    total_k_blocks = tl.cdiv(K, BLOCK_K)
    mask_bn = (pid_n * (BLOCK_N // 16) + tl.arange(0, BLOCK_N // 16)) < (N // 16)
    mask_bsn = (offs_bsn < (N // 32))

    if K_IS_BLOCK_K:
        if EVEN_M:
            a = tl.load(a_ptrs)
        else:
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)

        a_q, a_scale = inline_quantize_mxfp4_optimized(a.to(tl.float32), BLOCK_M, BLOCK_K)

        if USE_SHUFFLED_B:
            if EVEN_N:
                b_raw = tl.load(b_ptrs)
            else:
                b_raw = tl.load(b_ptrs, mask=mask_bn[:, None], other=0)
            b_q = (b_raw.reshape(1, BLOCK_N // 16, BLOCK_K // 64, 2, 16, 16)
                   .permute(0, 1, 4, 2, 3, 5).reshape(BLOCK_N, BLOCK_K // 2).trans(1, 0))
        else:
            if EVEN_N:
                b_q = tl.load(b_ptrs)
            else:
                b_q = tl.load(b_ptrs, mask=mask_n[None, :], other=0)

        if EVEN_N:
            b_scale_raw = tl.load(b_scale_ptrs)
        else:
            b_scale_raw = tl.load(b_scale_ptrs, mask=mask_bsn[:, None], other=0)

        b_scale = (b_scale_raw.reshape(BLOCK_N // 32, BLOCK_K // 256, 4, 16, 2, 2, 1)
                   .permute(0, 5, 3, 1, 4, 2, 6).reshape(BLOCK_N, BLOCK_K // 32))

        acc = tl.dot_scaled(a_q, a_scale, 'e2m1', b_q, b_scale, 'e2m1', acc, fast_math=True)

    else:
        for k_idx in tl.range(pid_k, total_k_blocks, SPLIT_K, LOOP_STAGES):
            if UNFUSED_A:
                offs_k_q = (k_idx * BLOCK_K) // 2 + tl.arange(0, BLOCK_K // 2)
                offs_k_s = (k_idx * BLOCK_K) // 32 + tl.arange(0, BLOCK_K // 32)
                
                aq_ptrs = A_q_ptr + (offs_m[:, None] * stride_aqm + offs_k_q[None, :] * stride_aqk)
                ascale_ptrs = A_scale_ptr + (offs_m[:, None] * stride_asm + offs_k_s[None, :] * stride_ask)
                
                a_q = tl.load(aq_ptrs)
                a_scale = tl.load(ascale_ptrs)
            else:
                # Load A
                if EVEN_M and EVEN_K:
                    a = tl.load(a_ptrs, eviction_policy="evict_last")
                elif EVEN_K:
                    a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0, eviction_policy="evict_last")
                else:
                    k_mask = (k_idx * BLOCK_K + offs_k) < K
                    a = tl.load(a_ptrs, mask=(mask_m[:, None] & k_mask[None, :]), other=0.0, eviction_policy="evict_last")

                a_q, a_scale = inline_quantize_mxfp4_optimized(a.to(tl.float32), BLOCK_M, BLOCK_K)

            # Load B
            if USE_SHUFFLED_B:
                if EVICT_B_FIRST:
                    if EVEN_N and EVEN_K:
                        b_raw = tl.load(b_ptrs, eviction_policy="evict_first")
                    elif EVEN_K:
                        b_raw = tl.load(b_ptrs, mask=mask_bn[:, None], other=0, eviction_policy="evict_first")
                    else:
                        b_raw = tl.load(b_ptrs, mask=mask_bn[:, None], other=0, eviction_policy="evict_first")
                else:
                    if EVEN_N and EVEN_K:
                        b_raw = tl.load(b_ptrs)
                    elif EVEN_K:
                        b_raw = tl.load(b_ptrs, mask=mask_bn[:, None], other=0)
                    else:
                        b_raw = tl.load(b_ptrs, mask=mask_bn[:, None], other=0)
                b_q = (b_raw.reshape(1, BLOCK_N // 16, BLOCK_K // 64, 2, 16, 16)
                    .permute(0, 1, 4, 2, 3, 5).reshape(BLOCK_N, BLOCK_K // 2).trans(1, 0))
            else:
                if EVICT_B_FIRST:
                    if EVEN_N and EVEN_K:
                        b_q = tl.load(b_ptrs, eviction_policy="evict_first")
                    elif EVEN_K:
                        b_q = tl.load(b_ptrs, mask=mask_n[None, :], other=0, eviction_policy="evict_first")
                    else:
                        bk_offs = (k_idx * BLOCK_K) // 2 + tl.arange(0, BLOCK_K // 2)
                        b_q = tl.load(b_ptrs, mask=(mask_n[None, :] & (bk_offs[:, None] < K // 2)), other=0, eviction_policy="evict_first")
                else:
                    if EVEN_N and EVEN_K:
                        b_q = tl.load(b_ptrs)
                    elif EVEN_K:
                        b_q = tl.load(b_ptrs, mask=mask_n[None, :], other=0)
                    else:
                        bk_offs = (k_idx * BLOCK_K) // 2 + tl.arange(0, BLOCK_K // 2)
                        b_q = tl.load(b_ptrs, mask=(mask_n[None, :] & (bk_offs[:, None] < K // 2)), other=0)

            # Load B scales
            if EVICT_B_FIRST:
                if EVEN_N and EVEN_K:
                    b_scale_raw = tl.load(b_scale_ptrs, eviction_policy="evict_first")
                else:
                    b_scale_raw = tl.load(b_scale_ptrs, mask=mask_bsn[:, None], other=0, eviction_policy="evict_first")
            else:
                if EVEN_N and EVEN_K:
                    b_scale_raw = tl.load(b_scale_ptrs)
                else:
                    b_scale_raw = tl.load(b_scale_ptrs, mask=mask_bsn[:, None], other=0)

            b_scale = (b_scale_raw.reshape(BLOCK_N // 32, BLOCK_K // 256, 4, 16, 2, 2, 1)
                    .permute(0, 5, 3, 1, 4, 2, 6).reshape(BLOCK_N, BLOCK_K // 32))

            acc = tl.dot_scaled(a_q, a_scale, 'e2m1', b_q, b_scale, 'e2m1', acc, fast_math=True)

            a_ptrs += SPLIT_K * BLOCK_K * stride_ak
            b_ptrs += SPLIT_K * ((BLOCK_K // 2) * (16 if USE_SHUFFLED_B else 1)) * stride_bk
            b_scale_ptrs += SPLIT_K * BLOCK_K * stride_bsk

    # Store output
    if SPLIT_K == 1:
        c_ptrs = C_ptr + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
        c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, acc.to(tl.bfloat16), mask=c_mask,
                cache_modifier=".cg" if USE_CG_C else "")
    else:
        ws_ptrs = Workspace_ptr + pid_k * (M * N) + offs_m[:, None] * N + offs_n[None, :]
        ws_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(ws_ptrs, acc, mask=ws_mask, cache_modifier=".cg" if USE_CG_C else "")


def get_reduce_configs():
    return [
        triton.Config({'BLOCK_M': 16, 'BLOCK_N': 32}, num_warps=4),
        triton.Config({'BLOCK_M': 16, 'BLOCK_N': 64}, num_warps=4),
        triton.Config({'BLOCK_M': 32, 'BLOCK_N': 64}, num_warps=4),
        triton.Config({'BLOCK_M': 32, 'BLOCK_N': 64}, num_warps=8),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64}, num_warps=8),
    ]

@triton.autotune(configs=get_reduce_configs(), key=['M', 'N'])
@triton.heuristics({'USE_CG_C': lambda args: args['M'] * args['N'] > 128 * 128})
@triton.jit
def reduce_kernel(
    Workspace_ptr, C_ptr, M, N, stride_cm, stride_cn,
    SPLIT_K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, USE_CG_C: tl.constexpr
):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(SPLIT_K):
        ptr = Workspace_ptr + k * M * N + offs_m[:, None] * N + offs_n[None, :]
        acc += tl.load(ptr, mask=mask, other=0.0)

    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(tl.bfloat16), mask=mask, cache_modifier=".cg" if USE_CG_C else "")

_workspace_cache = {}
_c_cache = {}
_a_q_cache = {}
_a_scale_cache = {}

def custom_kernel(data: input_t) -> output_t:
    A, B, B_q, B_shuffle, B_scale_sh = data
    m, k = A.shape
    n, _ = B.shape

    use_shuffled_b = (m == 64 and n == 7168 and k == 2048) or m == 256
    B_in_u8 = (B_shuffle.view(torch.uint8).view(n // 16, (k // 2) * 16) if use_shuffled_b
               else B_q.view(torch.uint8))

    pad_n_scales = B_scale_sh.numel() // k
    B_scale_sh_u8 = B_scale_sh.view(torch.uint8).view(pad_n_scales, k)

    c_key = (A.device, m, n)
    if c_key not in _c_cache:
        _c_cache[c_key] = torch.empty((m, n), device=A.device, dtype=torch.bfloat16)
    C = _c_cache[c_key]

    split_k = 16 if k >= 7168 else (2 if k == 2048 else 1)

    workspace = None
    if split_k > 1:
        ws_key = (A.device, m, n, split_k)
        if ws_key not in _workspace_cache:
            _workspace_cache[ws_key] = torch.empty((split_k, m, n), dtype=torch.float32, device=A.device)
        workspace = _workspace_cache[ws_key]

    unfuse_a = False 
    A_q_buf, A_scale_buf = None, None
    if unfuse_a:
        a_key = (A.device, m, k)
        if a_key not in _a_q_cache:
            _a_q_cache[a_key] = torch.empty((m, k // 2), device=A.device, dtype=torch.uint8)
            _a_scale_cache[a_key] = torch.empty((m, k // 32), device=A.device, dtype=torch.uint8)
        A_q_buf = _a_q_cache[a_key]
        A_scale_buf = _a_scale_cache[a_key]

        grid_a = lambda META: (triton.cdiv(m, META['BLOCK_M']), triton.cdiv(k, META['BLOCK_K']))
        quantize_a_kernel[grid_a](
            A, A_q_buf, A_scale_buf, m, k,
            A.stride(0), A.stride(1),
            A_q_buf.stride(0), A_q_buf.stride(1),
            A_scale_buf.stride(0), A_scale_buf.stride(1),
        )

    stride_aqm = A_q_buf.stride(0) if unfuse_a else A.stride(0)
    stride_aqk = A_q_buf.stride(1) if unfuse_a else A.stride(1)
    stride_asm = A_scale_buf.stride(0) if unfuse_a else A.stride(0)
    stride_ask = A_scale_buf.stride(1) if unfuse_a else A.stride(1)
    grid = lambda META: (triton.cdiv(m, META['BLOCK_M']) * triton.cdiv(n, META['BLOCK_N']), split_k)

    fused_mxfp4_dot_scaled_kernel[grid](
        A, 
        A_q_buf if unfuse_a else A, 
        A_scale_buf if unfuse_a else A, B_in_u8, B_scale_sh_u8, C, workspace, m, n, k,
        A.stride(0), A.stride(1), 
        stride_aqm, stride_aqk,
        stride_asm, stride_ask,
        B_in_u8.stride(0), B_in_u8.stride(1),
        B_scale_sh_u8.stride(0), B_scale_sh_u8.stride(1), C.stride(0), C.stride(1),
        SPLIT_K=split_k,
        UNFUSED_A=unfuse_a
    )

    if split_k > 1:
        reduce_grid = lambda META: (triton.cdiv(m, META['BLOCK_M']), triton.cdiv(n, META['BLOCK_N']))
        reduce_kernel[reduce_grid](workspace, C, m, n, C.stride(0), C.stride(1), SPLIT_K=split_k)

    return C
