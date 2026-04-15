#!POPCORN leaderboard amd-mxfp4-mm
#!POPCORN gpu MI355X
import torch
from task import input_t, output_t

def e8m0_to_f32(scale_e8m0_biased: torch.Tensor) -> torch.Tensor:
    scale_e8m0_biased = scale_e8m0_biased.contiguous().view(torch.uint8)
    zero_case = scale_e8m0_biased == 0
    nan_case = scale_e8m0_biased == 0xFF
    
    scale_f32 = scale_e8m0_biased.to(torch.int32) << 23
    scale_f32[zero_case] = 0x00400000
    scale_f32[nan_case] = 0x7F800001
    return scale_f32.view(torch.float32)

def mxfp4_to_f32(x: torch.Tensor) -> torch.Tensor:
    x = x.contiguous().view(torch.uint8)
    x = x.repeat_interleave(2, dim=-1)
    x[..., ::2] = x[..., ::2] & 0xF
    x[..., 1::2] = x[..., 1::2] >> 4
    
    mxfp4_list = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ]
    mxfp4_in_f32 = torch.tensor(mxfp4_list, dtype=torch.float32, device=x.device)
    return mxfp4_in_f32[x.long()]

def quantize_mxfp4(x: torch.Tensor):
    M, N = x.shape
    x_blocks = x.view(M, N // 32, 32).float()

    # Calculate scale natively (matching Triton bitwise rounding)
    amax = x_blocks.abs().max(dim=-1, keepdim=True).values
    amax_i32 = amax.view(torch.int32)
    amax_i32 = (amax_i32 + 2097152) & ~8388607
    amax_rounded = amax_i32.view(torch.float32)

    log_amax = torch.log2(amax_rounded)
    scale_e8m0_unbiased = torch.floor(log_amax) - 2
    scale_e8m0_unbiased = torch.nan_to_num(scale_e8m0_unbiased, neginf=-127.0)
    scale_e8m0_unbiased = torch.clamp(scale_e8m0_unbiased, -127, 127)

    bs_e8m0 = (scale_e8m0_unbiased + 127).to(torch.uint8)
    quant_scale = torch.exp2(-scale_e8m0_unbiased)
    
    qx = x_blocks * quant_scale
    qx_i32 = qx.view(torch.int32)
    
    e = (qx_i32 >> 23) & 0xFF
    m = qx_i32 & 0x7FFFFF
    s_bit = (qx < 0).to(torch.uint8) << 3 

    E8_BIAS, E2_BIAS = 127, 1
    adjusted_exponents = E8_BIAS - (e + 1)
    shift_amount = torch.clamp(adjusted_exponents, min=0, max=31)
    
    denorm_m = (4194304 | (m >> 1)) >> shift_amount
    m = torch.where(e < E8_BIAS, denorm_m, m)

    e = torch.maximum(e, torch.tensor(E8_BIAS - E2_BIAS)) - (E8_BIAS - E2_BIAS)

    e2m1_tmp = torch.minimum((((e << 2) | (m >> 21)) + 1) >> 1, torch.tensor(0x7))
    e2m1_value = s_bit | e2m1_tmp.to(torch.uint8)

    e2m1_value = e2m1_value.view(M, N)
    evens = e2m1_value[:, 0::2]
    odds = e2m1_value[:, 1::2]
    x_fp4 = evens | (odds << 4)

    return x_fp4, bs_e8m0.view(M, N // 32)

@torch.compile
def custom_kernel(data: input_t) -> output_t:
    A, B, *_ = data

    A_q, A_scale = quantize_mxfp4(A)
    B_q, B_scale = quantize_mxfp4(B)

    M, _ = A.shape
    N, _ = B.shape

    x_f32 = mxfp4_to_f32(A_q)
    x_scales = A_scale.repeat_interleave(32, dim=1)
    x_f32 = x_f32 * e8m0_to_f32(x_scales)

    w_f32 = mxfp4_to_f32(B_q)
    w_scales = B_scale.repeat_interleave(32, dim=1)
    w_f32 = w_f32 * e8m0_to_f32(w_scales)

    return torch.mm(x_f32, w_f32.T).to(A.dtype)[:M, :N]
