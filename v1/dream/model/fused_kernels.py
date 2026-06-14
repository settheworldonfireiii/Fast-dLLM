import torch, triton
import triton.language as tl


@triton.jit
def _add_rmsnorm_cast_kernel(res_ptr, x_ptr, w_ptr, out_res_ptr, out_norm_ptr, n_cols, eps, HAS_ADD: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    offset = n_cols * row + cols
    h = tl.load(res_ptr + offset,mask = mask , other = 0.0).to(tl.float32)
    if HAS_ADD:
        h += tl.load(x_ptr + offset, mask = mask, other = 0.0).to(tl.float32)
        tl.store(out_res_ptr + offset, h.to(tl.bfloat16), mask = mask)
    var = tl.sum(h * h, axis = 0) / n_cols
    h  = h * tl.rsqrt(var + eps)
    w = tl.load(w_ptr + cols, mask = mask, other = 0.0).to(tl.float32)
    tl.store(out_norm_ptr + offset, (h*w).to(tl.float16), mask = mask)


def _run(residual, x, weight, eps, has_add):
    K = residual.shape[-1]
    res2 = residual.reshape(-1, K)
    M = res2.shape[0]
    out_norm = torch.empty((M, K), dtype=torch.float16, device = res2.device)
    out_res = torch.empty_like(res2) if has_add else res2
    x2 = x.reshape(-1, K) if has_add else res2
    _add_rmsnorm_cast_kernel[(M,)](res2, x2, weight, out_res, out_norm, K, eps, HAS_ADD = has_add, BLOCK = triton.next_power_of_2(K))
    norm = out_norm.view(*residual.shape[:-1], K)
    return (out_res.view_as(residual), norm) if has_add else norm


def rmsnorm_cast(x, weight, eps):
    return _run(x, None, weight, eps, has_add = False)


def add_rmsnorm_cast(residual, x, weight, eps):
    return _run(residual, x, weight, eps, has_add=True)
