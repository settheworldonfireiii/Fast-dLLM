import torch
from model.fused_kernels import rmsnorm_cast, add_rmsnorm_cast

torch.manual_seed(0)
B, S, K, eps, dev = 2, 32, 3584, 1e-6, "cuda"
res = torch.randn(B, S, K, device=dev, dtype=torch.bfloat16)
x   = torch.randn(B, S, K, device=dev, dtype=torch.bfloat16)
w   = torch.randn(K,       device=dev, dtype=torch.bfloat16)

def ref(h, w, eps):                      # matches DreamRMSNorm + the .half() for Marlin
    hf = h.float()
    n  = hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + eps)
    return (w * n.to(h.dtype)).half()

# rmsnorm_cast (no add)
g1 = rmsnorm_cast(res, w, eps)
print("rmsnorm_cast :", g1.dtype, "rel err",
      ((g1.float()-ref(res,w,eps).float()).norm()/ref(res,w,eps).float().norm()).item())

# add_rmsnorm_cast
gr, gn = add_rmsnorm_cast(res, x, w, eps)
print("add residual :", gr.dtype, "max abs err", (gr.float()-(res+x).float()).abs().max().item())
print("add normed   :", gn.dtype, "rel err",
      ((gn.float()-ref(res+x,w,eps).float()).norm()/ref(res+x,w,eps).float().norm()).item())
