import os, time, types
import torch
from torch.profiler import profile, ProfilerActivity
import transformers
from model.modeling_dream import DreamModel
from model.generation_utils_block import DreamGenerationMixin

MODEL = "Dream-org/Dream-v0-Base-7B"
DUAL  = os.getenv("DUAL_CACHE", "0") == "1"
TAG   = "v5_dual" if DUAL else "v4_prefix"
OUT   = os.path.expandvars(f"$WORK/prof/torch_trace_{TAG}.json")
dev   = "cuda"

model = DreamModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16).eval().to(dev)
if os.getenv("MARLIN_QKV") == "1":
    from model.modeling_dream import quantize_marlin
    quantize_marlin(self.model)
model.diffusion_generate = types.MethodType(DreamGenerationMixin.diffusion_generate, model)
model._sample           = types.MethodType(DreamGenerationMixin._sample, model)
tok = transformers.AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

prompt = (tok.bos_token or "") + ("Natalia sold clips to 48 of her friends in April, then half as many in May. "
                                   "How many clips did she sell altogether? Let's reason step by step.")
ids  = tok(prompt, return_tensors="pt").input_ids.to(dev)
attn = torch.ones_like(ids)

def gen():
    return model.diffusion_generate(
        ids, attention_mask=attn, max_new_tokens=256, output_history=False,
        return_dict_in_generate=True, steps=8, temperature=0.0, top_p=None, top_k=None,
        alg="confidence_threshold", alg_temp=0.0, threshold=0.9, dual_cache=DUAL)

with torch.no_grad():
    gen(); torch.cuda.synchronize()          # warmup, not profiled
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        t0 = time.time(); gen(); torch.cuda.synchronize(); t1 = time.time()

print(f"\n=== {TAG}: one diffusion_generate = {t1-t0:.3f}s ===")
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30))
prof.export_chrome_trace(OUT)
print(f"\nchrome trace -> {OUT}")
