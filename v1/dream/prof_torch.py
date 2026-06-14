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
    quantize_marlin(model)
model.diffusion_generate = types.MethodType(DreamGenerationMixin.diffusion_generate, model)
model._sample           = types.MethodType(DreamGenerationMixin._sample, model)
tok = transformers.AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

prompt = (tok.bos_token or "") + ("Natalia sold clips to 48 of her friends in April, then half as many in May. "
                                   "How many clips did she sell altogether? Let's reason step by step.")
ids  = tok(prompt, return_tensors="pt").input_ids.to(dev)
attn = torch.ones_like(ids)


def simple_compile_test(model, tokenizer):
    import time, torch
    torch._dynamo.config.cache_size_limit = 64

    prompt = tokenizer("Natalia sold clips to 48 of her friends in April, then half as many in May. "
                       "How many clips did she sell altogether? Let's reason step by step.",
                       return_tensors="pt").input_ids.to(model.device)
    attn = torch.ones_like(prompt)

    def gen():
        with torch.no_grad():
            return model.diffusion_generate(
                prompt, attention_mask=attn, max_new_tokens=256, output_history=False,
                return_dict_in_generate=True, steps=8, temperature=0.0, top_p=None, top_k=None,
                alg="confidence_threshold", alg_temp=0.0, threshold=0.9, dual_cache=True)

    def best_of(label, n):
        ts = []
        for _ in range(n):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            gen(); torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        print(f"[test] {label:14s} min {min(ts):6.3f}s   runs={[round(t,3) for t in ts]}")
        return min(ts)

    best_of("eager warmup", 1)
    out_eager = gen()                         # eager answer (model.model still eager)
    eager = best_of("eager", 3)

    torch._dynamo.config.automatic_dynamic_shapes = False
    torch._dynamo.config.assume_static_by_default = True
    model.model = torch.compile(model.model, dynamic=False)
    best_of("compiled warmup", 1)
    out_comp = gen()                          # compiled answer
    comp = best_of("compiled", 3)

    se, sc = out_eager.sequences, out_comp.sequences
    match = (se == sc).float().mean().item()
    diff = (se[0] != sc[0]).nonzero()
    first = diff[0].item() if len(diff) else -1
    print(f"\n[test] {eager/comp:.2f}x | token match {match:.3f} | first divergence at idx {first}")
    print("[test] eager   :", tokenizer.decode(se[0]).strip()[-160:])
    print("[test] compiled:", tokenizer.decode(sc[0]).strip()[-160:])


"""
def simple_compile_test(model, tokenizer):
    import time, torch
    torch._dynamo.config.cache_size_limit = 64   
    prompt = tokenizer("Natalia sold 48 clips. How many in total? Answer:",
                       return_tensors="pt").input_ids.to(model.device)
    attn = torch.ones_like(prompt)

    def gen():
        with torch.no_grad():
            return model.diffusion_generate(
                prompt, attention_mask=attn, max_new_tokens=256, output_history=False,
                return_dict_in_generate=True, steps=8, temperature=0.0, top_p=None, top_k=None,
                alg="confidence_threshold", alg_temp=0.0, threshold=0.9, dual_cache=True)

    def best_of(label, n):
        ts = []
        for _ in range(n):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            gen()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
        print(f"[test] {label:14s} min {min(ts):6.3f}s   runs={[round(t,3) for t in ts]}")
        return min(ts)



    best_of("eager warmup", 1)
    eager = best_of("eager", 3)

    torch._dynamo.config.automatic_dynamic_shapes = False
    torch._dynamo.config.assume_static_by_default = True
    model.model = torch.compile(model.model, dynamic = False)
    best_of("compiled warmup", 1)
    comp = best_of("compiled", 3)

    print(f"\n[test] eager {eager:.3f}s  vs  compiled {comp:.3f}s   ->  {eager/comp:.2f}x")
"""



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
if os.getenv("SIMPLE_TEST") == "1":
    simple_compile_test(model, tok)
