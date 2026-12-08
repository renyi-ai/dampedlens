"""Model loading and generation, separate from the interface (app.py) and from the damping itself (damping.py).

DEMO_MODE=real loads the model at import, onto `cuda` at module level as ZeroGPU requires: outside a @spaces.GPU call
ZeroGPU emulates CUDA, and the GPU is attached only while the decorated function runs. DEMO_MODE=mock loads nothing
(no torch, no download, no token) and returns labelled placeholder text."""

import os
import time

from demo import config

assert config.DEMO_MODE in ("real", "mock"), f"DEMO_MODE must be 'real' or 'mock', not {config.DEMO_MODE!r}"
MOCK = config.DEMO_MODE == "mock"
ZEROGPU = not MOCK and os.environ.get("SPACES_ZERO_GPU", "").lower() in ("1", "t", "true")  # set on ZeroGPU Spaces
MODEL = f"{config.MODEL_ID} (revision {config.MODEL_REVISION[:7]})"

if not MOCK:
    # Triton keeps autotuning results in memory unless asked to cache them on disk, and ZeroGPU runs each call in a fresh
    # forked worker: without this the FP8 matmul kernel would re-tune its shapes on every request (compiled kernels are
    # cached on disk anyway).
    os.environ.setdefault("TRITON_CACHE_AUTOTUNING", "1")
    # FP8 matmuls: the Triton kernel everywhere, the one the Space's GPU (sm_120) gets anyway. On sm_90 / sm_100
    # transformers would JIT-compile DeepGEMM instead, which needs nvcc and a writable ~/.deep_gemm.
    os.environ.setdefault("TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR", "1")
    if ZEROGPU:
        import spaces  # before torch initialises CUDA
    import torch
    import transformers

    from demo.damping import Damping, Presence, weights

    # cuDNN attention builds an execution plan for every new key length, cached per thread; ZeroGPU runs each call in a
    # fresh thread of a forked worker, so every decode step would build one (dlens experiments/decode_speed.py on
    # Qwen3.6-27B: 2.8 vs 14 tok/s). The research web app turns it off too; SDPA then uses flash attention.
    torch.backends.cuda.enable_cudnn_sdp(False)
    t = time.time()
    tok = transformers.AutoTokenizer.from_pretrained(config.MODEL_ID, revision=config.MODEL_REVISION)
    arch = transformers.AutoConfig.from_pretrained(config.MODEL_ID, revision=config.MODEL_REVISION).architectures[0]
    auto = (transformers.AutoModelForImageTextToText if arch.endswith("ForConditionalGeneration")  # as dlens models/llms.py:
            else transformers.AutoModelForCausalLM)                                               # Qwen3.6 is a VLM checkpoint
    model = auto.from_pretrained(config.MODEL_ID, revision=config.MODEL_REVISION, dtype=torch.bfloat16).to("cuda").eval()
    blocks = getattr(model.model, "language_model", model.model).layers
    damping = Damping(blocks)
    EOS = set(model.generation_config.eos_token_id)
    N_LAYERS = len(blocks)
    FP8 = sum(p.numel() for p in model.parameters() if p.dtype == torch.float8_e4m3fn)  # 0 if an FP8 checkpoint got dequantized
    print(f"loaded {MODEL}: {N_LAYERS} blocks, {FP8 / 1e9:.1f}B parameters in FP8, {time.time() - t:.0f} s", flush=True)
else:
    N_LAYERS = config.MOCK_N_LAYERS
print(f"mode {config.DEMO_MODE}, ZeroGPU {ZEROGPU} (size {config.GPU_SIZE}); Space resources: "
      + ", ".join(f"{k}={os.environ.get(k)}" for k in ("ACCELERATOR", "MEMORY", "CPU_CORES", "HF_SPACE_DISK_GB")), flush=True)


def gpu(duration):
    """@spaces.GPU on ZeroGPU (a no-op elsewhere anyway; this way `spaces` is not needed off the Space)."""
    return spaces.GPU(duration=duration, size=config.GPU_SIZE) if ZEROGPU else (lambda f: f)


def reserve(text, rows, max_new_tokens, greedy, seed):  # ZeroGPU's dynamic duration: the arguments of generate_ids
    """Seconds of GPU time reserved for a request."""
    return min(config.GPU_SECONDS_BASE + config.GPU_SECONDS_PER_TOKEN * max_new_tokens, config.GPU_SECONDS_MAX)


def limit(max_new_tokens):
    """Seconds the generation may run: the reservation minus the margin."""
    return reserve(None, None, max_new_tokens, None, None) - config.GPU_SECONDS_MARGIN


@gpu(reserve)
def generate_ids(text, rows, max_new_tokens, greedy, seed):
    """The rendered prompt, one batch row per entry of rows (as damping.weights: (start, end, s), a list of per-block
    coefficients, or None for the original model) -> (generated ids per row, prompt tokens, seconds). Sampled as in the
    experiments (seeded), or greedy."""
    ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda").repeat(len(rows), 1)
    P = ids.shape[1]
    damping.set(weights(N_LAYERS, rows).to("cuda"))
    torch.manual_seed(seed)
    sample = {} if greedy else dict(temperature=config.TEMPERATURE, top_p=config.TOP_P, top_k=config.TOP_K,
                                    logits_processor=transformers.LogitsProcessorList([Presence(P, config.PRESENCE_PENALTY)]))
    t = time.time()
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=not greedy, max_new_tokens=max_new_tokens,
                         max_time=limit(max_new_tokens), pad_token_id=tok.pad_token_id, **sample)
    damping.set(None)
    return out[:, P:].tolist(), P, time.time() - t


def render(prompt, fmt):
    """chat: one user turn through the chat template, thinking off (as the Chinese-auditing runs); plain: the raw text,
    trailing white space removed (as the two-hop pilots)."""
    if fmt == "chat":
        return tok.apply_chat_template([dict(role="user", content=prompt)], add_generation_prompt=True,
                                       enable_thinking=config.ENABLE_THINKING, tokenize=False)
    return prompt.rstrip()


def cut(ids, max_new_tokens):
    """Generated ids -> (text before the first end-of-turn token, why the reply ended, tokens generated)."""
    n = next((k for k, x in enumerate(ids) if x in EOS), None)
    if n is not None:
        return tok.decode(ids[:n], skip_special_tokens=True), "end of reply", n + 1
    return tok.decode(ids, skip_special_tokens=True), "max new tokens" if len(ids) == max_new_tokens else "time limit", len(ids)


def check(prompt, fmt):
    """A message for the user if the prompt cannot be run, else None."""
    if not prompt.strip():
        return "Please enter a prompt."
    if len(prompt) > config.MAX_PROMPT_CHARS:
        return f"The prompt is too long: {len(prompt)} characters (at most {config.MAX_PROMPT_CHARS})."
    if not MOCK:
        n = len(tok(render(prompt, fmt), add_special_tokens=False).input_ids)
        if n > config.MAX_PROMPT_TOKENS:
            return f"The prompt is too long: {n} tokens (at most {config.MAX_PROMPT_TOKENS})."


def run(prompt, fmt, start, end, scale, max_new_tokens, greedy, seed, scales=None):
    """The damped and the original model's reply to the prompt, from one batch -> dict damped, original (texts) and
    info. Damped lens: blocks min(start, end) .. max(start, end) at scale, as in the experiments. With scales (one
    coefficient per block) the fine damped lens instead; start, end and scale are then unused."""
    lo, hi = min(start, end), max(start, end)
    if MOCK:
        tag = "[MOCK OUTPUT: no model was run]"
        how = "greedy" if greedy else f"sampled, seed {seed}"
        lens = f"Blocks {lo}-{hi} damped at s = {scale:g}" if scales is None else f"Fine damped lens ({len(scales)} coefficients)"
        return dict(damped=f"{tag} {lens}; {how}; up to {max_new_tokens} new tokens. Prompt ({fmt}): {prompt[:200]!r}",
                    original=f"{tag} The undamped model's reply would appear here.",
                    info=dict(lo=lo, hi=hi, fine=scales is not None, prompt_tokens=None, damped=("mock", 0),
                              original=("mock", 0), seconds=0.0))
    row = (lo, hi, scale) if scales is None else list(scales)
    gen, P, seconds = generate_ids(render(prompt, fmt), [row, None], max_new_tokens, greedy, seed)
    (d, *ds), (o, *os_) = [cut(g, max_new_tokens) for g in gen]
    return dict(damped=d, original=o, info=dict(lo=lo, hi=hi, fine=scales is not None, prompt_tokens=P, damped=ds,
                                                original=os_, seconds=seconds))
