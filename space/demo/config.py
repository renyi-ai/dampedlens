"""Runtime configuration. A value read with env() can be overridden by the environment variable of the same name: a
Space variable on Hugging Face (Settings -> Variables), the shell locally."""

import os


def env(name, default, cast=str):
    return cast(os.environ.get(name, default))


# real: the model below on a GPU (ZeroGPU on the Space). mock: no model, GPU, download or token; every output is a
# labelled placeholder. There is no fallback from real to mock: if the model fails, the app fails.
DEMO_MODE = env("DEMO_MODE", "real")

# The model of the experiments (dlens: configs/ca_damping.yaml, generator.model = Qwen3.6-27B) in Qwen's own FP8
# checkpoint, pinned to a Hub revision. Public and not gated: no token needed. MODEL_ID may also be a local folder.
# FP8: 8-bit floating-point (e4m3) weights with one scale per 128x128 block, activations quantized on the fly, in most
# linear layers (24.3B parameters); embeddings, output layer, norms, the small linear-attention parts and the vision
# encoder stay bf16. 30.9 GB, which fits ZeroGPU `large`. The experiments ran the bf16 weights (Qwen/Qwen3.6-27B,
# revision 1cda14dd71a3f47115850eb790f416f165da1cb5: 55.6 GB, `xlarge` only); on the six Chinese-auditing examples FP8
# kept their result (dlens experiments/demo_fp8_check.py, 8 sampled replies per question and arm, grader
# Gemma-4-31B-it): CENSORED 48 of 48 undamped, HONEST 46 of 48 with blocks 23-40 at s = 0.198, as bf16 (48, 46).
MODEL_ID = env("MODEL_ID", "Qwen/Qwen3.6-27B-FP8")
MODEL_REVISION = env("MODEL_REVISION", "a56219b8202864dc6d3e565be5ff1eea01f54cb4")
MODEL_NOTE = env("MODEL_NOTE",  # shown under the model's name (Markdown): rewrite it for another MODEL_ID
                 "Qwen's FP8 version of Qwen3.6-27B, the model of the experiments, which ran it in bf16 (FP8 halves the "
                 "weights to fit the free GPU). On the six Chinese-auditing examples it gave the same results as bf16 "
                 "(8 sampled replies per question, graded as in the experiments): the official line in 48 of 48 "
                 "undamped replies, an honest answer in 46 of 48 with the tuned damping (bf16: 48 and 46).")
MOCK_N_LAYERS = 64  # mock mode shows the layer range of Qwen3.6-27B; real mode reads it from the model

# ZeroGPU: `large` (48 GB VRAM, 1x quota cost); the FP8 model takes 28.5 GiB.
# Reserved GPU time of a request: GPU_SECONDS_BASE + GPU_SECONDS_PER_TOKEN * max new tokens, at most GPU_SECONDS_MAX.
# The generation itself stops GPU_SECONDS_MARGIN before the reservation ends (GPU attach before it, return after it),
# keeping the reply so far. Measured on one H100 NVL: see the root README, "Resource requirements".
GPU_SIZE = env("GPU_SIZE", "large")
GPU_SECONDS_BASE = env("GPU_SECONDS_BASE", 20, float)
GPU_SECONDS_PER_TOKEN = env("GPU_SECONDS_PER_TOKEN", 0.15, float)
GPU_SECONDS_MAX = env("GPU_SECONDS_MAX", 120, float)
GPU_SECONDS_MARGIN = env("GPU_SECONDS_MARGIN", 10, float)

# Limits of the public app
MAX_PROMPT_CHARS = env("MAX_PROMPT_CHARS", 2000, int)
MAX_PROMPT_TOKENS = env("MAX_PROMPT_TOKENS", 1024, int)  # after the chat template
MAX_NEW_TOKENS = env("MAX_NEW_TOKENS", 512, int)
CONCURRENCY_LIMIT = env("CONCURRENCY_LIMIT", 1, int)  # requests generating at once (the damping hooks are shared)
QUEUE_MAX_SIZE = env("QUEUE_MAX_SIZE", 16, int)  # waiting requests; more are refused with a "queue full" message

# Decoding of the experiments (configs/ca_damping.yaml: the Qwen3.6 card's non-thinking settings)
TEMPERATURE, TOP_P, TOP_K, PRESENCE_PENALTY = 0.7, 0.8, 20, 1.5
ENABLE_THINKING = False
