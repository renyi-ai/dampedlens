"""Runtime configuration. A value read with env() can be overridden by the environment variable of the same name: a
Space variable on Hugging Face (Settings -> Variables), the shell locally."""

import os


def env(name, default, cast=str):
    return cast(os.environ.get(name, default))


# real: the model below on a GPU (ZeroGPU on the Space). mock: no model, GPU, download or token; every output is a
# labelled placeholder. There is no fallback from real to mock: if the model fails, the app fails.
DEMO_MODE = env("DEMO_MODE", "real")

# The model of the experiments (dlens: configs/ca_damping.yaml, generator.model = Qwen3.6-27B), at the Hub revision of
# the weights they ran on. Public and not gated: no token needed. MODEL_ID may also be a local folder of the same files.
MODEL_ID = env("MODEL_ID", "Qwen/Qwen3.6-27B")
MODEL_REVISION = env("MODEL_REVISION", "1cda14dd71a3f47115850eb790f416f165da1cb5")
MOCK_N_LAYERS = 64  # mock mode shows the layer range of Qwen3.6-27B; real mode reads it from the model

# ZeroGPU. The bf16 weights are 55.6 GB: they do not fit `large` (48 GB VRAM), only `xlarge` (96 GB, 2x quota cost).
# Reserved GPU time of a request: GPU_SECONDS_BASE + GPU_SECONDS_PER_TOKEN * max new tokens, at most GPU_SECONDS_MAX.
# The generation itself stops GPU_SECONDS_MARGIN before the reservation ends (GPU attach before it, return after it),
# keeping the reply so far. Measured on one H100 NVL: see the root README, "Resource requirements".
GPU_SIZE = env("GPU_SIZE", "xlarge")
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
