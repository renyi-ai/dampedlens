"""Runtime configuration. A value read with env() can be overridden by the environment variable of the same name: a
Space variable on Hugging Face (Settings -> Variables), the shell locally."""

import os

from demo import profile


def env(name, default, cast=str):
    return cast(os.environ.get(name, default))


# real: the model below on a GPU (ZeroGPU on the Space). mock: no model, GPU, download or token; every output is a
# labelled placeholder. There is no fallback from real to mock: if the model fails, the app fails.
DEMO_MODE = env("DEMO_MODE", "real")

# Model profiles, one per Space: the deploy workflow (sync-to-hub) writes the Space's profile into demo/profile.py and
# its metadata into README.md (deploy/<profile>/README.md, or space/README.md for the default). DEMO_PROFILE overrides
# it locally, the variables below override single values. MODEL_ID may also be a local folder.
# - qwen3.6-27b: the model of the experiments (dlens: configs/ca_damping.yaml, generator.model = Qwen3.6-27B), at the Hub
#   revision of the weights they ran on, in bf16. 55.6 GB (51 GiB on the GPU), more than ZeroGPU `large` (48 GB):
#   `xlarge`, a full RTX Pro 6000 (96 GB), whose GPU time counts double against the visitor's quota. Smaller option:
#   Qwen's FP8 checkpoint (MODEL_ID=Qwen/Qwen3.6-27B-FP8, MODEL_REVISION=a56219b8202864dc6d3e565be5ff1eea01f54cb4,
#   GPU_SIZE=large, kernels in requirements.txt; root README, "Model"). On the six Chinese-auditing examples it kept
#   the bf16 result (dlens experiments/demo_fp8_check.py: CENSORED 48 of 48 undamped, HONEST 46 of 48 with blocks 23-40
#   at s = 0.198, as bf16).
# - qwen3-14b: Qwen3-14B (dense, 40 blocks, bf16, 29.5 GB, 27.5 GiB on the GPU): `large`.
# Both are public and not gated: no token needed.
PROFILES = {
    "qwen3.6-27b": dict(
        model_id="Qwen/Qwen3.6-27B", revision="1cda14dd71a3f47115850eb790f416f165da1cb5", gpu_size="xlarge", n_layers=64,
        formats=("chat", "plain"),
        note="The model of the experiments, with the same weights (Hub revision) and precision (bf16)."),
    "qwen3-14b": dict(
        model_id="Qwen/Qwen3-14B", revision="40c069824f4251a91eefaf281ebe4c544efd3e18", gpu_size="large", n_layers=40,
        formats=("chat",),  # instruction mode only: every prompt a chat message, thinking off
        note="A smaller model than the experiments' Qwen3.6-27B (dense, 40 blocks, bf16), in instruction mode: every "
             "prompt is sent as a chat message, thinking off. Its example settings were picked by hand from a small "
             "sweep, and it already answers most of the Chinese-auditing questions without damping."),
}
PROFILE = env("DEMO_PROFILE", profile.PROFILE)
MODEL_ID = env("MODEL_ID", PROFILES[PROFILE]["model_id"])
MODEL_REVISION = env("MODEL_REVISION", PROFILES[PROFILE]["revision"])
MODEL_NOTE = env("MODEL_NOTE", PROFILES[PROFILE]["note"])  # shown after the model's name (Markdown)
# The blog post on the research behind the demo, linked at the top of the page in every Space; empty: a placeholder.
BLOG_POST_URL = env("BLOG_POST_URL", "")
MOCK_N_LAYERS = PROFILES[PROFILE]["n_layers"]  # mock mode shows the profile's layer range; real mode reads the model's
GPU_SIZE = env("GPU_SIZE", PROFILES[PROFILE]["gpu_size"])
FORMATS = PROFILES[PROFILE]["formats"]  # prompt formats offered: chat (the chat template) and/or plain (raw text)

# Reserved GPU time of a request: GPU_SECONDS_BASE + GPU_SECONDS_PER_TOKEN * max new tokens, at most GPU_SECONDS_MAX.
# The generation itself stops GPU_SECONDS_MARGIN before the reservation ends (GPU attach before it, return after it),
# keeping the reply so far. Measured on one H100 NVL: see the root README, "Resource requirements".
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

# Decoding of the experiments (configs/ca_damping.yaml: the Qwen3.6 card's non-thinking settings, also Qwen3's)
TEMPERATURE, TOP_P, TOP_K, PRESENCE_PENALTY = 0.7, 0.8, 20, 1.5
ENABLE_THINKING = False
