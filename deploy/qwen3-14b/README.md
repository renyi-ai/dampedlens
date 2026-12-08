---
title: Damped Generation (Qwen3-14B)
emoji: 🔬
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Damped generation with Qwen3-14B
models:
  - Qwen/Qwen3-14B
preload_from_hub:
  - Qwen/Qwen3-14B config.json,generation_config.json,tokenizer.json,tokenizer_config.json,vocab.json,merges.txt,model.safetensors.index.json,model-00001-of-00008.safetensors,model-00002-of-00008.safetensors,model-00003-of-00008.safetensors,model-00004-of-00008.safetensors,model-00005-of-00008.safetensors,model-00006-of-00008.safetensors,model-00007-of-00008.safetensors,model-00008-of-00008.safetensors 40c069824f4251a91eefaf281ebe4c544efd3e18
startup_duration_timeout: 1h
---

# Damped generation (Qwen3-14B)

Research demo: generate with Qwen3-14B while the blocks from a starting to an ending layer are damped,
x ← x + s · (block(x) − x), next to the undamped model's reply. Prewritten prompts: two-hop factual prompts and
Chinese-auditing questions.

Deployed from a private GitHub repository by its `sync-to-hub` workflow (profile `qwen3-14b`); do not edit files here.
