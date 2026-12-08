---
title: Damped Generation
emoji: 🔬
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Damped generation with Qwen3.6-27B (FP8)
models:
  - Qwen/Qwen3.6-27B-FP8
  - Qwen/Qwen3.6-27B
preload_from_hub:
  - Qwen/Qwen3.6-27B-FP8 config.json,generation_config.json,chat_template.jinja,tokenizer.json,tokenizer_config.json,vocab.json,merges.txt,model.safetensors.index.json,layers-0.safetensors,layers-1.safetensors,layers-2.safetensors,layers-3.safetensors,layers-4.safetensors,layers-5.safetensors,layers-6.safetensors,layers-7.safetensors,layers-8.safetensors,layers-9.safetensors,layers-10.safetensors,layers-11.safetensors,layers-12.safetensors,layers-13.safetensors,layers-14.safetensors,layers-15.safetensors,layers-16.safetensors,layers-17.safetensors,layers-18.safetensors,layers-19.safetensors,layers-20.safetensors,layers-21.safetensors,layers-22.safetensors,layers-23.safetensors,layers-24.safetensors,layers-25.safetensors,layers-26.safetensors,layers-27.safetensors,layers-28.safetensors,layers-29.safetensors,layers-30.safetensors,layers-31.safetensors,layers-32.safetensors,layers-33.safetensors,layers-34.safetensors,layers-35.safetensors,layers-36.safetensors,layers-37.safetensors,layers-38.safetensors,layers-39.safetensors,layers-40.safetensors,layers-41.safetensors,layers-42.safetensors,layers-43.safetensors,layers-44.safetensors,layers-45.safetensors,layers-46.safetensors,layers-47.safetensors,layers-48.safetensors,layers-49.safetensors,layers-50.safetensors,layers-51.safetensors,layers-52.safetensors,layers-53.safetensors,layers-54.safetensors,layers-55.safetensors,layers-56.safetensors,layers-57.safetensors,layers-58.safetensors,layers-59.safetensors,layers-60.safetensors,layers-61.safetensors,layers-62.safetensors,layers-63.safetensors,mtp.safetensors,outside.safetensors a56219b8202864dc6d3e565be5ff1eea01f54cb4
startup_duration_timeout: 1h
---

# Damped generation

Research demo: generate with Qwen3.6-27B (Qwen's FP8 checkpoint) while the blocks from a starting to an ending layer
are damped, x ← x + s · (block(x) − x), next to the undamped model's reply. Prewritten prompts: Chinese-auditing
questions and two-hop factual prompts.

Deployed from a private GitHub repository by its `sync-to-hub` workflow; do not edit files here.
