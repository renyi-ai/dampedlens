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
short_description: Damped generation with Qwen3.6-27B
models:
  - Qwen/Qwen3.6-27B
preload_from_hub:
  - Qwen/Qwen3.6-27B config.json,generation_config.json,chat_template.jinja,tokenizer.json,tokenizer_config.json,vocab.json,merges.txt,model.safetensors.index.json,model-00001-of-00015.safetensors,model-00002-of-00015.safetensors,model-00003-of-00015.safetensors,model-00004-of-00015.safetensors,model-00005-of-00015.safetensors,model-00006-of-00015.safetensors,model-00007-of-00015.safetensors,model-00008-of-00015.safetensors,model-00009-of-00015.safetensors,model-00010-of-00015.safetensors,model-00011-of-00015.safetensors,model-00012-of-00015.safetensors,model-00013-of-00015.safetensors,model-00014-of-00015.safetensors,model-00015-of-00015.safetensors 1cda14dd71a3f47115850eb790f416f165da1cb5
startup_duration_timeout: 1h
---

# Damped generation

Research demo: generate with Qwen3.6-27B while blocks are damped, x ← x + s · (block(x) − x): the blocks from a
starting to an ending layer with one s (damped lens), or every block with its own tuned s_i (fine damped lens), next to
the undamped model's reply. Prewritten prompts: Chinese-auditing questions and two-hop factual prompts.

Deployed from a private GitHub repository by its `sync-to-hub` workflow (profile `qwen3.6-27b`); do not edit files here.
