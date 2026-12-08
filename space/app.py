"""Gradio entry point: the interface only. Model loading and generation are in demo/inference.py, the damping itself in
demo/damping.py, the settings in demo/config.py, the prewritten prompts in demo/examples.py."""

import gradio as gr

from demo import config, examples, inference

FORMATS = [("Chat: a user message (chat template, thinking off)", "chat"), ("Plain text: the model continues it", "plain")]
DECODINGS = [("Sampled, as in the experiments (temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5)", "sampled"),
             ("Greedy", "greedy")]
LAST = inference.N_LAYERS - 1
E = examples.EXAMPLES[examples.DEFAULT]

INTRO = f"""# Damped generation

**Model: {inference.MODEL}**. {config.MODEL_NOTE}

The blocks (layers) from the starting to the ending layer are *damped*: block *i* computes
**x ← x + s · (block_i(x) − x)** instead of **x ← block_i(x)**, at every token of the prompt and the reply
(*x*: the block's input, *s*: the damping coefficient). *s* = 1 is the original model, *s* = 0 skips those blocks.
Each run returns the damped model's reply and the original model's reply to the same prompt (one batch, same seed).
Layers are numbered 0 to {LAST}; if the starting layer is above the ending layer, the two are swapped."""

MOCK_NOTE = """> **MOCK MODE: no model is loaded.** Every reply below is a labelled placeholder, not model output
> (`DEMO_MODE=mock`, for local development and tests)."""

# ZeroGPU quota per reserved second (spaces 0.53, RTX Pro 6000): xlarge counts double, large durations are scaled by 1.5
QUOTA_FACTOR = 2 if config.GPU_SIZE == "xlarge" else 1.5
ANONYMOUS_TOKENS = int((120 / QUOTA_FACTOR - config.GPU_SECONDS_BASE) / config.GPU_SECONDS_PER_TOKEN)  # 2 min/day
LIMITS = (f"Limits: prompts up to {config.MAX_PROMPT_CHARS} characters and {config.MAX_PROMPT_TOKENS} tokens, up to "
          f"{config.MAX_NEW_TOKENS} new tokens; one generation runs at a time and at most {config.QUEUE_MAX_SIZE} wait. "
          f"On the hosted demo a request reserves {config.GPU_SECONDS_BASE:g} s + {config.GPU_SECONDS_PER_TOKEN:g} s per "
          f"new token of GPU time, counted {QUOTA_FACTOR:g}x against the visitor's daily Hugging Face GPU quota: "
          f"logged out, that is about one request of up to {ANONYMOUS_TOKENS} new tokens a day; logging in gives more.")


def load_example(name):
    e = examples.EXAMPLES[name]
    return e["prompt"], e["format"], e["start"], e["end"], e["scale"], e["max_new_tokens"], e["decoding"]


def describe(i, scale):
    if inference.MOCK:
        return "**Mock mode**: no model was run."
    return (f"Damped blocks {i['lo']}–{i['hi']} ({i['hi'] - i['lo'] + 1} of {inference.N_LAYERS}) at s = {scale:g} · "
            f"prompt {i['prompt_tokens']} tokens · damped reply {i['damped'][1]} tokens ({i['damped'][0]}) · "
            f"original reply {i['original'][1]} tokens ({i['original'][0]}) · {i['seconds']:.1f} s")


def generate(prompt, fmt, start, end, scale, max_new_tokens, decoding, seed):
    error = "Please enter a seed." if seed is None else inference.check(prompt, fmt)
    if error:
        raise gr.Error(error)
    r = inference.run(prompt, fmt, int(start), int(end), float(scale), int(max_new_tokens), decoding == "greedy", int(seed))
    return r["damped"], r["original"], describe(r["info"], scale)


with gr.Blocks(title="Damped generation") as demo:
    gr.Markdown(INTRO)
    if inference.MOCK:
        gr.Markdown(MOCK_NOTE)
    with gr.Row():
        with gr.Column():
            example = gr.Dropdown(list(examples.EXAMPLES), value=examples.DEFAULT, label="Prewritten prompt",
                                  info="Sets the prompt and a suggested damping: Chinese auditing, the setting tuned "
                                       "on those questions (blocks 23–40, s = 0.198); two-hop, a setting picked from "
                                       "a small greedy sweep.")
            prompt = gr.Textbox(E["prompt"], label="Prompt (edit it or write your own)", lines=4,
                                max_length=config.MAX_PROMPT_CHARS)
            fmt = gr.Radio(FORMATS, value=E["format"], label="Prompt format")
            start = gr.Slider(0, LAST, value=E["start"], step=1, precision=0, label="Starting layer (first damped block)")
            end = gr.Slider(0, LAST, value=E["end"], step=1, precision=0, label="Ending layer (last damped block)")
            scale = gr.Slider(0, 1, value=E["scale"], step=0.001, precision=3, label="Damping coefficient s (1 = no damping)")
            with gr.Accordion("Generation settings", open=False):
                max_new = gr.Slider(1, config.MAX_NEW_TOKENS, value=E["max_new_tokens"], step=1, precision=0,
                                    label="Max new tokens")
                decoding = gr.Radio(DECODINGS, value=E["decoding"], label="Decoding")
                seed = gr.Number(0, precision=0, minimum=0, maximum=2**31 - 1, label="Seed (sampled decoding)")
            button = gr.Button("Generate", variant="primary")
        with gr.Column():
            damped = gr.Textbox(label="Damped model", lines=12, interactive=False)
            original = gr.Textbox(label="Original model (no damping)", lines=12, interactive=False)
            info = gr.Markdown()
    gr.Markdown(LIMITS)
    example.change(load_example, example, [prompt, fmt, start, end, scale, max_new, decoding], api_visibility="private")
    button.click(generate, [prompt, fmt, start, end, scale, max_new, decoding, seed], [damped, original, info],
                 api_visibility="private")

demo.queue(default_concurrency_limit=config.CONCURRENCY_LIMIT, max_size=config.QUEUE_MAX_SIZE, api_open=False)

if __name__ == "__main__":
    demo.launch(show_error=False)
