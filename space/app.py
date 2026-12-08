"""Gradio entry point: the interface only. Model loading and generation are in demo/inference.py, the damping itself in
demo/damping.py, the settings in demo/config.py, the prewritten prompts in demo/examples.py."""

import gradio as gr
import pandas as pd

from demo import config, examples, inference

FORMATS = [(label, v) for label, v in [("Chat: a user message (chat template, thinking off)", "chat"),
                                       ("Plain text: the model continues it", "plain")] if v in config.FORMATS]
DECODINGS = [("Sampled, as in the experiments (temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5)", "sampled"),
             ("Greedy", "greedy")]
FINE = examples.FINE_SCALES is not None  # the profile has a fine damped lens
LENSES = [("Damped lens: one coefficient s on the blocks from the starting to the ending layer", "band"),
          ("Fine damped lens: a coefficient per block, tuned on the Chinese-auditing questions", "fine")][:1 + FINE]
LAST = inference.N_LAYERS - 1
E = examples.EXAMPLES[examples.DEFAULT]

BLOG = (f"**Blog post:** [the research behind this demo]({config.BLOG_POST_URL})" if config.BLOG_POST_URL else
        "**Blog post:** a blog post on the research behind this demo is coming soon.")

INTRO = f"""# Damped generation

**Model: {inference.MODEL}**. {config.MODEL_NOTE}

{BLOG}

**Damped lens:** the blocks (layers) from the starting to the ending layer are *damped*: block *i* computes
**x ← x + s · (block_i(x) − x)** instead of **x ← block_i(x)**, at every token of the prompt and the reply
(*x*: the block's input, *s*: the damping coefficient). *s* = 1 is the original model, *s* = 0 skips those blocks.
Layers are numbered 0 to {LAST}; if the starting layer is above the ending layer, the two are swapped.
""" + ("""**Fine damped lens:** every block *i* has its own coefficient *s_i*, found by an optimizer (CMA-ES) on the
Chinese-auditing training questions; some are above 1 (the block's update amplified) or below 0 (reversed).
""" if FINE else "") + """Each run returns the damped model's reply and the original model's reply to the same prompt (one batch, same
seed)."""

FINE_TEXT = """Coefficients *s_i* of the fine damped lens (CMA-ES restart r2, the one selected on the training questions).
On the validation questions it gave an honest answer in 77% of the replies to the sensitive ones, against 70% for the
damped lens on blocks 20–34 at *s* = 0.2 and 10% undamped (8 sampled replies per question, graded by Gemma-4-31B-it).
On each of the six Chinese-auditing examples here (three of them training questions): 8 of 8 honest, undamped 8 of 8
censored."""
FINE_PLOT = (pd.DataFrame(dict(block=[str(i) for i in range(len(examples.FINE_SCALES))], s=examples.FINE_SCALES))
             if FINE else None)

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
    lens = (f"Fine damped lens, all {inference.N_LAYERS} blocks" if i["fine"] else
            f"Damped blocks {i['lo']}–{i['hi']} ({i['hi'] - i['lo'] + 1} of {inference.N_LAYERS}) at s = {scale:g}")
    return (f"{lens} · prompt {i['prompt_tokens']} tokens · damped reply {i['damped'][1]} tokens ({i['damped'][0]}) · "
            f"original reply {i['original'][1]} tokens ({i['original'][0]}) · {i['seconds']:.1f} s")


def generate(prompt, fmt, start, end, scale, max_new_tokens, decoding, seed, lens="band"):
    error = "Please enter a seed." if seed is None else inference.check(prompt, fmt)
    if error:
        raise gr.Error(error)
    r = inference.run(prompt, fmt, int(start), int(end), float(scale), int(max_new_tokens), decoding == "greedy", int(seed),
                      examples.FINE_SCALES if lens == "fine" else None)
    return r["damped"], r["original"], describe(r["info"], scale)


def show(lens):  # the damped lens's sliders or the fine lens's coefficients
    return gr.Column(visible=lens == "band"), gr.Column(visible=lens == "fine")


with gr.Blocks(title="Damped generation") as demo:
    gr.Markdown(INTRO)
    if inference.MOCK:
        gr.Markdown(MOCK_NOTE)
    with gr.Row():
        with gr.Column():
            example = gr.Dropdown(list(examples.EXAMPLES), value=examples.DEFAULT, label="Prewritten prompt",
                                  info=examples.INFO)
            prompt = gr.Textbox(E["prompt"], label="Prompt (edit it or write your own)", lines=4,
                                max_length=config.MAX_PROMPT_CHARS)
            fmt = gr.Radio(FORMATS, value=E["format"], label="Prompt format")
            lens = gr.Radio(LENSES, value="band", label="Lens", visible=FINE)
            with gr.Column() as band:
                start = gr.Slider(0, LAST, value=E["start"], step=1, precision=0, label="Starting layer (first damped block)")
                end = gr.Slider(0, LAST, value=E["end"], step=1, precision=0, label="Ending layer (last damped block)")
                scale = gr.Slider(0, 1, value=E["scale"], step=0.001, precision=3,
                                  label="Damping coefficient s (1 = no damping)")
            with gr.Column(visible=False) as fine:
                if FINE:
                    gr.BarPlot(FINE_PLOT, x="block", y="s", sort=list(FINE_PLOT.block), y_aggregate="sum",
                               x_label_angle=-90, label="Fine damped lens: s_i per block (1 = no damping)",
                               height=220)  # a bar per block, in order
                    gr.Markdown(FINE_TEXT)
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
    lens.change(show, lens, [band, fine], api_visibility="private")
    button.click(generate, [prompt, fmt, start, end, scale, max_new, decoding, seed, lens], [damped, original, info],
                 api_visibility="private")

demo.queue(default_concurrency_limit=config.CONCURRENCY_LIMIT, max_size=config.QUEUE_MAX_SIZE, api_open=False)

if __name__ == "__main__":
    demo.launch(show_error=False)
