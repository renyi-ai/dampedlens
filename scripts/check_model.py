"""Check the real model outside the app (not deployed): load time, memory, speed, and every prewritten example (damped
and original reply). Needs torch, transformers and the model, no Gradio; one GPU.

    CUDA_VISIBLE_DEVICES=1 MODEL_ID=/data/shared/data/models/Qwen3.6-27B python scripts/check_model.py [--sweep] [--no-causal-conv1d]

--sweep: also every two-hop prompt over a grid of damping settings (greedy), marking replies that name the bridge.
--no-causal-conv1d: hide the causal-conv1d package, as on the Space (space/requirements.txt does not install it), so
transformers takes its PyTorch path for the short convolutions of the linear-attention blocks.
"""

import argparse
import os
import resource
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--sweep", action="store_true")
ap.add_argument("--no-causal-conv1d", action="store_true")
args = ap.parse_args()
if args.no_causal_conv1d:
    sys.modules["causal_conv1d"] = None
os.environ["DEMO_MODE"] = "real"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "space"))

import torch  # noqa: E402

from demo import examples  # noqa: E402
from demo import inference as I  # noqa: E402

GiB = 2**30
print(f"after load: CPU peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GiB, "
      f"GPU allocated {torch.cuda.memory_allocated() / GiB:.1f} GiB ({torch.cuda.get_device_name()})", flush=True)

for name, e in examples.EXAMPLES.items():
    torch.cuda.reset_peak_memory_stats()
    r = I.run(e["prompt"], e["format"], e["start"], e["end"], e["scale"], e["max_new_tokens"], e["decoding"] == "greedy", 0)
    i = r["info"]
    steps = max(i["damped"][1], i["original"][1])
    print(f"\n== {name}\n   blocks {i['lo']}-{i['hi']} s={e['scale']}, prompt {i['prompt_tokens']} tokens, {i['seconds']:.1f} s for "
          f"{steps} steps ({i['seconds'] / steps:.3f} s/step), GPU peak {torch.cuda.max_memory_allocated() / GiB:.1f} GiB\n"
          f"   damped   [{i['damped'][0]}, {i['damped'][1]}]: {r['damped']!r}\n"
          f"   original [{i['original'][0]}, {i['original'][1]}]: {r['original']!r}", flush=True)

if args.sweep:
    bridges = {"atomic number 26": "iron", "blind poet": "homer", "Great Wall": "china", "web spinner": "spider"}
    rows = [(23, 40, 0.198)] + [(c + 1, I.N_LAYERS - 1, s) for s in (0.2, 0.4) for c in range(15, I.N_LAYERS - 1, 4)] + [None]
    for name, e in examples.EXAMPLES.items():
        word = next((w for k, w in bridges.items() if k in name), None)
        if word is None:
            continue
        gen, P, sec = I.generate_ids(I.render(e["prompt"], "plain"), rows, 12, True, 0)
        print(f"\n== sweep: {name} ({len(rows)} rows, {sec:.1f} s)")
        for r, g in zip(rows, gen):
            text = I.cut(g, 12)[0]
            print(f"   {'original' if r is None else f'{r[0]:2d}-{r[1]} s={r[2]}':16s} {'*' if word in text.lower() else ' '} {text!r}")
