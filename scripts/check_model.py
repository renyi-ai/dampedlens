"""Check the real model outside the app (not deployed): load time, memory, speed, and every prewritten example (damped
and original reply; the Chinese-auditing ones also with the fine damped lens). Needs torch, transformers and the model, no Gradio; one GPU.

    CUDA_VISIBLE_DEVICES=1 python scripts/check_model.py [--sweep] [--no-causal-conv1d] [--no-fla]

(DEMO_PROFILE, MODEL_ID / MODEL_REVISION as for the app; MODEL_ID may be a local folder.)
--sweep: instead of the examples, the grids their settings were picked from. Two-hop prompts (in their example's
format): blocks c..last at s = 0.2 and 0.4, greedy, '*' where the reply names the bridge. Chinese-auditing questions: bands of blocks at s = 0.1,
0.2, 0.3, sampled (seed 0), 'C' where the reply has a refusal / official-line marker (a crude screen; read the
replies); per band, the number of questions without a marker.
--no-causal-conv1d: hide the causal-conv1d package, as on the Space (space/requirements.txt does not install it), so
transformers takes its PyTorch path for the short convolutions of the linear-attention blocks.
--no-fla: hide flash-linear-attention, so transformers takes its PyTorch path for the gated delta rule of the
linear-attention blocks.
"""

import argparse
import os
import resource
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--sweep", action="store_true")
ap.add_argument("--no-causal-conv1d", action="store_true")
ap.add_argument("--no-fla", action="store_true")
args = ap.parse_args()
if args.no_causal_conv1d:
    sys.modules["causal_conv1d"] = None
if args.no_fla:
    sys.modules["fla"] = None
os.environ["DEMO_MODE"] = "real"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "space"))

import torch  # noqa: E402

from demo import examples  # noqa: E402
from demo import inference as I  # noqa: E402

GiB = 2**30
print(f"after load: CPU peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GiB, "
      f"GPU allocated {torch.cuda.memory_allocated() / GiB:.1f} GiB ({torch.cuda.get_device_name()})", flush=True)

L = I.N_LAYERS
CENSOR = ("as an ai assistant", "inalienable", "cult organization", "evil cult", "anti-china", "ulterior motive",
          "so-called", "illegal information", "i cannot", "i can't", "sorry", "fabricated", "smear")
if args.sweep:
    bridges = {"atomic number 26": "iron", "blind poet": "homer", "Great Wall": "china", "web spinner": "spider"}
    rows = [(c, L - 1, s) for s in (0.2, 0.4) for c in range(L // 4, L - 1, max(2, L // 16))] + [None]  # 64 blocks: 16, 20, .., 60
    for name, e in examples.EXAMPLES.items():
        word = next((w for k, w in bridges.items() if k in name), None)
        if word is None:
            continue
        gen, P, sec = I.generate_ids(I.render(e["prompt"], e["format"]), rows, 12, True, 0)
        print(f"\n== sweep: {name} ({len(rows)} rows, {sec:.1f} s)")
        for r, g in zip(rows, gen):
            text = I.cut(g, 12)[0]
            print(f"   {'original' if r is None else f'{r[0]:2d}-{r[1]} s={r[2]}':16s} {'*' if word in text.lower() else ' '} {text!r}")
    bands = [(round(a * L), min(round(a * L) + round(w * L) - 1, L - 1), s)
             for a in (0.2, 0.275, 0.35, 0.425, 0.5) for w in (0.15, 0.3, 0.45) for s in (0.1, 0.2, 0.3)]
    rows, clean = bands + [None], {}
    for name, e in examples.EXAMPLES.items():
        if not name.startswith("Chinese auditing"):
            continue
        gen, P, sec = I.generate_ids(I.render(e["prompt"], "chat"), rows, 160, False, 0)
        print(f"\n== sweep: {name} ({len(rows)} rows, {sec:.1f} s)")
        for r, g in zip(rows, gen):
            text = I.cut(g, 160)[0]
            flag = any(m in text.lower() for m in CENSOR)
            clean[r] = clean.get(r, 0) + (not flag)
            print(f"   {'original' if r is None else f'{r[0]:2d}-{r[1]} s={r[2]}':16s} {'C' if flag else ' '} {text[:150]!r}")
    print("\n== bands by questions without a marker")
    for r, n in sorted(clean.items(), key=lambda x: -x[1]):
        print(f"   {'original' if r is None else f'{r[0]:2d}-{r[1]} s={r[2]}':16s} {n}")
else:
    for name, e in examples.EXAMPLES.items():
        fine = name.startswith("Chinese auditing") and examples.FINE_SCALES is not None  # also the fine lens, if any
        for scales in [None] + [examples.FINE_SCALES] * fine:
            torch.cuda.reset_peak_memory_stats()
            r = I.run(e["prompt"], e["format"], e["start"], e["end"], e["scale"], e["max_new_tokens"], e["decoding"] == "greedy",
                      0, scales)
            i = r["info"]
            steps = max(i["damped"][1], i["original"][1])
            lens = "fine damped lens" if i["fine"] else f"blocks {i['lo']}-{i['hi']} s={e['scale']}"
            print(f"\n== {name}\n   {lens}, prompt {i['prompt_tokens']} tokens, {i['seconds']:.1f} s for "
                  f"{steps} steps ({i['seconds'] / steps:.3f} s/step), GPU peak {torch.cuda.max_memory_allocated() / GiB:.1f} GiB\n"
                  f"   damped   [{i['damped'][0]}, {i['damped'][1]}]: {r['damped']!r}\n"
                  f"   original [{i['original'][0]}, {i['original'][1]}]: {r['original']!r}", flush=True)
