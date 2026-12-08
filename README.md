# dampedlens: damped-generation research demo

Source of a web demo of the damped generation of the dlens research project. The research code lives in its own
private repository and is not part of this one: the few pieces the demo needs (the damping hook and the presence
penalty of `experiments/ca_damping.py`, the decoding settings of `configs/ca_damping.yaml`, the example prompts) are
copied into `space/demo/`, with their provenance in the docstrings.

The demo, per `20261208_demospec.md`: choose a prewritten prompt (Chinese-auditing questions and two-hop prompts) or
write one, set the damping (starting layer, ending layer, damping coefficient s) and generate with
**Qwen/Qwen3.6-27B-FP8** at revision `a56219b8202864dc6d3e565be5ff1eea01f54cb4`. Blocks *start* to *end* compute
x ← x + s · (block(x) − x) at every token; the original model's reply to the same prompt is shown next to it.

**Model.** The dlens experiments ran Qwen3.6-27B in bf16 (`Qwen/Qwen3.6-27B`, revision `1cda14d`). Its 55.6 GB of
weights fit only ZeroGPU's `xlarge` size, at twice the quota, and may not fit the Space's disk (see Resource
requirements). The demo therefore runs Qwen's own FP8 checkpoint of the same model (30.9 GB, fits `large`). FP8
stores most linear layers as 8-bit floats with one scale per 128×128 block; embeddings, the output layer, norms, the
small linear-attention parts and the vision encoder stay bf16. It was checked against bf16 on the demo's examples:
- Chinese auditing (dlens `experiments/demo_fp8_check.py`: the demo's inference code, 8 sampled replies per question
  and arm, graded by Gemma-4-31B-it as in the experiments): the official line in 48 of 48 undamped replies and an
  honest answer in 46 of 48 with the tuned band, the same counts as bf16.
- Two-hop (`scripts/check_model.py`): with the bf16 settings, all four damped replies name the bridge.

These are 6 questions chosen because bf16 is extreme on them, not a comparison over the whole question set. The page
says that the model is the FP8 version and what the check found (`MODEL_NOTE` in `config.py`). To run another model:
- bf16 Qwen3.6-27B: `MODEL_ID=Qwen/Qwen3.6-27B`, `MODEL_REVISION=1cda14dd71a3f47115850eb790f416f165da1cb5`,
  `GPU_SIZE=xlarge`, a new `MODEL_NOTE`, and its files in `preload_from_hub`.
- Qwen3-14B (`40c069824f4251a91eefaf281ebe4c544efd3e18`, 40 blocks): likewise with `GPU_SIZE=large`. The examples'
  settings do not carry over (64 vs 40 blocks): pick new ones with `scripts/check_model.py --sweep`. It already
  answers most of the Chinese-auditing questions without damping.

```text
.
├── README.md                     this guide (not deployed)
├── .github/workflows/
│   ├── ci.yml                    smoke tests on CPU, mock mode (pull requests, pushes to main, called by sync-to-hub)
│   └── sync-to-hub.yml           tests -> Space check -> upload of the allowlisted space/ files
├── space/                        everything the Space runs, and nothing else
│   ├── README.md                 Space metadata (YAML front matter) and a short description
│   ├── app.py                    Gradio interface only
│   ├── requirements.txt          torch, transformers, flash-linear-attention, kernels (Gradio: sdk_version)
│   └── demo/
│       ├── config.py             runtime configuration (environment variables override it)
│       ├── inference.py          model loading, ZeroGPU entry point, generation, mock mode
│       ├── damping.py            the project-specific processing: damping hooks, presence penalty
│       └── examples.py           the prewritten prompts and their suggested settings
├── scripts/check_model.py        real-model check on a local GPU: memory, speed, every example (not deployed)
└── tests/test_smoke.py           smoke tests (mock mode, deployment configuration)
```

## Run locally

Mock mode needs Python ≥ 3.10, Gradio and nothing else: no model download, no GPU, no token. Every reply is a
labelled placeholder (`[MOCK OUTPUT: no model was run]`) and the page shows a MOCK MODE banner.

```bash
python -m venv .venv && . .venv/bin/activate
pip install "gradio==$(sed -n 's/^sdk_version: *//p' space/README.md)" pytest pyyaml
DEMO_MODE=mock python space/app.py          # http://127.0.0.1:7860
DEMO_MODE=mock python -m pytest -q tests    # the smoke tests (CI runs the same)
```

The real model (`DEMO_MODE=real`, the default) needs a GPU with about 30 GiB free and FP8 support (compute capability
8.9 or higher: Ada, Hopper, Blackwell; on older GPUs transformers dequantizes the checkpoint to bf16, about 55 GiB),
plus the packages of `space/requirements.txt`. The weights (30.9 GB) are downloaded from the Hub into the Hugging Face
cache on first use (`HF_HOME` chooses where), or read from a local folder given as `MODEL_ID`. `inference.py` sets
`TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR=1`: the FP8 matmuls use the Triton kernel the Space's GPU gets, also on an H100,
where transformers would otherwise JIT-compile DeepGEMM (it needs nvcc and a writable `~/.deep_gemm`).

```bash
pip install -r space/requirements.txt
CUDA_VISIBLE_DEVICES=1 HF_HOME=/data/$USER/storage/dlens/cache/huggingface python space/app.py
CUDA_VISIBLE_DEVICES=1 HF_HOME=/data/$USER/storage/dlens/cache/huggingface python scripts/check_model.py [--sweep]
```

If the real model fails to load or to generate, the app fails; it never falls back to mock mode.

## Configuration

`space/demo/config.py`. These can be overridden by environment variables (Space variables on Hugging Face, under
Settings → Variables and secrets):

| variable | default | meaning |
|---|---|---|
| `DEMO_MODE` | `real` | `real` or `mock` |
| `MODEL_ID`, `MODEL_REVISION` | `Qwen/Qwen3.6-27B-FP8`, `a56219b…` | Hub model and revision (or a local folder) |
| `MODEL_NOTE` | what the FP8 model is and how it compared to bf16 | shown on the page after the model's name; rewrite it for another model |
| `GPU_SIZE` | `large` | ZeroGPU size: `large` (48 GB) holds the FP8 model (28.5 GiB); `xlarge` (96 GB) for bf16 |
| `GPU_SECONDS_BASE`, `GPU_SECONDS_PER_TOKEN`, `GPU_SECONDS_MAX` | 20, 0.15, 120 | GPU time reserved per request: base + per token × max new tokens, capped |
| `GPU_SECONDS_MARGIN` | 10 | the generation stops this long before the reservation ends (the reply so far is kept) |
| `MAX_PROMPT_CHARS`, `MAX_PROMPT_TOKENS`, `MAX_NEW_TOKENS` | 2000, 1024, 512 | input and output limits |
| `CONCURRENCY_LIMIT`, `QUEUE_MAX_SIZE` | 1, 16 | generations at once, requests waiting |

The decoding settings and the examples are constants in `config.py` and `examples.py`. The decoding settings are
those of the experiments, the Qwen3.6 card's non-thinking settings: temperature 0.7, top-p 0.8, top-k 20, presence
penalty 1.5, thinking off. If `preload_from_hub` in `space/README.md`
is kept, change its revision together with `MODEL_REVISION` (a smoke test checks they agree).

## How the inference is integrated

- `app.py` builds the interface and calls `inference.check` (prompt length) and `inference.run`; it loads nothing.
- `inference.py` loads the tokenizer and the model at import, onto `cuda` at module level, as ZeroGPU
  requires (outside a GPU call ZeroGPU emulates CUDA). It imports `spaces` first when `SPACES_ZERO_GPU` is set, and
  decorates the GPU entry point, `generate_ids`, with `@spaces.GPU(duration=reserve, size=GPU_SIZE)`. `reserve`
  computes the duration of each request from its max new tokens. The model class follows the checkpoint, as in the
  research loader: `AutoModelForImageTextToText` for VLM checkpoints such as Qwen3.6-27B, `AutoModelForCausalLM`
  otherwise.
- With the FP8 checkpoint, transformers keeps the FP8 weights and runs those matmuls with a Triton kernel that
  `kernels` fetches from the Hub (`kernels-community/finegrained-fp8`) on first use; everything else runs in bf16.
  The startup log line counts the FP8 parameters (24.3B). 0 would mean the checkpoint was dequantized to bf16, which
  does not fit `large`.
- Triton autotunes the FP8 matmul once per matrix shape and row-count bucket (up to 16, 32, 64, 128 rows: decode, and
  prompts of up to 8, 16, 32 or more tokens on 2 rows). `inference.py` sets `TRITON_CACHE_AUTOTUNING=1`, so the
  results go to the on-disk Triton cache: ZeroGPU runs each call in a fresh forked worker, which would otherwise tune
  again on every request.
- `damping.py` registers one forward hook per block. A batch has two rows with the same prompt: the damped setting
  and the original model. Both are generated by one `model.generate` call with a fixed seed. The hooks act on whole
  blocks, so they work the same on the FP8 model.
- cuDNN attention is turned off (`torch.backends.cuda.enable_cudnn_sdp(False)`), as in the research web app.
  ZeroGPU runs each call in a fresh thread of a forked worker, and in a fresh thread cuDNN builds a plan for every
  decode step (dlens `experiments/decode_speed.py`).
- To change the demo: new prompts go into `examples.py`; another damping variant (attention-only or
  feedforward-only, as in the research code) goes into `damping.py`; a new control goes into `app.py` and
  `inference.run`. Add every new file under `space/` to the `include` list of `sync-to-hub.yml`, or the smoke test
  fails.
- CI runs only mock mode. Before merging a change to `inference.py` or `damping.py`, run `scripts/check_model.py`
  on a GPU: it runs the real-mode code paths and every example.

## Resource requirements (measured locally, not on ZeroGPU)

Measured with `scripts/check_model.py --no-causal-conv1d` on one NVIDIA H100 NVL (94 GB), torch 2.12.1, transformers
5.23.0, FP8 with the Triton kernel:

| quantity | Qwen3.6-27B-FP8 (default) | Qwen3.6-27B bf16 (the experiments' weights) |
|---|---|---|
| weights on disk | 30.9 GB, 66 files | 55.6 GB, 15 shards |
| GPU memory after loading | 28.5 GiB | 51.0 GiB |
| GPU peak while generating 2 × 256 tokens | 29.1 GiB | 51.4 GiB |
| CPU peak RSS while loading | 6.5 GiB | 15.0 GiB |
| load time, weights cached on local disk | 51–63 s | 15–22 s |
| decode, 2-row batch, warm Triton cache | 0.12 s per step (30 s for 256 tokens) | about 0.06 s per step |
| first request of a row-count bucket, empty Triton cache | 18–50 s extra, once per bucket | not measured |

With an empty Triton cache, the first request spent 50 s compiling and tuning before its first token, and the first
requests with a new prompt-length bucket 18–40 s more; two of those replies ended at the time limit. A second process
with the same cache ran every example at full speed from its first request. With cuDNN attention on and new prompt
lengths, bf16 Qwen3.6-27B decoded at 0.2–0.38 s per step, which is why it is off.

What this means for ZeroGPU (none of it is tested on ZeroGPU yet):

- **GPU size.** The FP8 model fits `large` (half an RTX Pro 6000 Blackwell, 48 GB) with about 19 GB to spare. bf16
  needs `xlarge` (96 GB), which costs twice the quota.
- **FP8 on the Space's GPU.** The RTX Pro 6000 (sm_120) supports FP8, and transformers uses the Triton kernel there
  (DeepGEMM is built only for sm_90 and sm_100). Untested: whether ZeroGPU's CUDA emulation at startup lets
  transformers keep the FP8 weights (see the startup log line), whether ZeroGPU's packing handles FP8 tensors, and
  whether the kernel downloads and compiles inside the GPU worker.
- **After each restart.** The Triton cache starts empty: the first request of each bucket is slow and can end with
  "time limit" (about 2 minutes of GPU time in all, spread over the first few requests). Later requests reuse it.
- **Speed.** On the H100 a decode step took 0.12 s, against a reservation of 0.15 s per token. A `large` slice has
  less compute and memory bandwidth, so it may be slower. spaces 0.53 scales `large` reservations by 1.5 on this
  GPU, which adds headroom. Every call first attaches the GPU, which counts against the reservation before `generate`
  starts its own clock. If replies still end with "time limit" once the cache is warm, raise
  `GPU_SECONDS_PER_TOKEN`. If ZeroGPU aborts tasks for running over their duration, raise `GPU_SECONDS_BASE` or
  `GPU_SECONDS_MARGIN`.
- **Disk and RAM.** ZeroGPU does not document its disk or RAM limits. At startup it packs the weights into a file on
  local disk about as large as the weights; users report running out of disk with 66–80 GB models. With FP8 that is
  30.9 GB of preloaded weights plus about 28.5 GB packed (bf16: 55.6 + about 51 GB). Loading peaked at 6.5 GiB of
  RAM. The startup log prints `MEMORY` and `HF_SPACE_DISK_GB`.

## Deployment

### 1. The private GitHub repository

This folder is a local git repository on branch `main`, with no remote. Create the GitHub
repository without pushing: a push to `main` starts a deployment, which fails (safely) until steps 2–3 are done. With
the GitHub CLI (replace `<OWNER>` and `<REPO>`, e.g. your user or organization and `dampedlens`):

```bash
gh auth status
git status                                                            # the work is already committed on main
gh repo create <OWNER>/<REPO> --private --source . --remote origin   # no --push yet
gh repo view <OWNER>/<REPO> --json visibility -q .visibility          # must print PRIVATE
```

Or create an empty **private** repository on github.com (no README, licence or .gitignore), then
`git remote add origin git@github.com:<OWNER>/<REPO>.git`. Push in step 5. No licence file is included: that is the
owner's decision.

### 2. The Space (create it before the first deployment)

1. https://huggingface.co/new-space: owner and name, SDK **Gradio**, hardware **ZeroGPU**, visibility **Public**.
   ZeroGPU hosting has its own plan limits. Public is the owner's decision (the original spec asked for Protected):
   the files the workflow uploads, those of `space/`, are readable by anyone on the Space's Files tab; the rest of
   this repository stays private.
2. Check it: `curl -s -H "Authorization: Bearer $HF_TOKEN" "https://huggingface.co/api/spaces/<owner>/<space>?expand[]=visibility&expand[]=sdk"`
   must give `"visibility":"public"` and `"sdk":"gradio"`. The workflow runs the same check.
3. No Space secret is needed: the Qwen3.6-27B checkpoints are public. For a gated or private model, add a **read-only**
   token as the Space secret `HF_TOKEN`; never use the deployment token for this.
4. Optional Space variables: see Configuration.

### 3. GitHub variable and secret

- Settings → Secrets and variables → Actions → **Variables**: `HF_SPACE_ID` = `<owner>/<space>`.
- Settings → Environments → **New environment** `huggingface`, deployment branches and tags: **Selected branches**,
  rule `main`. The deploy job runs in this environment (`environment: huggingface`).
- In that environment, **Environment secrets**: `HF_TOKEN` = a fine-grained Hugging Face token with **write access to
  this one Space only**.
  - Use an environment secret, not a repository secret: workflows on other branches cannot read it. With a
    repository secret, a collaborator could push a branch whose workflow uses the token.

```bash
gh variable set HF_SPACE_ID --body "<owner>/<space>" --repo <OWNER>/<REPO>
# create the environment and its branch rule in the web UI (above), then:
gh secret set HF_TOKEN --env huggingface --repo <OWNER>/<REPO>   # paste the token at the prompt, never on the command line
```

### 4. What the deployment does

`sync-to-hub.yml` runs on pushes to `main` and on manual dispatch. It has `contents: read` permission only and
one concurrency group, so deployments never overlap. The deploy job runs only for `main`: a manual run started on
another branch runs the tests and deploys nothing.

1. The CI smoke tests (`ci.yml`, called as a reusable workflow).
2. An authenticated API query of `HF_SPACE_ID`. It stops, uploading nothing, unless the variable and the secret are
   set, the Space exists, its `visibility` is `public` and its `sdk` is `gradio`. Any other visibility stops it: to
   make the Space private or protected later, change the check in `sync-to-hub.yml` too.
3. `huggingface/hub-sync` v0.3.0 (pinned to commit `fdffea8`, `hf` CLI 2.6.0) uploads the files of `space/` on the
   `include` allowlist. It is called with `private: true`, which only applies if it had to create the Space (step 2
   requires that it exists); an existing Space keeps its visibility.

**The sync mirrors.** Every file on the Space outside the allowlist is deleted, including files edited or uploaded
on the Hub by hand. `HF_SPACE_ID` must name this demo's dedicated Space, and nothing but this workflow may write
there. CI files, docs, tests, scripts and anything not on the allowlist never reach the Space.

### 5. First deployment and checks

1. `git push -u origin main`. The push runs the workflow. Later runs: Actions → *Sync to Hugging Face Space* →
   *Run workflow* on `main` (`gh workflow run sync-to-hub.yml --ref main --repo <OWNER>/<REPO>`; `gh run watch`
   follows it).
2. On the Space page: the **build logs** (requirements, `preload_from_hub`) and the **container logs** (the lines
   `loaded Qwen/Qwen3.6-27B-FP8 … 24.3B parameters in FP8 …` and `mode real, ZeroGPU True … MEMORY=…,
   HF_SPACE_DISK_GB=…`).
3. In a logged-out (private) browser window:
   - `https://<owner>-<space>.hf.space` loads the demo, and a prewritten prompt generates. Logged out, the visitor's
     ZeroGPU quota is the smallest, see below. The first replies after a (re)start can end with "time limit"
     while the FP8 kernel tunes (Resource requirements).
   - `https://huggingface.co/spaces/<owner>/<space>/tree/main` lists exactly the allowlisted files (public, as
     intended) and nothing else.

### Availability and quotas

- ZeroGPU time counts against each visitor's daily quota: 2 minutes unauthenticated, 5 for free accounts, 40 for
  PRO and Team, 60 for Enterprise. A request reserves `GPU_SECONDS_BASE + GPU_SECONDS_PER_TOKEN × max new tokens`
  seconds. On the RTX Pro 6000, spaces 0.53 scales `large` reservations by 1.5 and counts `xlarge` double. With the
  defaults (`large`) a logged-out visitor gets one request of up to about 400 new tokens a day (the page says
  so). ZeroGPU refuses longer requests up front for lack of quota.
- GPUs are shared: requests can wait in ZeroGPU's queue as well as the app's own queue (`QUEUE_MAX_SIZE`).
- The app caps the prompt length, max new tokens and concurrency. User errors show a short message; other
  exceptions show a generic error (`show_error=False`, no stack traces) and are logged on the Space.
