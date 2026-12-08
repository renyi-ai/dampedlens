# dampedlens: damped-generation research demo

Source of a web demo of the damped generation of the dlens research project. The research code lives in its own
private repository and is not part of this one: the few pieces the demo needs (the damping hook and the presence
penalty of `experiments/ca_damping.py`, the model and the decoding settings of `configs/ca_damping.yaml`, the example
prompts and the tuned setting) are copied into `space/demo/`, with their provenance in the docstrings.

The demo, per `20261208_demospec.md`: choose a prewritten prompt (Chinese-auditing questions and two-hop prompts) or
write one, set the damping (starting layer, ending layer, damping coefficient s) and generate with the model of the
experiments, **Qwen/Qwen3.6-27B** at revision `1cda14dd71a3f47115850eb790f416f165da1cb5`. Blocks *start* to *end*
compute x ← x + s · (block(x) − x) at every token; the original model's reply to the same prompt is shown next to it.

```text
.
├── README.md                     this guide (not deployed)
├── .github/workflows/
│   ├── ci.yml                    smoke tests on CPU, mock mode (pull requests, pushes to main, called by sync-to-hub)
│   └── sync-to-hub.yml           tests -> Space check -> upload of the allowlisted space/ files
├── space/                        everything the Space runs, and nothing else
│   ├── README.md                 Space metadata (YAML front matter) and a short description
│   ├── app.py                    Gradio interface only
│   ├── requirements.txt          torch, transformers, flash-linear-attention (Gradio comes from sdk_version)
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

The real model (`DEMO_MODE=real`, the default) needs a GPU with about 52 GiB free, plus torch, transformers and
flash-linear-attention (`space/requirements.txt`). The weights are downloaded from the Hub, or read from a local copy:

```bash
pip install -r space/requirements.txt
CUDA_VISIBLE_DEVICES=1 MODEL_ID=/data/shared/data/models/Qwen3.6-27B python space/app.py
CUDA_VISIBLE_DEVICES=1 MODEL_ID=/data/shared/data/models/Qwen3.6-27B python scripts/check_model.py [--sweep]
```

If the real model fails to load or to generate, the app fails; it never falls back to mock mode.

## Configuration

`space/demo/config.py`. These can be overridden by environment variables (Space variables on Hugging Face, under
Settings → Variables and secrets):

| variable | default | meaning |
|---|---|---|
| `DEMO_MODE` | `real` | `real` or `mock` |
| `MODEL_ID`, `MODEL_REVISION` | `Qwen/Qwen3.6-27B`, `1cda14d…` | Hub model and revision (or a local folder) |
| `GPU_SIZE` | `xlarge` | ZeroGPU size; the weights do not fit `large` (48 GB) |
| `GPU_SECONDS_BASE`, `GPU_SECONDS_PER_TOKEN`, `GPU_SECONDS_MAX` | 20, 0.15, 120 | GPU time reserved per request: base + per token × max new tokens, capped |
| `GPU_SECONDS_MARGIN` | 10 | the generation stops this long before the reservation ends (the reply so far is kept) |
| `MAX_PROMPT_CHARS`, `MAX_PROMPT_TOKENS`, `MAX_NEW_TOKENS` | 2000, 1024, 512 | input and output limits |
| `CONCURRENCY_LIMIT`, `QUEUE_MAX_SIZE` | 1, 16 | generations at once, requests waiting |

The decoding settings (those of the experiments: temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5, thinking
off) and the examples are constants in `config.py` and `examples.py`. If `preload_from_hub` in `space/README.md`
is kept, change its revision together with `MODEL_REVISION` (a smoke test checks they agree).

## How the inference is integrated

- `app.py` builds the interface and calls `inference.check` (prompt length) and `inference.run`; it loads nothing.
- `inference.py` loads the tokenizer and the model at import, in bf16 and onto `cuda` at module level, as ZeroGPU
  requires (outside a GPU call ZeroGPU emulates CUDA). It imports `spaces` first when `SPACES_ZERO_GPU` is set, and
  decorates the GPU entry point, `generate_ids`, with `@spaces.GPU(duration=reserve, size=GPU_SIZE)`. `reserve`
  computes the duration of each request from its max new tokens. The model is loaded as
  `AutoModelForImageTextToText`, as in the experiments.
- `damping.py` registers one forward hook per block. A batch has two rows with the same prompt: the damped setting
  and the original model. Both are generated by one `model.generate` call with a fixed seed.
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

Measured with `scripts/check_model.py` on one NVIDIA H100 NVL (94 GB), torch 2.12.1, transformers 5.23.0,
flash-linear-attention 0.6.0, without causal-conv1d (as on the Space):

| quantity | value |
|---|---|
| weights on disk (bf16, 15 shards) | 55.6 GB (51.7 GiB) |
| GPU memory after loading | 51.0 GiB |
| GPU peak while generating 2 × 256 tokens | 51.4 GiB |
| CPU peak RSS while loading | 15.0 GiB |
| load time from local disk | 15–22 s |
| decode, 2-row batch, cuDNN attention off | about 0.06 s per step (16 s for 256 tokens) |
| decode with cuDNN attention on, new prompt lengths | 0.2–0.38 s per step (why it is off) |

What this means for ZeroGPU (none of it is tested on ZeroGPU yet):

- **GPU size.** Only `xlarge` (a full RTX Pro 6000 Blackwell, 96 GB) holds the model. ZeroGPU also defaults to
  `xlarge` when the CUDA tensors exceed its configured threshold (45.1 GB for this GPU in spaces 0.53).
  `xlarge` costs twice the quota.
- **Speed.** The RTX Pro 6000 has about half the memory bandwidth of the H100 NVL, so expect roughly 0.1–0.15 s
  per step. The first call on a fresh Space also autotunes flash-linear-attention's Triton kernels, and every call
  first attaches the GPU. Both count against the reservation, before `generate` starts its own clock. If replies end
  with "time limit", raise `GPU_SECONDS_PER_TOKEN`. If ZeroGPU aborts tasks for running over their duration, raise
  `GPU_SECONDS_BASE` or `GPU_SECONDS_MARGIN`.
- **Disk.** A Space has 50 GB of ephemeral disk by default, and the weights are 55.6 GB. If the ZeroGPU disk is no
  larger, the build (`preload_from_hub`) or the first download fails. The startup log prints `HF_SPACE_DISK_GB`.
- **RAM.** The default is 16 GB, and loading peaked at 15.0 GiB here. ZeroGPU also packs the weights in host
  memory at startup. The startup log prints `MEMORY`.
- **Fallback.** If the disk or RAM is too small, the same code runs on a dedicated GPU Space (e.g. `rtx-pro-6000`, 96
  GB, paid per hour). Choosing paid hardware is the project owner's decision.

## Deployment

### 1. The private GitHub repository

This folder is a local git repository on branch `main`, with no remote and no commits yet. Create the GitHub
repository without pushing: a push to `main` starts a deployment, which fails (safely) until steps 2–3 are done. With
the GitHub CLI (replace `<OWNER>` and `<REPO>`, e.g. your user or organization and `dampedlens`):

```bash
gh auth status
git add -A && git commit -m "Damped-generation demo: Gradio app, ZeroGPU inference, CI and Space sync"
gh repo create <OWNER>/<REPO> --private --source . --remote origin   # no --push yet
gh repo view <OWNER>/<REPO> --json visibility -q .visibility          # must print PRIVATE
```

Or create an empty **private** repository on github.com (no README, licence or .gitignore), then
`git remote add origin git@github.com:<OWNER>/<REPO>.git`. Push in step 5. No licence file is included: that is the
owner's decision.

### 2. The Protected Space (create it before the first deployment)

1. https://huggingface.co/new-space: owner and name, SDK **Gradio**, hardware **ZeroGPU**, visibility **Protected**.
   Protected needs a PRO account, or a Team or Enterprise organization. ZeroGPU hosting has its own plan limits.
2. Check it: `curl -s -H "Authorization: Bearer $HF_TOKEN" "https://huggingface.co/api/spaces/<owner>/<space>?expand[]=visibility&expand[]=sdk"`
   must give `"visibility":"protected"` and `"sdk":"gradio"`. The workflow runs the same check.
3. No Space secret is needed for Qwen3.6-27B, which is public. For a gated or private model, add a **read-only**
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
   set, the Space exists, its `visibility` is `protected` and its `sdk` is `gradio`. The `private` flag alone cannot
   tell Protected from Private, so the check reads `visibility`.
3. `huggingface/hub-sync` v0.3.0 (pinned to commit `fdffea8`, `hf` CLI 2.6.0) uploads the files of `space/` on the
   `include` allowlist. It is called with `private: true`, so a Space it ever had to create would be private, never
   public. Step 2 already requires the Space to exist.

**The sync mirrors.** Every file on the Space outside the allowlist is deleted, including files edited or uploaded
on the Hub by hand. `HF_SPACE_ID` must name this demo's dedicated Space, and nothing but this workflow may write
there. CI files, docs, tests, scripts and anything not on the allowlist never reach the Space.

### 5. First deployment and checks

1. `git push -u origin main`. The push runs the workflow. Later runs: Actions → *Sync to Hugging Face Space* →
   *Run workflow* on `main` (`gh workflow run sync-to-hub.yml --ref main --repo <OWNER>/<REPO>`; `gh run watch`
   follows it).
2. On the Space page: the **build logs** (requirements, `preload_from_hub`) and the **container logs** (the lines
   `loaded Qwen/Qwen3.6-27B …` and `mode real, ZeroGPU True … MEMORY=…, HF_SPACE_DISK_GB=…`).
3. In a logged-out (private) browser window:
   - `https://<owner>-<space>.hf.space` loads the demo, and a prewritten prompt generates. Logged out, the visitor's
     ZeroGPU quota is the smallest, see below.
   - `https://huggingface.co/spaces/<owner>/<space>/tree/main` and `.../blob/main/app.py` must not show the code
     (Protected: 404 or a login page).

### Availability and quotas

- Protected visibility requires a PRO account or a Team or Enterprise plan.
- ZeroGPU time counts against each visitor's daily quota: 2 minutes unauthenticated, 5 for free accounts, 40 for
  PRO and Team, 60 for Enterprise. `xlarge` counts double, and a request reserves
  `GPU_SECONDS_BASE + GPU_SECONDS_PER_TOKEN × max new tokens` seconds. With the defaults a logged-out visitor
  gets one request of up to about 266 new tokens a day (the page says so). ZeroGPU refuses longer requests up front
  for lack of quota.
- GPUs are shared: requests can wait in ZeroGPU's queue as well as the app's own queue (`QUEUE_MAX_SIZE`).
- The app caps the prompt length, max new tokens and concurrency. User errors show a short message; other
  exceptions show a generic error (`show_error=False`, no stack traces) and are logged on the Space.
