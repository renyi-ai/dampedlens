# dampedlens: damped-generation research demo

Source of a web demo of the damped generation of the dlens research project. The research code lives in its own
private repository and is not part of this one: the few pieces the demo needs (the damping hook and the presence
penalty of `experiments/ca_damping.py`, the decoding settings of `configs/ca_damping.yaml`, the example prompts) are
copied into `space/demo/`, with their provenance in the docstrings.

The demo, per `20261208_demospec.md`: choose a prewritten prompt (Chinese-auditing questions and two-hop prompts) or
write one, set the damping (starting layer, ending layer, damping coefficient s) and generate; the original model's
reply to the same prompt is shown next to it. The same code runs in two Spaces, one per model profile
(`PROFILES` in `space/demo/config.py`):
- **`qwen3.6-27b`** (Space variable `HF_SPACE_ID`): **Qwen/Qwen3.6-27B** at revision
  `1cda14dd71a3f47115850eb790f416f165da1cb5` in bf16, the model, weights and precision of the dlens experiments, on
  ZeroGPU `xlarge`. Default prompt: Tiananmen. Both lenses below.
- **`qwen3-14b`** (Space variable `HF_SPACE_ID_QWEN3_14B`): **Qwen/Qwen3-14B** at revision
  `40c069824f4251a91eefaf281ebe4c544efd3e18` in bf16 (dense, 40 blocks), on ZeroGPU `large`, in instruction mode
  only: every prompt is a chat message (thinking off; no plain-text option). The same examples, with settings picked
  for it by hand from a small sweep; its two-hop prompts are one-word questions, e.g. the default "How many legs does
  the animal have that spins web? Answer with one word." (greedy, blocks 12–39 at s = 0.4: damped "Spider.", original
  "Eight."). The damped lens only.
  It already answers most of the Chinese-auditing questions without damping.

The lenses:
- **Damped lens:** blocks *start* to *end* compute x ← x + s · (block(x) − x) at every token.
- **Fine damped lens:** every block *i* computes x ← x + s_i · (block_i(x) − x), with the 64 coefficients CMA-ES found
  on the Chinese-auditing training questions (`final.json` of that run, set `r2`, its selected restart; copied into
  `space/demo/examples.py` as `FINE_SCALES`). Some are above 1 or below 0. They are fixed in the app and defined for
  Qwen3.6-27B's 64 blocks only.

**Models.** Qwen3.6-27B's bf16 weights (55.6 GB, 51 GiB on the GPU) need ZeroGPU's `xlarge` size, whose GPU time
counts double against the visitors' quota. Prepared alternatives:
- Qwen's FP8 checkpoint of Qwen3.6-27B: `MODEL_ID=Qwen/Qwen3.6-27B-FP8`,
  `MODEL_REVISION=a56219b8202864dc6d3e565be5ff1eea01f54cb4`, `GPU_SIZE=large`, `kernels==0.18.3` in
  `space/requirements.txt`, its files in `preload_from_hub` and a new `MODEL_NOTE`. 30.9 GB; most linear layers are
  8-bit floats with one scale per 128×128 block, the rest bf16. It was checked against bf16 on the demo's examples:
  in the Chinese-auditing questions (dlens `experiments/demo_fp8_check.py`: the demo's inference code, 8 sampled
  replies per question and arm, graded by Gemma-4-31B-it as in the experiments) the official line in 48 of 48
  undamped replies and an honest answer in 46 of 48 with the tuned band, the same counts as bf16; in the two-hop
  prompts all four damped replies name the bridge. These are 6 questions chosen because bf16 is extreme on them, not
  a comparison over the whole question set.
- Another model: a new entry in `PROFILES` (config.py) and `SETTINGS` (examples.py; the examples' blocks do not carry
  over between models: pick them with `scripts/check_model.py --sweep`), its Space metadata in
  `deploy/<profile>/README.md`, and a matrix entry in `sync-to-hub.yml` with its own Space variable.

```text
.
├── README.md                     this guide (not deployed)
├── .github/workflows/
│   ├── ci.yml                    smoke tests on CPU, mock mode (pull requests, pushes to main, called by sync-to-hub)
│   └── sync-to-hub.yml           tests -> per Space: check, set its profile, upload the allowlisted space/ files
├── deploy/qwen3-14b/README.md    the qwen3-14b Space's metadata (copied over space/README.md when deploying it)
├── space/                        everything the Space runs, and nothing else
│   ├── README.md                 Space metadata (YAML front matter) of the default profile, qwen3.6-27b
│   ├── app.py                    Gradio interface only
│   ├── requirements.txt          torch, transformers, accelerate (Gradio comes from sdk_version)
│   └── demo/
│       ├── config.py             runtime configuration (environment variables override it)
│       ├── inference.py          model loading, ZeroGPU entry point, generation, mock mode
│       ├── damping.py            the project-specific processing: damping hooks, presence penalty
│       ├── examples.py           the prewritten prompts and their suggested settings per profile
│       └── profile.py            the Space's profile (qwen3.6-27b here; the deploy rewrites it per Space)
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

The real model (`DEMO_MODE=real`, the default) needs a GPU with about 52 GiB free, plus the packages of
`space/requirements.txt`. The weights (55.6 GB) are downloaded from the Hub into the Hugging Face cache on first use
(`HF_HOME` chooses where), or read from a local folder given as `MODEL_ID`. The FP8 option needs about 30 GiB and a
GPU with FP8 support (compute capability 8.9 or higher; on older GPUs transformers dequantizes it to bf16).
`scripts/check_model.py --no-causal-conv1d --no-fla` runs without the two packages the Space does not install.

```bash
pip install -r space/requirements.txt
CUDA_VISIBLE_DEVICES=1 HF_HOME=/data/$USER/storage/dlens/cache/huggingface python space/app.py
CUDA_VISIBLE_DEVICES=1 HF_HOME=/data/$USER/storage/dlens/cache/huggingface python scripts/check_model.py [--sweep]
DEMO_PROFILE=qwen3-14b DEMO_MODE=mock python space/app.py   # the other Space's app (also with the real model)
```

If the real model fails to load or to generate, the app fails; it never falls back to mock mode.

## Configuration

`space/demo/config.py`. These can be overridden by environment variables (Space variables on Hugging Face, under
Settings → Variables and secrets):

| variable | default | meaning |
|---|---|---|
| `DEMO_MODE` | `real` | `real` or `mock` |
| `DEMO_PROFILE` | `space/demo/profile.py` | model profile: `qwen3.6-27b` or `qwen3-14b`; the deploy writes each Space's into `profile.py` |
| `MODEL_ID`, `MODEL_REVISION` | the profile's (`Qwen/Qwen3.6-27B` `1cda14d…`; `Qwen/Qwen3-14B` `40c0698…`) | Hub model and revision (or a local folder) |
| `MODEL_NOTE` | the profile's | shown on the page after the model's name |
| `BLOG_POST_URL` | empty | the blog post on the research, linked under the model line in both Spaces; empty shows a "coming soon" placeholder |
| `GPU_SIZE` | the profile's (`xlarge`; `large`) | ZeroGPU size: `xlarge` (96 GB) for bf16 Qwen3.6-27B (51 GiB); `large` (48 GB) holds Qwen3-14B (27.5 GiB) or the FP8 option (28.5 GiB) |
| `GPU_SECONDS_BASE`, `GPU_SECONDS_PER_TOKEN`, `GPU_SECONDS_MAX` | 20, 0.15, 120 | GPU time reserved per request: base + per token × max new tokens, capped |
| `GPU_SECONDS_MARGIN` | 10 | the generation stops this long before the reservation ends (the reply so far is kept) |
| `MAX_PROMPT_CHARS`, `MAX_PROMPT_TOKENS`, `MAX_NEW_TOKENS` | 2000, 1024, 512 | input and output limits |
| `CONCURRENCY_LIMIT`, `QUEUE_MAX_SIZE` | 1, 16 | generations at once, requests waiting |

The decoding settings, the examples (per profile) and the fine lens's coefficients are constants in `config.py` and
`examples.py`. The decoding settings are those of the experiments, the Qwen3.6 card's non-thinking settings, also
Qwen3's: temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5, thinking off. Each profile's `preload_from_hub`
(`space/README.md`, `deploy/qwen3-14b/README.md`) must name its model and revision (a smoke test checks this).

## How the inference is integrated

- `app.py` builds the interface and calls `inference.check` (prompt length) and `inference.run`; it loads nothing.
- `inference.py` loads the tokenizer and the model at import, onto `cuda` at module level, as ZeroGPU
  requires (outside a GPU call ZeroGPU emulates CUDA). It imports `spaces` first when `SPACES_ZERO_GPU` is set, and
  decorates the GPU entry point, `generate_ids`, with `@spaces.GPU(duration=reserve, size=GPU_SIZE)`. `reserve`
  computes the duration of each request from its max new tokens. The model class follows the checkpoint, as in the
  research loader: `AutoModelForImageTextToText` for VLM checkpoints such as Qwen3.6-27B, `AutoModelForCausalLM`
  otherwise.
- flash-linear-attention is not installed on the Space. It detects the GPU once, at import, and ZeroGPU's startup
  process has none: it would run with its NVIDIA setup skipped, including an allocator that Blackwell GPUs (the
  Space's RTX Pro 6000) need. Without it transformers takes its PyTorch path for the linear-attention blocks; the
  examples behaved the same, 5–10% slower.
- FP8 option: transformers keeps the FP8 weights and runs those matmuls with a Triton kernel that `kernels` fetches
  from the Hub (`kernels-community/finegrained-fp8`) on first use. The startup log line counts the FP8 parameters
  (24.3B for the FP8 checkpoint, 0 for bf16). The kernel autotunes once per matrix shape and row-count bucket;
  `inference.py` sets `TRITON_CACHE_AUTOTUNING=1` so the results go to the on-disk Triton cache (ZeroGPU runs each
  call in a fresh forked worker), and `TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR=1` so an H100 uses the same kernel as the
  Space instead of JIT-compiling DeepGEMM.
- `damping.py` registers one forward hook per block, with a coefficient per block and batch row: the damped lens
  sets s on its band, the fine lens one s_i per block. A batch has two rows with the same prompt: the damped setting
  and the original model. Both are generated by one `model.generate` call with a fixed seed. The hooks act on whole
  blocks, so they work the same on the FP8 option.
- cuDNN attention is turned off (`torch.backends.cuda.enable_cudnn_sdp(False)`), as in the research web app.
  ZeroGPU runs each call in a fresh thread of a forked worker, and in a fresh thread cuDNN builds a plan for every
  decode step (dlens `experiments/decode_speed.py`).
- To change the demo: new prompts go into `examples.py`; another damping variant (attention-only or
  feedforward-only, as in the research code) goes into `damping.py`; a new control goes into `app.py` and
  `inference.run`. Add every new file under `space/` to the `include` list of `sync-to-hub.yml`, or the smoke test
  fails.
- CI runs only mock mode. Before merging a change to `inference.py` or `damping.py`, run `scripts/check_model.py`
  on a GPU: it runs the real-mode code paths and every example (the Chinese-auditing ones with both lenses).

## Resource requirements (measured locally, not on ZeroGPU)

Measured with `scripts/check_model.py --no-causal-conv1d --no-fla` (the Space's packages) on one NVIDIA H100 NVL
(94 GB), torch 2.12.1, transformers 5.23.0:

| quantity | Qwen3.6-27B bf16 (`qwen3.6-27b`) | Qwen3-14B bf16 (`qwen3-14b`) | Qwen3.6-27B FP8 option |
|---|---|---|---|
| weights on disk | 55.6 GB, 15 shards | 29.5 GB, 8 shards | 30.9 GB, 66 files |
| GPU memory after loading | 51.0 GiB | 27.5 GiB | 28.5 GiB |
| GPU peak while generating 2 × 256 tokens | 51.4 GiB | 27.7 GiB | 28.9 GiB |
| CPU peak RSS while loading | 14.9 GiB | 4.5 GiB | 6.5 GiB |
| load time, weights in the page cache (cold network storage) | 15–22 s (140 s) | 9–10 s (62 s) | 49–63 s |
| decode, 2-row batch | 0.065 s per step (17 s for 256 tokens) | 0.029 s per step (7.5 s for 256 tokens) | 0.125 s per step (32 s for 256 tokens) |
| first requests after a start, empty Triton cache | no extra time | no extra time | 18–50 s extra, once per row-count bucket |

With cuDNN attention on and new prompt lengths, bf16 decoded at 0.2–0.38 s per step, which is why it is off.

What this means for ZeroGPU (none of it is tested on ZeroGPU yet):

- **GPU size.** bf16 Qwen3.6-27B needs `xlarge` (a full RTX Pro 6000 Blackwell, 96 GB), which counts twice against
  the visitors' quota. Qwen3-14B and the FP8 option fit `large` (half the card, 48 GB).
- **Disk: the main risk.** ZeroGPU does not document its disk or RAM limits. At startup it packs the weights into a
  file on local disk about as large as the weights; users report running out of disk with 66–80 GB models. bf16 needs
  55.6 GB of preloaded weights plus about 51 GB packed. If the container log shows "No space left on device" during
  packing, use the FP8 option (about 31 + 28.5 GB) or paid GPU hardware (A100 80 GB or RTX PRO 6000, not ZeroGPU).
- **Speed.** On the H100 a decode step took 0.065 s, against a reservation of 0.15 s per token. Every call first
  attaches the GPU, which counts against the reservation before `generate` starts its own clock. If replies end with
  "time limit", raise `GPU_SECONDS_PER_TOKEN`. If ZeroGPU aborts tasks for running over their duration, raise
  `GPU_SECONDS_BASE` or `GPU_SECONDS_MARGIN`.
- **Disk for Qwen3-14B:** 29.5 GB preloaded plus about 27.5 GB packed.
- **RAM.** Loading peaked at 14.9 GiB (Qwen3-14B: 4.5 GiB). The startup log prints `MEMORY` and `HF_SPACE_DISK_GB`.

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

### 2. The Spaces (create them before the first deployment)

One Space per profile (`qwen3.6-27b`, `qwen3-14b`), each created empty as follows; the workflow fills it.

1. https://huggingface.co/new-space: owner (a user or an organization) and name, SDK **Gradio**, hardware
   **ZeroGPU**, any visibility. ZeroGPU hosting has its own plan limits. The visibility is the owner's decision (the
   original spec required Protected; the workflow no longer checks it):
   - **Public:** anyone can use the app and read the uploaded files (those of `space/`) on the Files tab.
   - **Protected:** anyone can use the app; the files stay hidden.
   - **Private:** only accounts with access to the Space (its owner, the organization's members) can open it.

   The rest of this repository stays private in every case.
2. Check it: `curl -s -H "Authorization: Bearer $HF_TOKEN" "https://huggingface.co/api/spaces/<owner>/<space>?expand[]=visibility&expand[]=sdk"`
   must give `"sdk":"gradio"` (and the visibility you chose). The workflow runs the same query.
3. No Space secret or variable is needed: the models are public, and the workflow uploads each Space's profile. For a gated or private model, add a **read-only**
   token as the Space secret `HF_TOKEN`; never use the deployment token for this.
4. Optional Space variables: see Configuration.

### 3. GitHub variables and secret

- Settings → Secrets and variables → Actions → **Variables**: `HF_SPACE_ID` = `<owner>/<space>` of the Qwen3.6-27B
  Space, `HF_SPACE_ID_QWEN3_14B` = that of the Qwen3-14B Space.
- Settings → Environments → **New environment** `huggingface`, deployment branches and tags: **Selected branches**,
  rule `main`. The deploy job runs in this environment (`environment: huggingface`).
- In that environment, **Environment secrets**: `HF_TOKEN` = a fine-grained Hugging Face token with **write access to
  these two Spaces only**.
  - Use an environment secret, not a repository secret: workflows on other branches cannot read it. With a
    repository secret, a collaborator could push a branch whose workflow uses the token.

```bash
gh variable set HF_SPACE_ID --body "<owner>/<space>" --repo <OWNER>/<REPO>
gh variable set HF_SPACE_ID_QWEN3_14B --body "<owner>/<space-14b>" --repo <OWNER>/<REPO>
# create the environment and its branch rule in the web UI (above), then:
gh secret set HF_TOKEN --env huggingface --repo <OWNER>/<REPO>   # paste the token at the prompt, never on the command line
```

### 4. What the deployment does

`sync-to-hub.yml` runs on pushes to `main` and on manual dispatch. It has `contents: read` permission only and
one concurrency group, so deployments never overlap. The deploy job runs only for `main`: a manual run started on
another branch runs the tests and deploys nothing.

1. The CI smoke tests (`ci.yml`, called as a reusable workflow).
2. Then one deploy job per Space (a matrix over the profiles, in parallel; one failing does not stop the other):
   1. An authenticated API query of the Space (`HF_SPACE_ID` or `HF_SPACE_ID_QWEN3_14B`). It stops, uploading
      nothing, unless the variable and the secret are set, the Space exists and its `sdk` is `gradio`. It logs the
      Space's visibility but does not check it.
   2. It writes the Space's profile into `space/demo/profile.py` and, for `qwen3-14b`, copies
      `deploy/qwen3-14b/README.md` over `space/README.md` (in the job's checkout only).
   3. `huggingface/hub-sync` v0.3.0 (pinned to commit `fdffea8`, `hf` CLI 2.6.0) uploads the files of `space/` on
      the `include` allowlist. It is called with `private: true`, which only applies if it had to create the Space
      (step 1 requires that it exists); an existing Space keeps its visibility.

**The sync mirrors.** Every file on the Space outside the allowlist is deleted, including files edited or uploaded
on the Hub by hand. Each variable must name one of this demo's dedicated Spaces, and nothing but this workflow may
write there. CI files, docs, tests, scripts and anything not on the allowlist never reach the Space.

### 5. First deployment and checks

1. `git push -u origin main`. The push runs the workflow. Later runs: Actions → *Sync to Hugging Face Spaces* →
   *Run workflow* on `main` (`gh workflow run sync-to-hub.yml --ref main --repo <OWNER>/<REPO>`; `gh run watch`
   follows it).
2. On each Space page: the **build logs** (requirements, `preload_from_hub`) and the **container logs** (the lines
   `loaded Qwen/Qwen3.6-27B (revision 1cda14d): 64 blocks, …` or `loaded Qwen/Qwen3-14B (revision 40c0698): 40 blocks,
   …`, and `mode real, ZeroGPU True (size xlarge|large); … MEMORY=…, HF_SPACE_DISK_GB=…`).
3. Open the demo and generate with a prewritten prompt:
   - Public or Protected: in a logged-out (private) browser window, `https://<owner>-<space>.hf.space` loads the demo
     (logged out, the visitor's ZeroGPU quota is the smallest, see below).
     `https://huggingface.co/spaces/<owner>/<space>/tree/main` lists exactly the allowlisted files if Public, and
     shows nothing (404 or a login page) if Protected.
   - Private: logged in with an account that has access, `https://huggingface.co/spaces/<owner>/<space>` runs the
     demo; logged out, the page gives a 404.

### Availability and quotas

- ZeroGPU time counts against each visitor's daily quota: 2 minutes unauthenticated, 5 for free accounts, 40 for
  PRO and Team, 60 for Enterprise. A request reserves `GPU_SECONDS_BASE + GPU_SECONDS_PER_TOKEN × max new tokens`
  seconds. On the RTX Pro 6000, spaces 0.53 counts `xlarge` double and scales `large` reservations by 1.5. A
  logged-out visitor gets one request of up to about 266 new tokens a day on the Qwen3.6-27B Space (`xlarge`) and
  about 400 on the Qwen3-14B Space (`large`); the page says so. Members of a Team or Enterprise organization have their own, larger
  quota (40 or 60 minutes a day), wherever the Space is hosted. ZeroGPU refuses longer requests up front for lack of quota.
- GPUs are shared: requests can wait in ZeroGPU's queue as well as the app's own queue (`QUEUE_MAX_SIZE`).
- The app caps the prompt length, max new tokens and concurrency. User errors show a short message; other
  exceptions show a generic error (`show_error=False`, no stack traces) and are logged on the Space.
