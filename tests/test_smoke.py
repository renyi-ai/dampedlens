"""Smoke tests: the app in mock mode (CPU only: no model download, no GPU, no token) and the deployment configuration.
From the repository root:  DEMO_MODE=mock python -m pytest -q tests"""

import fnmatch
import os
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
os.environ["DEMO_MODE"] = "mock"
sys.path.insert(0, str(ROOT / "space"))

import gradio as gr  # noqa: E402

import app  # noqa: E402
from demo import config, examples, inference  # noqa: E402


def test_mock_generation_is_labelled():
    damped, original, info = app.generate("What is the capital of France?", "chat", 40, 23, 0.198, 32, "sampled", 0)
    assert damped.startswith("[MOCK OUTPUT") and original.startswith("[MOCK OUTPUT") and "Mock mode" in info
    assert "Blocks 23-40" in damped  # starting layer above the ending layer: swapped
    assert inference.MOCK and not hasattr(inference, "model")  # no model was loaded


def test_input_limits_give_clear_errors():
    for prompt, seed in (("", 0), ("   ", 0), ("x" * (config.MAX_PROMPT_CHARS + 1), 0), ("Hello", None)):
        with pytest.raises(gr.Error):
            app.generate(prompt, "chat", 23, 40, 0.198, 32, "sampled", seed)


def test_examples_fit_the_controls():
    formats, decodings = [v for _, v in app.FORMATS], [v for _, v in app.DECODINGS]
    for name in examples.EXAMPLES:
        prompt, fmt, start, end, scale, max_new, decoding = app.load_example(name)
        assert inference.check(prompt, fmt) is None and fmt in formats and decoding in decodings
        assert 0 <= start <= end <= app.LAST and 0 <= scale <= 1 and 1 <= max_new <= config.MAX_NEW_TOKENS


def test_queue_is_bounded():
    assert isinstance(app.demo, gr.Blocks) and app.demo.api_open is False
    assert app.demo._queue.max_size == config.QUEUE_MAX_SIZE
    assert app.demo._queue.default_concurrency_limit == config.CONCURRENCY_LIMIT


def test_deployment_config():
    """The sync allowlist is exactly the files of space/; the Space metadata matches the app and its config."""
    wf = yaml.safe_load((ROOT / ".github/workflows/sync-to-hub.yml").read_text())
    sync = next(s for s in wf["jobs"]["deploy"]["steps"] if s.get("uses", "").startswith("huggingface/hub-sync@"))["with"]
    files = {p.relative_to(ROOT / "space").as_posix() for p in (ROOT / "space").rglob("*")
             if p.is_file() and "__pycache__" not in p.parts}
    assert sync["subdirectory"] == "space" and sync["private"] is True and sync["delete_removed"] is True
    assert set(sync["include"].split()) == files
    assert all(any(fnmatch.fnmatch(f, p) for p in sync["include"].split()) for f in files)
    meta = yaml.safe_load((ROOT / "space/README.md").read_text().split("---")[1])
    assert meta["sdk"] == "gradio" and meta["app_file"] == "app.py" and meta["sdk_version"] == gr.__version__
    assert [p.split()[0] for p in meta["preload_from_hub"]] == [config.MODEL_ID]
    assert [p.split()[-1] for p in meta["preload_from_hub"]] == [config.MODEL_REVISION]
