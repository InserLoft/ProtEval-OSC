"""Model loading and sequence generation for ProtEval.

Supports any causal LM loadable with transformers' AutoModelForCausalLM,
plus CaelisNeuralBase-3, whose repo ships its own modeling classes
(loading them is the approach already used and user-authorized for the
CNB-3 benchmarks: the Hub config has no auto_map, so the classes are
imported directly from the model directory without modifying its files).
"""

from __future__ import annotations

import importlib
import re
import sys
import types
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_WHITESPACE = re.compile(r"\s+")


def normalize_completion(text: str) -> str:
    """Strip whitespace introduced by tokenization.

    Protein tokenizers can emit spaces around residues; spaces are not
    amino acids and would fail valid_aa unfairly. Only whitespace is
    removed; every other character is kept as generated.
    """
    return _WHITESPACE.sub("", text)


def load_model(path: str, dtype: str = "float32",
               trust_remote_code: bool = False):
    """Load a causal LM + tokenizer from a local path or HF id.

    Returns (model, tokenizer, info dict). dtype is 'float32' or 'float16'.
    """
    path = str(path)
    torch_dtype = torch.float32 if dtype == "float32" else torch.float16
    model_dir = Path(path)
    is_cnb3 = (model_dir.is_dir()
               and (model_dir / "modeling_cnb3.py").is_file())
    t0 = __import__("time").time()
    tokenizer = AutoTokenizer.from_pretrained(
        path, trust_remote_code=trust_remote_code)
    if is_cnb3:
        # modeling_cnb3.py uses a relative import
        # (from .configuration_cnb3 import ...), so it must load as part
        # of a package. Build a virtual package pointing at the model
        # directory; the repo files themselves are not modified.
        pkg = types.ModuleType("cnb3pkg")
        pkg.__path__ = [path]
        sys.modules["cnb3pkg"] = pkg
        cfg_mod = importlib.import_module("cnb3pkg.configuration_cnb3")
        mdl_mod = importlib.import_module("cnb3pkg.modeling_cnb3")
        config = cfg_mod.CaelisNeuralBaseConfig.from_pretrained(path)
        model = mdl_mod.CaelisNeuralBase.from_pretrained(
            path, dtype=torch_dtype, config=config)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            path, trust_remote_code=trust_remote_code, dtype=torch_dtype)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    info = {
        "path": path,
        "dtype": dtype,
        "params": int(n_params),
        "load_time_s": round(__import__("time").time() - t0, 1),
        "is_cnb3": is_cnb3,
    }
    return model, tokenizer, info


def _generate_ids(model, tokenizer, prefix: str, max_new_tokens: int,
                  do_sample: bool, temperature: float, top_p: float,
                  top_k: int, seed: int | None) -> str:
    if seed is not None:
        torch.manual_seed(seed)
    inputs = tokenizer(prefix, return_tensors="pt")
    pad_id = tokenizer.eos_token_id
    if tokenizer.pad_token_id is not None:
        pad_id = tokenizer.pad_token_id
    kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": pad_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        kwargs.update({"temperature": temperature, "top_p": top_p,
                       "top_k": top_k})
    with torch.no_grad():
        out = model.generate(**inputs, **kwargs)
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return normalize_completion(text)


def generate_greedy(model, tokenizer, prefix: str,
                    max_new_tokens: int) -> str:
    """One greedy completion (temperature 0)."""
    return _generate_ids(model, tokenizer, prefix, max_new_tokens,
                         do_sample=False, temperature=0.0, top_p=1.0,
                         top_k=0, seed=None)


def generate_samples(model, tokenizer, prefix: str, n: int,
                     max_new_tokens: int, temperature: float = 0.8,
                     top_p: float = 0.95, top_k: int = 50,
                     seed: int = 0) -> list[str]:
    """n sampled completions. Sample i uses seed + i (reproducible)."""
    return [_generate_ids(model, tokenizer, prefix, max_new_tokens,
                          do_sample=True, temperature=temperature,
                          top_p=top_p, top_k=top_k, seed=seed + i)
            for i in range(n)]
