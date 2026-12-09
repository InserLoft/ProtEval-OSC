"""Model loading and sequence generation for ProtEval.

Supports any causal LM loadable with transformers' AutoModelForCausalLM,
plus models whose repository ships its own modeling classes (a Hub config
without auto_map): the classes are imported directly from the model
directory without modifying its files.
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


def _load_custom_package(path: str, torch_dtype):
    """Load a model from a directory shipping modeling_*.py + configuration_*.py.

    The modules load as a package so relative imports inside them resolve.
    The config class is the PretrainedConfig subclass in the configuration
    module; the model class is the PreTrainedModel subclass defined in the
    modeling module. Returns (model, True), or (None, False) when the
    directory has no such modules or no matching classes.
    """
    model_dir = Path(path)
    if not model_dir.is_dir():
        return None, False
    modeling = sorted(model_dir.glob("modeling_*.py"))
    configuration = sorted(model_dir.glob("configuration_*.py"))
    if not modeling or not configuration:
        return None, False
    pkg_name = "custommodelpkg"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [path]
    sys.modules[pkg_name] = pkg
    cfg_mod = importlib.import_module(f"{pkg_name}.{configuration[0].stem}")
    mdl_mod = importlib.import_module(f"{pkg_name}.{modeling[0].stem}")
    from transformers import PreTrainedModel, PretrainedConfig
    config_cls = next(
        (c for c in vars(cfg_mod).values()
         if isinstance(c, type) and issubclass(c, PretrainedConfig)
         and c is not PretrainedConfig),
        None)
    model_cls = next(
        (c for c in vars(mdl_mod).values()
         if isinstance(c, type) and issubclass(c, PreTrainedModel)
         and c.__module__.startswith(pkg_name)),
        None)
    if config_cls is None or model_cls is None:
        return None, False
    config = config_cls.from_pretrained(path)
    model = model_cls.from_pretrained(
        path, dtype=torch_dtype, config=config)
    return model, True


def load_model(path: str, dtype: str = "float32",
               trust_remote_code: bool = False):
    """Load a causal LM + tokenizer from a local path or HF id.

    Returns (model, tokenizer, info dict). dtype is 'float32' or 'float16'.
    """
    path = str(path)
    torch_dtype = torch.float32 if dtype == "float32" else torch.float16
    t0 = __import__("time").time()
    tokenizer = AutoTokenizer.from_pretrained(
        path, trust_remote_code=trust_remote_code)
    model, custom_package = _load_custom_package(path, torch_dtype)
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(
            path, trust_remote_code=trust_remote_code, dtype=torch_dtype)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    info = {
        "path": path,
        "dtype": dtype,
        "params": int(n_params),
        "load_time_s": round(__import__("time").time() - t0, 1),
        "custom_package": custom_package,
    }
    return model, tokenizer, info


_PROTEIN_AA = "ACDEFGHIKLMNPQRSTVWY"


def _char_tokenizer_maps(tokenizer):
    """(char->id, id->char) for char-level protein tokenizers, else (None, None).

    Some small protein tokenizers (RITA-L) are a Unigram model whose only
    real vocabulary is the added tokens, one per amino acid. Their encode
    path is nondeterministic across processes: the same 50-aa prefix gave
    max id 19, 23 and 26 in three fresh processes (measured 2026-12-09).
    That makes results neither reproducible nor correct — a residue can
    silently map to the wrong amino acid — and id 26 (Z) crashes the
    26-row embedding. Building the ids in Python from the tokenizer's
    own fixed added-vocab map is deterministic and correct.
    Only the 20 standard amino acids are mapped; anything else becomes
    <unk> (id 0), never an out-of-range id.
    """
    try:
        added = tokenizer.get_added_vocab()
    except Exception:
        return None, None
    if not added or not all(c in added for c in _PROTEIN_AA):
        return None, None
    try:
        if len(tokenizer) > 64:
            return None, None
    except Exception:
        return None, None
    char_to_id = {c: added[c] for c in _PROTEIN_AA}
    id_to_char = {v: k for k, v in char_to_id.items()}
    return char_to_id, id_to_char


def _embedding_vocab(model):
    """Row count of the model's embedding table, or None if unknown."""
    try:
        return model.get_input_embeddings().num_embeddings
    except Exception:
        return None


def _encode_prefix(model, tokenizer, prefix: str):
    """Tokenize a prefix -> (inputs dict, decode function for new ids).

    Char-level protein tokenizers are encoded deterministically in Python
    (see _char_tokenizer_maps); everything else uses the tokenizer, with
    any id outside the embedding table replaced by <unk> (id 0) so the
    forward pass can never crash on an out-of-range id.
    """
    char_to_id, id_to_char = _char_tokenizer_maps(tokenizer)
    if char_to_id is not None:
        added = tokenizer.get_added_vocab()
        eos_id = added.get("<EOS>")
        if eos_id is None:
            eos_id = getattr(model.config, "eos_token_id", None)
        ids = [char_to_id.get(c, 0) for c in prefix]
        if eos_id is not None:
            ids.append(eos_id)
        inputs = {"input_ids": torch.tensor([ids], dtype=torch.long)}
        decode = lambda seq: "".join(
            id_to_char.get(int(i), "") for i in seq)
        return inputs, decode
    vocab = _embedding_vocab(model)
    inputs = tokenizer(prefix, return_tensors="pt")
    if vocab is not None:
        ids = inputs["input_ids"]
        inputs["input_ids"] = torch.where(
            ids >= vocab, torch.zeros_like(ids), ids)
    decode = lambda seq: tokenizer.decode(seq, skip_special_tokens=True)
    return inputs, decode


def _generate_ids(model, tokenizer, prefix: str, max_new_tokens: int,
                  do_sample: bool, temperature: float, top_p: float,
                  top_k: int, seed: int | None) -> str:
    if seed is not None:
        torch.manual_seed(seed)
    inputs, decode = _encode_prefix(model, tokenizer, prefix)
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
    return normalize_completion(decode(new_tokens))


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
    """n sampled completions, drawn in one batched generate call.

    One call with num_return_sequences=n instead of n sequential calls:
    the same sampling distribution (temperature/top-p/top-k), drawn in a
    single batched forward pass, which is several times faster on CPU.
    A single seed governs the whole batch; the n draws are independent
    samples from the same distribution, so the pass@k estimate is
    unchanged (only the RNG stream differs from one-call-per-sample).
    """
    if n <= 0:
        return []
    torch.manual_seed(seed)
    inputs, decode = _encode_prefix(model, tokenizer, prefix)
    pad_id = tokenizer.eos_token_id
    if tokenizer.pad_token_id is not None:
        pad_id = tokenizer.pad_token_id
    kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": True,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "num_return_sequences": n,
        "pad_token_id": pad_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    with torch.no_grad():
        out = model.generate(**inputs, **kwargs)
    prefix_len = inputs["input_ids"].shape[1]
    return [normalize_completion(decode(seq[prefix_len:])) for seq in out]
