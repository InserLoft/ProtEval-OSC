"""Model loading and sequence generation for ProtEval."""

from __future__ import annotations

import hashlib
import importlib
import re
import sys
import types
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_WHITESPACE = re.compile(r"\s+")
_PROTEIN_AA = "ACDEFGHIKLMNPQRSTVWY"


def normalize_completion(text: str) -> str:
    """Remove tokenizer-introduced whitespace without hiding other output."""
    return _WHITESPACE.sub("", text)


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return resolved


def _resolve_dtype(dtype: str, device: torch.device):
    choices = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if dtype not in choices:
        raise ValueError(f"unsupported dtype: {dtype}")
    if device.type == "cpu" and dtype != "float32":
        raise ValueError("CPU evaluation currently requires float32")
    if dtype == "bfloat16" and device.type == "cuda":
        if not torch.cuda.is_bf16_supported():
            raise ValueError("bfloat16 is not supported by the selected CUDA device")
    return choices[dtype]


def _load_custom_package(path: str, torch_dtype):
    """Load repository-shipped modeling code in an isolated module namespace."""
    model_dir = Path(path)
    if not model_dir.is_dir():
        return None, False
    modeling = sorted(model_dir.glob("modeling_*.py"))
    configuration = sorted(model_dir.glob("configuration_*.py"))
    if not modeling or not configuration:
        return None, False

    identity = hashlib.sha256(str(model_dir.resolve()).encode()).hexdigest()[:12]
    pkg_name = f"proteval_model_{identity}"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(model_dir.resolve())]
    sys.modules[pkg_name] = pkg
    try:
        cfg_mod = importlib.import_module(f"{pkg_name}.{configuration[0].stem}")
        mdl_mod = importlib.import_module(f"{pkg_name}.{modeling[0].stem}")
        from transformers import PreTrainedModel, PretrainedConfig

        config_cls = next(
            (cls for cls in vars(cfg_mod).values()
             if isinstance(cls, type) and issubclass(cls, PretrainedConfig)
             and cls is not PretrainedConfig),
            None,
        )
        model_cls = next(
            (cls for cls in vars(mdl_mod).values()
             if isinstance(cls, type) and issubclass(cls, PreTrainedModel)
             and cls.__module__.startswith(pkg_name)),
            None,
        )
        if config_cls is None or model_cls is None:
            for module_name in list(sys.modules):
                if module_name == pkg_name or module_name.startswith(pkg_name + "."):
                    sys.modules.pop(module_name, None)
            return None, False
        config = config_cls.from_pretrained(path)
        model = model_cls.from_pretrained(path, dtype=torch_dtype, config=config)
        return model, True
    except Exception:
        for module_name in list(sys.modules):
            if module_name == pkg_name or module_name.startswith(pkg_name + "."):
                sys.modules.pop(module_name, None)
        raise


def load_model(path: str, dtype: str = "float32",
               trust_remote_code: bool = False, device: str = "auto"):
    """Load a causal LM and tokenizer, then place the model on one device.

    Repository-shipped Python model classes are imported only when
    trust_remote_code=True. The default path never imports model code from
    the model directory.
    """
    path = str(path)
    resolved_device = _resolve_device(device)
    torch_dtype = _resolve_dtype(dtype, resolved_device)
    started = __import__("time").time()
    tokenizer = AutoTokenizer.from_pretrained(
        path, trust_remote_code=trust_remote_code)
    model = None
    custom_package = False
    if trust_remote_code:
        model, custom_package = _load_custom_package(path, torch_dtype)
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(
            path, trust_remote_code=trust_remote_code, dtype=torch_dtype)
    model.to(resolved_device)
    model.eval()
    n_params = sum(parameter.numel() for parameter in model.parameters())
    info = {
        "path": path,
        "dtype": dtype,
        "device": str(resolved_device),
        "params": int(n_params),
        "load_time_s": round(__import__("time").time() - started, 1),
        "custom_package": custom_package,
        "trust_remote_code": trust_remote_code,
    }
    return model, tokenizer, info


def _char_tokenizer_maps(tokenizer):
    """Return deterministic character maps for small amino-acid vocabularies."""
    try:
        added = tokenizer.get_added_vocab()
    except Exception:
        return None, None
    if not added or not all(char in added for char in _PROTEIN_AA):
        return None, None
    try:
        if len(tokenizer) > 64:
            return None, None
    except Exception:
        return None, None
    char_to_id = {char: added[char] for char in _PROTEIN_AA}
    return char_to_id, {token_id: char for char, token_id in char_to_id.items()}


def _embedding_vocab(model):
    try:
        return model.get_input_embeddings().num_embeddings
    except Exception:
        return None


def _model_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _effective_eos_id(model, tokenizer):
    eos_id = tokenizer.eos_token_id
    if eos_id is not None:
        return eos_id
    try:
        eos_id = tokenizer.get_added_vocab().get("<EOS>")
    except Exception:
        eos_id = None
    return eos_id if eos_id is not None else getattr(model.config, "eos_token_id", None)


def _terminal_token_ids(model, tokenizer):
    eos_id = _effective_eos_id(model, tokenizer)
    terminal_ids = set()
    if isinstance(eos_id, (list, tuple)):
        terminal_ids.update(eos_id)
    elif eos_id is not None:
        terminal_ids.add(eos_id)
    if tokenizer.pad_token_id is not None:
        terminal_ids.add(tokenizer.pad_token_id)
    return terminal_ids


def _decode_char_tokens(token_ids, id_to_char, terminal_ids):
    ids = [int(token) for token in token_ids]
    while ids and ids[-1] in terminal_ids:
        ids.pop()
    return "".join(id_to_char.get(token, "?") for token in ids)


def _encode_prefix(model, tokenizer, prefix: str):
    """Tokenize the prefix and return a decoder that preserves invalid output."""
    char_to_id, id_to_char = _char_tokenizer_maps(tokenizer)
    if char_to_id is not None:
        eos_id = _effective_eos_id(model, tokenizer)
        terminal_ids = _terminal_token_ids(model, tokenizer)
        vocab = _embedding_vocab(model)
        token_ids = list(char_to_id.values()) + list(terminal_ids)
        if vocab is not None and any(token_id >= vocab for token_id in token_ids):
            raise ValueError("tokenizer token ids exceed the model embedding table")
        ids = [char_to_id.get(char, 0) for char in prefix]
        if eos_id is not None:
            ids.append(eos_id)
        inputs = {"input_ids": torch.tensor([ids], dtype=torch.long)}
        decode = lambda seq: _decode_char_tokens(seq, id_to_char, terminal_ids)
        return inputs, decode

    inputs = tokenizer(prefix, return_tensors="pt")
    vocab = _embedding_vocab(model)
    if vocab is not None:
        ids = inputs["input_ids"]
        if torch.any(ids >= vocab):
            raise ValueError(
                "tokenizer produced an id outside the model embedding table")
    terminal_ids = _terminal_token_ids(model, tokenizer)
    decode = lambda seq: _decode_tokens(tokenizer, seq, terminal_ids)
    return inputs, decode


def _decode_tokens(tokenizer, token_ids, terminal_ids=None):
    ids = [int(token) for token in token_ids]
    if terminal_ids is None:
        terminal_ids = {token_id for token_id in
                        (tokenizer.eos_token_id, tokenizer.pad_token_id)
                        if token_id is not None}
    while ids and ids[-1] in terminal_ids:
        ids.pop()
    return tokenizer.decode(
        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def _generate_ids(model, tokenizer, prefix: str, max_new_tokens: int,
                  do_sample: bool, temperature: float, top_p: float,
                  top_k: int, seed: int | None) -> str:
    if type(max_new_tokens) is not int or max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    inputs, decode = _encode_prefix(model, tokenizer, prefix)
    device = _model_device(model)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    eos_id = _effective_eos_id(model, tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": pad_id,
        "eos_token_id": eos_id,
    }
    if do_sample:
        if temperature <= 0 or not 0 < top_p <= 1 or top_k < 0:
            raise ValueError("sampling requires temperature > 0, 0 < top_p <= 1 and top_k >= 0")
        kwargs.update({"temperature": temperature, "top_p": top_p,
                       "top_k": top_k})

    cuda_devices = []
    if device.type == "cuda":
        cuda_devices = [device.index if device.index is not None
                        else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=cuda_devices):
        if seed is not None:
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed(seed)
        with torch.inference_mode():
            output = model.generate(**inputs, **kwargs)

    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    return normalize_completion(decode(new_tokens))


def generate_greedy(model, tokenizer, prefix: str,
                    max_new_tokens: int) -> str:
    """Generate one greedy completion."""
    return _generate_ids(model, tokenizer, prefix, max_new_tokens,
                         do_sample=False, temperature=0.0, top_p=1.0,
                         top_k=0, seed=None)


def generate_samples(model, tokenizer, prefix: str, n: int,
                     max_new_tokens: int, temperature: float = 0.8,
                     top_p: float = 0.95, top_k: int = 50,
                     seed: int = 0) -> list[str]:
    """Generate n samples in one batched call with an isolated RNG state."""
    if type(n) is not int or n < 0:
        raise ValueError("n must be a non-negative integer")
    if n == 0:
        return []
    inputs, decode = _encode_prefix(model, tokenizer, prefix)
    device = _model_device(model)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    eos_id = _effective_eos_id(model, tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": True,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "num_return_sequences": n,
        "pad_token_id": pad_id,
        "eos_token_id": eos_id,
    }
    cuda_devices = []
    if device.type == "cuda":
        cuda_devices = [device.index if device.index is not None
                        else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(seed)
        with torch.inference_mode():
            output = model.generate(**inputs, **kwargs)
    prefix_len = inputs["input_ids"].shape[1]
    return [normalize_completion(decode(sequence[prefix_len:]))
            for sequence in output]
