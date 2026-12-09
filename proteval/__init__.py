"""ProtEval — the benchmark for protein-generating models.

Pass@k evaluation for causal, sequence-only protein language models.
Prompts are amino-acid prefixes; hidden checks decide pass/fail.
"""

__version__ = "1.0.0"
__all__ = ["tasks", "checks", "generate", "scoring"]
