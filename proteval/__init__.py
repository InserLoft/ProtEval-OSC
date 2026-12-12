"""ProtEval — the benchmark for protein-generating models.

Pass@k evaluation for causal, sequence-only protein language models.
Prompts are amino-acid prefixes; configured task checks determine pass/fail.
"""

__version__ = "1.1.0.dev1"
__all__ = ["tasks", "checks", "generate", "scoring"]
