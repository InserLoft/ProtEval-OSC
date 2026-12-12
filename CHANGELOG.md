# Changelog

## 1.1.0.dev1

- Corrected the general pass@k estimator and added input validation.
- Made greedy-only scoring omit sampled metrics.
- Strengthened task schema validation.
- Prevented invalid amino-acid sequences from reaching property and motif checks.
- Added explicit evaluation error states instead of treating unavailable checks as model failures.
- Added device selection, CUDA dtype options, and environment metadata.
- Restricted custom model-code imports to runs that explicitly enable trust-remote-code.
- Preserved invalid generated tokens so the amino-acid validator can reject them.
- Added the initial automated test suite and GitHub Actions workflow.
