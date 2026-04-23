# growt-modelopt

**Growt safety audit for [NVIDIA ModelOpt](https://github.com/NVIDIA/Model-Optimizer) quantization** — know what you lost.

[![License: MPL-2.0](https://img.shields.io/badge/License-MPL_2.0-brightgreen.svg)](https://opensource.org/licenses/MPL-2.0)

> "Rate-distortion says you WILL lose something. Growt tells you WHAT."

## What is this?

Drop-in replacement for `mtq.quantize()` that audits your model before and after quantization. Shows per-class coverage, SQNR, and flags classes at risk.

## Install

```bash
pip install growt-modelopt
```

## Quick Start

```python
import modelopt.torch.quantization as mtq
from growt_modelopt import growt_quantize

# Instead of: model = mtq.quantize(model, config, forward_loop)
model, audit = growt_quantize(
    model,
    config=mtq.FP8_DEFAULT_CFG,
    forward_loop=forward_loop,
    calibration_data=calib_loader,
    api_key="your-growt-api-key",
)
# Prints rich report: diagnosis, SQNR, per-class coverage
```

## Multi-Variant Comparison

```python
from growt_modelopt import growt_quantize_compare

result = growt_quantize_compare(
    model,
    variants={"FP8": mtq.FP8_DEFAULT_CFG, "INT8": mtq.INT8_DEFAULT_CFG},
    forward_loop=forward_loop,
    calibration_data=calib_loader,
)
# Prints comparison table: which variant is safest
```

## How It Works

1. Deep-copies your model before quantization (original preserved)
2. Runs `mtq.quantize()` on the copy
3. Extracts features from BOTH models on the SAME calibration data
4. Calls Growt API to compare original vs quantized representations
5. Reports per-class coverage, SQNR, and flags degradation

## License

[MPL-2.0](LICENSE)

## Status & Contributing

This is an early release to get the integration started. The code works but is not battle-tested in production yet. We welcome contributions:

- Bug fixes and improvements — PRs welcome
- New features and endpoint integrations
- Better error handling and edge cases
- Documentation improvements
- Test coverage

Open an issue or submit a PR on GitHub. All contributions must be compatible with the MPL-2.0 license.


## Related

- [Documentation](https://transferoracle.ai/growt/docs) — API reference, all plugins, tiers
- [growt-client](https://github.com/LeeSandberg/growt-client) — Python client (shared by all plugins)
- [growt-modelopt](https://github.com/LeeSandberg/growt-modelopt) — NVIDIA ModelOpt
- [growt-quark](https://github.com/LeeSandberg/growt-quark) — AMD Quark
- [growt-nemo](https://github.com/LeeSandberg/growt-nemo) — NeMo / PyTorch Lightning
- [growt-vllm](https://github.com/LeeSandberg/growt-vllm) — vLLM (NVIDIA + AMD)
- [growt-triton](https://github.com/LeeSandberg/growt-triton) — Triton Inference Server
- [growt-trt-validator](https://github.com/LeeSandberg/growt-trt-validator) — TensorRT validator
- [growt-tao](https://github.com/LeeSandberg/growt-tao) — TAO Toolkit
- [mlflow-growt](https://github.com/LeeSandberg/mlflow-growt) — MLflow evaluator + Model Registry gate
- [growt-huggingface](https://github.com/LeeSandberg/growt-huggingface) — HuggingFace TrainerCallback + Model Card
- [growt-wandb](https://github.com/LeeSandberg/growt-wandb) — W&B callback, artifact metadata, registry gate

