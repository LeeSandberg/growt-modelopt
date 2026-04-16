"""Drop-in wrapper for ModelOpt quantization with Growt auditing."""

from __future__ import annotations

import copy
import logging
from typing import Any, Callable, Optional

import torch
from torch.utils.data import DataLoader

from growt_client import (
    AuditResult,
    GrowtClient,
    MetricsResult,
    QuantizationAuditResult,
    format_audit_report,
    format_quantization_report,
)
from growt_modelopt.exceptions import QuantizationDegradationError
from growt_modelopt.extractor import extract_features

logger = logging.getLogger("growt_modelopt")


def growt_quantize(
    model: torch.nn.Module,
    config: dict[str, Any],
    forward_loop: Callable,
    calibration_data: DataLoader,
    labels: Optional[list[int | str]] = None,
    val_accuracy: Optional[float] = None,
    fail_on_red_flag: bool = True,
    api_url: str = "https://api.transferoracle.ai",
    api_key: Optional[str] = None,
    layer_name: Optional[str] = None,
    max_samples: int = 5000,
) -> tuple[torch.nn.Module, AuditResult]:
    """Drop-in replacement for mtq.quantize() with Growt safety audit.

    Preserves the original model via deep copy, quantizes, then compares
    features extracted from both on the same calibration data.
    """
    import modelopt.torch.quantization as mtq

    client = GrowtClient(api_url=api_url, api_key=api_key)

    # 1. Deep-copy original BEFORE mtq.quantize mutates it (CPU to save VRAM)
    logger.info("[Growt] Creating deep copy of original model (CPU)...")
    original_model = copy.deepcopy(model).cpu()

    # 2. Run standard ModelOpt quantization (mutates model in-place)
    logger.info("[Growt] Running ModelOpt quantization...")
    quantized_model = mtq.quantize(model, config, forward_loop)

    # 3. Extract features from ORIGINAL model on calibration data
    logger.info("[Growt] Extracting features from original model...")
    device = next(quantized_model.parameters()).device
    original_model = original_model.to(device)
    features_original, extracted_labels = extract_features(
        original_model, calibration_data,
        layer_name=layer_name, max_samples=max_samples,
    )
    del original_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Extract features from QUANTIZED model on SAME calibration data
    logger.info("[Growt] Extracting features from quantized model...")
    features_quantized, _ = extract_features(
        quantized_model, calibration_data,
        layer_name=layer_name, max_samples=max_samples,
    )

    final_labels = labels if labels is not None else extracted_labels.tolist()

    # 5. Run Growt transfer audit (original vs quantized)
    logger.info("[Growt] Running transfer audit...")
    audit = client.audit_transfer(
        features_train=features_original.tolist(),
        labels_train=final_labels,
        features_deploy=features_quantized.tolist(),
        val_accuracy=val_accuracy,
    )

    # 6. Get SQNR and cosine metrics
    logger.info("[Growt] Computing metrics (SQNR, cosine, rank)...")
    metrics = client.metrics_compare(
        features_reference=features_original.tolist(),
        features_compare=features_quantized.tolist(),
        labels_reference=final_labels,
    )

    # 7. Editability prediction — which classes can be recovered?
    editability = None
    if len(features_original) == len(features_quantized):
        try:
            logger.info("[Growt] Predicting per-class editability...")
            editability = client.editability_predict(
                features_original=features_original.tolist(),
                labels=final_labels,
                features_compressed=features_quantized.tolist(),
            )
        except Exception as e:
            logger.debug("[Growt] Editability prediction skipped: %s", e)

    # 8. Print rich report
    print(format_audit_report(audit, metrics, title="GROWT MODELOPT QUANTIZATION AUDIT"))

    if editability and "per_class" in editability:
        print("\n  Per-Class Recoverability:")
        for cls, info in editability["per_class"].items():
            rec = info.get("recommendation", "?")
            marker = "!!" if rec == "HIGH" else "  "
            print(f"  {marker} Class {cls}: {rec}")

    # 9. Fail on degradation
    if fail_on_red_flag and audit.diagnosis == "RED_FLAG":
        raise QuantizationDegradationError(audit.diagnosis, audit.report)

    return quantized_model, audit


def growt_quantize_compare(
    model: torch.nn.Module,
    variants: dict[str, dict[str, Any]],
    forward_loop: Callable,
    calibration_data: DataLoader,
    labels: Optional[list[int | str]] = None,
    api_url: str = "https://api.transferoracle.ai",
    api_key: Optional[str] = None,
    layer_name: Optional[str] = None,
    max_samples: int = 5000,
) -> QuantizationAuditResult:
    """Compare multiple quantization variants (e.g. FP8 vs INT8 vs NF4)."""
    import modelopt.torch.quantization as mtq

    client = GrowtClient(api_url=api_url, api_key=api_key)

    # 1. Extract reference features from original model
    logger.info("[Growt] Extracting reference features...")
    features_ref, extracted_labels = extract_features(
        model, calibration_data, layer_name=layer_name, max_samples=max_samples,
    )
    final_labels = labels if labels is not None else extracted_labels.tolist()

    # 2. Quantize each variant and extract features
    variant_features: dict[str, list[list[float]]] = {}
    metrics_per_variant: dict[str, MetricsResult] = {}

    for name, config in variants.items():
        logger.info("[Growt] Quantizing variant '%s'...", name)
        variant_model = copy.deepcopy(model)
        mtq.quantize(variant_model, config, forward_loop)

        feats, _ = extract_features(
            variant_model, calibration_data, layer_name=layer_name, max_samples=max_samples,
        )
        variant_features[name] = feats.tolist()

        metrics_per_variant[name] = client.metrics_compare(
            features_reference=features_ref.tolist(),
            features_compare=variant_features[name],
            labels_reference=final_labels,
        )

        del variant_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3. Multi-variant quantization audit
    logger.info("[Growt] Running multi-variant audit...")
    result = client.audit_quantization(
        features_reference=features_ref.tolist(),
        labels=final_labels,
        variants=variant_features,
    )

    # 4. Auto-pick safest level
    safe_level = None
    try:
        logger.info("[Growt] Finding safest quantization level...")
        safe_level = client.audit_safe_level(
            features_train=features_ref.tolist(),
            labels_train=final_labels,
            variants=variant_features,
        )
    except Exception as e:
        logger.debug("[Growt] Safe-level check skipped: %s", e)

    # 5. Print comparison report
    print(format_quantization_report(result, metrics_per_variant))

    if safe_level:
        rec = safe_level.get("recommended_level")
        rationale = safe_level.get("rationale", "")
        if rec:
            print(f"\n  Recommended safe level: {rec}")
        else:
            print(f"\n  No safe level found: {rationale[:120]}")

    return result
