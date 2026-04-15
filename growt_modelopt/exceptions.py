"""Custom exceptions for Growt ModelOpt wrapper."""


class QuantizationDegradationError(RuntimeError):
    """Raised when Growt detects model degradation after quantization."""

    def __init__(self, diagnosis: str, report: str):
        self.diagnosis = diagnosis
        self.report = report
        super().__init__(f"Quantization degraded model: {diagnosis}\n{report}")
