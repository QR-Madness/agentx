"""What memory learns from a text: entities, facts and relationships."""

from .service import (
    ExtractionService,
    ExtractionResult,
    CorrectionResult,
    ContradictionResult,
    get_extraction_service,
    reset_extraction_service,
)

__all__ = [
    "ExtractionService",
    "ExtractionResult",
    "CorrectionResult",
    "ContradictionResult",
    "get_extraction_service",
    "reset_extraction_service",
]
