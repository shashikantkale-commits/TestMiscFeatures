"""
Intent definitions for ANDES chatbot.
"""
from enum import Enum
from dataclasses import dataclass
from typing import Optional, List


class Intent(Enum):
    """Supported intents for ANDES chatbot."""
    DATASET_INFO = "dataset_info"
    DATA_QUERY = "data_query"
    STATISTICS = "statistics"
    VISUALIZATION = "visualization"
    PATTERN_DISCOVERY = "pattern_discovery"
    COSMOS_PREDICTION = "cosmos_prediction"
    EXPORT = "export"
    SESSION_MANAGEMENT = "session_management"
    UNKNOWN = "unknown"

    @classmethod
    def from_string(cls, value: str) -> "Intent":
        """Convert a string value to an Intent enum."""
        value_lower = value.lower().strip()
        for intent in cls:
            if intent.value == value_lower or intent.name.lower() == value_lower:
                return intent
        return cls.UNKNOWN


INTENT_DESCRIPTIONS = {
    Intent.DATASET_INFO: "Request for information about available datasets, their structure, columns, or metadata",
    Intent.DATA_QUERY: "Request to retrieve, filter, or search specific data from datasets",
    Intent.STATISTICS: "Request for statistical analysis, aggregations, summaries, or metrics from data",
    Intent.VISUALIZATION: "Request to create charts, graphs, plots, or visual representations of data",
    Intent.PATTERN_DISCOVERY: "Request to find patterns, trends, anomalies, or insights in data",
    Intent.COSMOS_PREDICTION: "Request for predictive analysis or forecasting using COSMOS models",
    Intent.EXPORT: "Request to export, download, or save data in various formats",
    Intent.SESSION_MANAGEMENT: "Request to manage chat sessions, history, or user preferences",
    Intent.UNKNOWN: "Intent could not be determined from the user query",
}


@dataclass
class IntentResult:
    """Result of intent classification."""
    primary_intent: Intent
    confidence: float
    secondary_intents: Optional[List[tuple[Intent, float]]] = None
    is_ambiguous: bool = False
    raw_response: Optional[str] = None

    def __post_init__(self):
        if self.secondary_intents is None:
            self.secondary_intents = []
        if self.confidence < 0.7 and self.secondary_intents:
            self.is_ambiguous = True

    def get_description(self) -> str:
        """Get the description of the primary intent."""
        return INTENT_DESCRIPTIONS.get(self.primary_intent, "Unknown intent")
