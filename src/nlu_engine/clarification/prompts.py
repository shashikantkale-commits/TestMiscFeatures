"""
Clarification prompt definitions for ANDES NLU Engine.
"""
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any


class ClarificationType(Enum):
    """Types of clarification needed."""
    AMBIGUOUS_INTENT = "ambiguous_intent"
    MISSING_PARAMETER = "missing_parameter"
    INVALID_PARAMETER = "invalid_parameter"
    MULTIPLE_INTERPRETATIONS = "multiple_interpretations"
    CONTEXT_NEEDED = "context_needed"
    CONFIRMATION_NEEDED = "confirmation_needed"


@dataclass
class ClarificationPrompt:
    """Represents a clarification prompt to be shown to the user."""
    message: str
    clarification_type: ClarificationType
    suggestions: List[str] = field(default_factory=list)
    options: List[Dict[str, Any]] = field(default_factory=list)
    parameter_name: Optional[str] = None
    context: Optional[Dict[str, Any]] = None
    follow_up_required: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "message": self.message,
            "clarification_type": self.clarification_type.value,
            "suggestions": self.suggestions,
            "options": self.options,
            "parameter_name": self.parameter_name,
            "context": self.context,
            "follow_up_required": self.follow_up_required,
        }

    def format_for_display(self) -> str:
        """Format the clarification prompt for display to the user."""
        lines = [self.message]
        
        if self.suggestions:
            lines.append("\nSuggestions:")
            for i, suggestion in enumerate(self.suggestions, 1):
                lines.append(f"  {i}. {suggestion}")
        
        if self.options:
            lines.append("\nOptions:")
            for i, option in enumerate(self.options, 1):
                option_text = option.get("text", option.get("value", str(option)))
                lines.append(f"  [{i}] {option_text}")
        
        return "\n".join(lines)


INTENT_CLARIFICATION_TEMPLATES = {
    "ambiguous_data_viz": {
        "message": "I'm not sure if you want to view the data or create a visualization. Could you please clarify?",
        "suggestions": [
            "Show me the data in a table",
            "Create a bar chart of the data",
            "Display statistics for the data",
        ],
    },
    "ambiguous_query_stats": {
        "message": "Would you like to retrieve specific data records or get statistical summaries?",
        "suggestions": [
            "Show me the raw data records",
            "Calculate statistics like average, sum, or count",
        ],
    },
    "ambiguous_pattern_prediction": {
        "message": "Are you looking to discover patterns in historical data or predict future values?",
        "suggestions": [
            "Find patterns and trends in the existing data",
            "Predict future values using COSMOS",
        ],
    },
}


PARAMETER_CLARIFICATION_TEMPLATES = {
    "dataset_name": {
        "message": "Which dataset would you like to work with?",
        "parameter": "dataset_name",
        "suggestions": [
            "Try specifying a dataset name, e.g., 'from the sales dataset'",
            "Use 'show available datasets' to see what's available",
        ],
    },
    "column_names": {
        "message": "Which columns are you interested in?",
        "parameter": "column_names",
        "suggestions": [
            "Specify column names, e.g., 'show revenue and date columns'",
            "Use 'all columns' for all available columns",
        ],
    },
    "visualization_type": {
        "message": "What type of visualization would you like to create?",
        "parameter": "visualization_type",
        "suggestions": [
            "Bar chart - for comparing categories",
            "Line chart - for showing trends over time",
            "Pie chart - for showing proportions",
            "Scatter plot - for showing relationships between variables",
        ],
    },
    "export_format": {
        "message": "What format would you like to export the data in?",
        "parameter": "export_format",
        "suggestions": [
            "CSV - for spreadsheet compatibility",
            "Excel - for Microsoft Excel format",
            "JSON - for programmatic access",
            "PDF - for reports and sharing",
        ],
    },
    "prediction_target": {
        "message": "Which column would you like to predict?",
        "parameter": "prediction_target",
        "suggestions": [
            "Specify the target column, e.g., 'predict sales'",
            "Choose a numeric column for forecasting",
        ],
    },
    "session_action": {
        "message": "What would you like to do with your session?",
        "parameter": "session_action",
        "suggestions": [
            "Clear - reset the current session",
            "Save - save the current conversation",
            "New - start a fresh session",
            "List - show saved sessions",
        ],
    },
    "date_range": {
        "message": "What time period are you interested in?",
        "parameter": "date_range",
        "suggestions": [
            "Specify dates, e.g., 'from January to March 2024'",
            "Use relative terms, e.g., 'last 30 days' or 'this month'",
        ],
    },
    "filter_conditions": {
        "message": "Would you like to filter the data? If so, how?",
        "parameter": "filter_conditions",
        "suggestions": [
            "Add conditions, e.g., 'where status is active'",
            "Filter by values, e.g., 'with revenue greater than 1000'",
        ],
    },
    "aggregation_function": {
        "message": "What type of statistical calculation would you like?",
        "parameter": "aggregation_function",
        "suggestions": [
            "Sum - total of all values",
            "Average - mean value",
            "Count - number of records",
            "Min/Max - smallest or largest values",
        ],
    },
}
