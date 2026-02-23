"""
Parameter definitions and validation for ANDES NLU Engine.
"""
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, Any, List, Dict
from datetime import datetime, date
import re


class ParameterType(Enum):
    """Types of parameters that can be extracted."""
    STRING = "string"
    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"
    DATE = "date"
    DATE_RANGE = "date_range"
    LIST = "list"
    DICT = "dict"
    COLUMN_NAME = "column_name"
    DATASET_NAME = "dataset_name"
    VISUALIZATION_TYPE = "visualization_type"
    FILTER_CONDITION = "filter_condition"
    EXPORT_FORMAT = "export_format"


class VisualizationType(Enum):
    """Supported visualization types."""
    BAR_CHART = "bar_chart"
    LINE_CHART = "line_chart"
    PIE_CHART = "pie_chart"
    SCATTER_PLOT = "scatter_plot"
    HISTOGRAM = "histogram"
    HEATMAP = "heatmap"
    BOX_PLOT = "box_plot"
    AREA_CHART = "area_chart"
    TABLE = "table"


class ExportFormat(Enum):
    """Supported export formats."""
    CSV = "csv"
    EXCEL = "excel"
    JSON = "json"
    PDF = "pdf"
    PARQUET = "parquet"
    HTML = "html"


class FilterOperator(Enum):
    """Operators for filter conditions."""
    EQUALS = "="
    NOT_EQUALS = "!="
    GREATER_THAN = ">"
    LESS_THAN = "<"
    GREATER_THAN_OR_EQUAL = ">="
    LESS_THAN_OR_EQUAL = "<="
    CONTAINS = "contains"
    NOT_CONTAINS = "not_contains"
    IN = "in"
    NOT_IN = "not_in"
    IS_NULL = "is_null"
    IS_NOT_NULL = "is_not_null"
    BETWEEN = "between"
    LIKE = "like"


@dataclass
class DateRange:
    """Represents a date range."""
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    relative_description: Optional[str] = None

    def is_valid(self) -> bool:
        """Check if the date range is valid."""
        if self.start_date and self.end_date:
            return self.start_date <= self.end_date
        return self.start_date is not None or self.end_date is not None or self.relative_description is not None


@dataclass
class FilterCondition:
    """Represents a filter condition."""
    column: str
    operator: FilterOperator
    value: Any
    second_value: Optional[Any] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        result = {
            "column": self.column,
            "operator": self.operator.value,
            "value": self.value,
        }
        if self.second_value is not None:
            result["second_value"] = self.second_value
        return result


@dataclass
class ParameterDefinition:
    """Definition of a parameter with validation rules."""
    name: str
    param_type: ParameterType
    required: bool = False
    description: str = ""
    default_value: Any = None
    allowed_values: Optional[List[Any]] = None
    pattern: Optional[str] = None
    min_value: Optional[float] = None
    max_value: Optional[float] = None

    def validate(self, value: Any) -> tuple[bool, Optional[str]]:
        """
        Validate a value against this parameter definition.
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        if value is None:
            if self.required:
                return False, f"Parameter '{self.name}' is required"
            return True, None

        if self.allowed_values and value not in self.allowed_values:
            return False, f"Value '{value}' not in allowed values: {self.allowed_values}"

        if self.pattern:
            if not re.match(self.pattern, str(value)):
                return False, f"Value '{value}' does not match pattern '{self.pattern}'"

        if self.param_type == ParameterType.INTEGER:
            try:
                int_val = int(value)
                if self.min_value is not None and int_val < self.min_value:
                    return False, f"Value {int_val} is less than minimum {self.min_value}"
                if self.max_value is not None and int_val > self.max_value:
                    return False, f"Value {int_val} exceeds maximum {self.max_value}"
            except (ValueError, TypeError):
                return False, f"Cannot convert '{value}' to integer"

        elif self.param_type == ParameterType.FLOAT:
            try:
                float_val = float(value)
                if self.min_value is not None and float_val < self.min_value:
                    return False, f"Value {float_val} is less than minimum {self.min_value}"
                if self.max_value is not None and float_val > self.max_value:
                    return False, f"Value {float_val} exceeds maximum {self.max_value}"
            except (ValueError, TypeError):
                return False, f"Cannot convert '{value}' to float"

        return True, None


@dataclass
class ExtractedParameters:
    """Container for extracted parameters from user query."""
    dataset_name: Optional[str] = None
    column_names: List[str] = field(default_factory=list)
    date_range: Optional[DateRange] = None
    filter_conditions: List[FilterCondition] = field(default_factory=list)
    visualization_type: Optional[VisualizationType] = None
    export_format: Optional[ExportFormat] = None
    limit: Optional[int] = None
    offset: Optional[int] = None
    sort_by: Optional[str] = None
    sort_order: Optional[str] = None
    aggregation_function: Optional[str] = None
    group_by: List[str] = field(default_factory=list)
    prediction_target: Optional[str] = None
    prediction_horizon: Optional[int] = None
    session_action: Optional[str] = None
    custom_parameters: Dict[str, Any] = field(default_factory=dict)
    missing_required: List[str] = field(default_factory=list)
    validation_errors: List[str] = field(default_factory=list)
    raw_extraction: Optional[str] = None

    def is_valid(self) -> bool:
        """Check if all required parameters are present and valid."""
        return len(self.missing_required) == 0 and len(self.validation_errors) == 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        result = {}
        
        if self.dataset_name:
            result["dataset_name"] = self.dataset_name
        if self.column_names:
            result["column_names"] = self.column_names
        if self.date_range and self.date_range.is_valid():
            result["date_range"] = {
                "start_date": self.date_range.start_date.isoformat() if self.date_range.start_date else None,
                "end_date": self.date_range.end_date.isoformat() if self.date_range.end_date else None,
                "relative_description": self.date_range.relative_description,
            }
        if self.filter_conditions:
            result["filter_conditions"] = [fc.to_dict() for fc in self.filter_conditions]
        if self.visualization_type:
            result["visualization_type"] = self.visualization_type.value
        if self.export_format:
            result["export_format"] = self.export_format.value
        if self.limit is not None:
            result["limit"] = self.limit
        if self.offset is not None:
            result["offset"] = self.offset
        if self.sort_by:
            result["sort_by"] = self.sort_by
        if self.sort_order:
            result["sort_order"] = self.sort_order
        if self.aggregation_function:
            result["aggregation_function"] = self.aggregation_function
        if self.group_by:
            result["group_by"] = self.group_by
        if self.prediction_target:
            result["prediction_target"] = self.prediction_target
        if self.prediction_horizon is not None:
            result["prediction_horizon"] = self.prediction_horizon
        if self.session_action:
            result["session_action"] = self.session_action
        if self.custom_parameters:
            result["custom_parameters"] = self.custom_parameters
            
        return result

    def get_missing_parameters_summary(self) -> str:
        """Get a human-readable summary of missing parameters."""
        if not self.missing_required:
            return "All required parameters are present."
        return f"Missing required parameters: {', '.join(self.missing_required)}"
