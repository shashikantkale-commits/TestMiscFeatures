"""
Unit tests for Parameter Extraction module.
"""
import pytest
from unittest.mock import Mock, patch
import json
from datetime import date, timedelta

from src.nlu_engine.intent_classification import Intent
from src.nlu_engine.parameter_extraction import (
    ParameterExtractor,
    ExtractedParameters,
    ParameterDefinition,
    ParameterType,
    DateRange,
    FilterCondition,
)
from src.nlu_engine.parameter_extraction.parameters import (
    VisualizationType,
    ExportFormat,
    FilterOperator,
)


class TestDateRange:
    """Tests for DateRange dataclass."""

    def test_valid_date_range(self):
        """Test creating a valid date range."""
        dr = DateRange(
            start_date=date(2024, 1, 1),
            end_date=date(2024, 12, 31)
        )
        assert dr.is_valid() is True

    def test_invalid_date_range(self):
        """Test date range where start is after end."""
        dr = DateRange(
            start_date=date(2024, 12, 31),
            end_date=date(2024, 1, 1)
        )
        assert dr.is_valid() is False

    def test_partial_date_range(self):
        """Test date range with only start date."""
        dr = DateRange(start_date=date(2024, 1, 1))
        assert dr.is_valid() is True

    def test_relative_description_only(self):
        """Test date range with only relative description."""
        dr = DateRange(relative_description="last 30 days")
        assert dr.is_valid() is True


class TestFilterCondition:
    """Tests for FilterCondition dataclass."""

    def test_basic_filter_condition(self):
        """Test creating a basic filter condition."""
        fc = FilterCondition(
            column="status",
            operator=FilterOperator.EQUALS,
            value="active"
        )
        assert fc.column == "status"
        assert fc.operator == FilterOperator.EQUALS
        assert fc.value == "active"

    def test_filter_condition_to_dict(self):
        """Test converting filter condition to dict."""
        fc = FilterCondition(
            column="price",
            operator=FilterOperator.GREATER_THAN,
            value=100
        )
        result = fc.to_dict()
        assert result["column"] == "price"
        assert result["operator"] == ">"
        assert result["value"] == 100

    def test_between_filter_condition(self):
        """Test between filter with second value."""
        fc = FilterCondition(
            column="amount",
            operator=FilterOperator.BETWEEN,
            value=10,
            second_value=100
        )
        result = fc.to_dict()
        assert result["second_value"] == 100


class TestParameterDefinition:
    """Tests for ParameterDefinition class."""

    def test_required_parameter_missing(self):
        """Test validation of missing required parameter."""
        param = ParameterDefinition(
            name="dataset_name",
            param_type=ParameterType.STRING,
            required=True
        )
        is_valid, error = param.validate(None)
        assert is_valid is False
        assert "required" in error.lower()

    def test_optional_parameter_missing(self):
        """Test validation of missing optional parameter."""
        param = ParameterDefinition(
            name="limit",
            param_type=ParameterType.INTEGER,
            required=False
        )
        is_valid, error = param.validate(None)
        assert is_valid is True
        assert error is None

    def test_allowed_values_valid(self):
        """Test validation with allowed values."""
        param = ParameterDefinition(
            name="format",
            param_type=ParameterType.STRING,
            allowed_values=["csv", "json", "excel"]
        )
        is_valid, error = param.validate("csv")
        assert is_valid is True

    def test_allowed_values_invalid(self):
        """Test validation with value not in allowed values."""
        param = ParameterDefinition(
            name="format",
            param_type=ParameterType.STRING,
            allowed_values=["csv", "json", "excel"]
        )
        is_valid, error = param.validate("pdf")
        assert is_valid is False

    def test_integer_min_value(self):
        """Test integer minimum value validation."""
        param = ParameterDefinition(
            name="limit",
            param_type=ParameterType.INTEGER,
            min_value=1
        )
        is_valid, error = param.validate(0)
        assert is_valid is False
        assert "minimum" in error.lower()

    def test_integer_max_value(self):
        """Test integer maximum value validation."""
        param = ParameterDefinition(
            name="limit",
            param_type=ParameterType.INTEGER,
            max_value=100
        )
        is_valid, error = param.validate(150)
        assert is_valid is False
        assert "maximum" in error.lower()

    def test_integer_valid_range(self):
        """Test integer within valid range."""
        param = ParameterDefinition(
            name="limit",
            param_type=ParameterType.INTEGER,
            min_value=1,
            max_value=100
        )
        is_valid, error = param.validate(50)
        assert is_valid is True


class TestExtractedParameters:
    """Tests for ExtractedParameters dataclass."""

    def test_empty_parameters_valid(self):
        """Test empty parameters are valid if no required missing."""
        params = ExtractedParameters()
        assert params.is_valid() is True

    def test_missing_required_invalid(self):
        """Test parameters with missing required are invalid."""
        params = ExtractedParameters(
            missing_required=["dataset_name"]
        )
        assert params.is_valid() is False

    def test_validation_errors_invalid(self):
        """Test parameters with validation errors are invalid."""
        params = ExtractedParameters(
            validation_errors=["Invalid date format"]
        )
        assert params.is_valid() is False

    def test_to_dict(self):
        """Test converting parameters to dict."""
        params = ExtractedParameters(
            dataset_name="sales",
            column_names=["revenue", "date"],
            limit=100
        )
        result = params.to_dict()
        assert result["dataset_name"] == "sales"
        assert result["column_names"] == ["revenue", "date"]
        assert result["limit"] == 100

    def test_to_dict_with_date_range(self):
        """Test to_dict includes date range."""
        params = ExtractedParameters(
            date_range=DateRange(
                start_date=date(2024, 1, 1),
                end_date=date(2024, 12, 31)
            )
        )
        result = params.to_dict()
        assert result["date_range"]["start_date"] == "2024-01-01"
        assert result["date_range"]["end_date"] == "2024-12-31"

    def test_missing_parameters_summary(self):
        """Test getting missing parameters summary."""
        params = ExtractedParameters(
            missing_required=["dataset_name", "column_names"]
        )
        summary = params.get_missing_parameters_summary()
        assert "dataset_name" in summary
        assert "column_names" in summary


class TestParameterExtractor:
    """Tests for ParameterExtractor."""

    def test_init_with_client(self):
        """Test initializing with a provided client."""
        mock_client = Mock()
        extractor = ParameterExtractor(bedrock_client=mock_client)
        assert extractor._bedrock_client == mock_client

    def test_extract_empty_message(self):
        """Test extracting from empty message."""
        extractor = ParameterExtractor()
        result = extractor.extract("", Intent.DATA_QUERY)
        
        assert "dataset_name" in result.missing_required
        assert "Empty user message" in result.validation_errors

    @patch.object(ParameterExtractor, '_invoke_bedrock')
    def test_extract_success(self, mock_invoke):
        """Test successful parameter extraction."""
        mock_invoke.return_value = json.dumps({
            "dataset_name": "sales",
            "column_names": ["revenue", "date"],
            "limit": 100
        })
        
        extractor = ParameterExtractor(bedrock_client=Mock())
        result = extractor.extract(
            "Show me revenue and date from sales table limit 100",
            Intent.DATA_QUERY
        )
        
        assert result.dataset_name == "sales"
        assert "revenue" in result.column_names
        assert result.limit == 100

    @patch.object(ParameterExtractor, '_invoke_bedrock')
    def test_extract_with_date_range(self, mock_invoke):
        """Test extracting date range parameters."""
        mock_invoke.return_value = json.dumps({
            "dataset_name": "sales",
            "date_range": {
                "start_date": "2024-01-01",
                "end_date": "2024-12-31"
            }
        })
        
        extractor = ParameterExtractor(bedrock_client=Mock())
        result = extractor.extract(
            "Get sales from January to December 2024",
            Intent.DATA_QUERY
        )
        
        assert result.date_range is not None
        assert result.date_range.start_date == date(2024, 1, 1)
        assert result.date_range.end_date == date(2024, 12, 31)

    @patch.object(ParameterExtractor, '_invoke_bedrock')
    def test_extract_with_filter_conditions(self, mock_invoke):
        """Test extracting filter conditions."""
        mock_invoke.return_value = json.dumps({
            "dataset_name": "customers",
            "filter_conditions": [
                {"column": "status", "operator": "=", "value": "active"},
                {"column": "balance", "operator": ">", "value": 1000}
            ]
        })
        
        extractor = ParameterExtractor(bedrock_client=Mock())
        result = extractor.extract(
            "Get active customers with balance over 1000",
            Intent.DATA_QUERY
        )
        
        assert len(result.filter_conditions) == 2
        assert result.filter_conditions[0].column == "status"
        assert result.filter_conditions[0].operator == FilterOperator.EQUALS

    @patch.object(ParameterExtractor, '_invoke_bedrock')
    def test_extract_visualization_type(self, mock_invoke):
        """Test extracting visualization type."""
        mock_invoke.return_value = json.dumps({
            "dataset_name": "sales",
            "visualization_type": "bar_chart",
            "column_names": ["category", "revenue"]
        })
        
        extractor = ParameterExtractor(bedrock_client=Mock())
        result = extractor.extract(
            "Create a bar chart of revenue by category from sales",
            Intent.VISUALIZATION
        )
        
        assert result.visualization_type == VisualizationType.BAR_CHART

    @patch.object(ParameterExtractor, '_invoke_bedrock')
    def test_extract_export_format(self, mock_invoke):
        """Test extracting export format."""
        mock_invoke.return_value = json.dumps({
            "dataset_name": "report",
            "export_format": "csv"
        })
        
        extractor = ParameterExtractor(bedrock_client=Mock())
        result = extractor.extract(
            "Export the report to CSV",
            Intent.EXPORT
        )
        
        assert result.export_format == ExportFormat.CSV

    def test_rule_based_extract_dataset_name(self):
        """Test rule-based extraction of dataset name."""
        extractor = ParameterExtractor()
        result = extractor._rule_based_extract(
            "Get data from the sales dataset",
            Intent.DATA_QUERY
        )
        
        assert result.dataset_name == "sales"

    def test_rule_based_extract_visualization_type(self):
        """Test rule-based extraction of visualization type."""
        extractor = ParameterExtractor()
        result = extractor._rule_based_extract(
            "Create a pie chart",
            Intent.VISUALIZATION
        )
        
        assert result.visualization_type == VisualizationType.PIE_CHART

    def test_rule_based_extract_export_format(self):
        """Test rule-based extraction of export format."""
        extractor = ParameterExtractor()
        result = extractor._rule_based_extract(
            "Export to excel",
            Intent.EXPORT
        )
        
        assert result.export_format == ExportFormat.EXCEL

    def test_rule_based_extract_date_range_last_days(self):
        """Test rule-based extraction of relative date range."""
        extractor = ParameterExtractor()
        result = extractor._rule_based_extract(
            "Show data from last 30 days",
            Intent.DATA_QUERY
        )
        
        assert result.date_range is not None
        assert result.date_range.relative_description == "last 30 days"
        expected_start = date.today() - timedelta(days=30)
        assert result.date_range.start_date == expected_start

    def test_rule_based_extract_limit(self):
        """Test rule-based extraction of limit."""
        extractor = ParameterExtractor()
        result = extractor._rule_based_extract(
            "Show top 50 records",
            Intent.DATA_QUERY
        )
        
        assert result.limit == 50

    def test_rule_based_extract_session_action(self):
        """Test rule-based extraction of session action."""
        extractor = ParameterExtractor()
        result = extractor._rule_based_extract(
            "Clear my session history",
            Intent.SESSION_MANAGEMENT
        )
        
        assert result.session_action == "clear"

    def test_rule_based_extract_aggregation(self):
        """Test rule-based extraction of aggregation function."""
        extractor = ParameterExtractor()
        result = extractor._rule_based_extract(
            "Calculate the average revenue",
            Intent.STATISTICS
        )
        
        assert result.aggregation_function == "avg"

    def test_extract_validates_required_params(self):
        """Test that extraction validates required parameters."""
        extractor = ParameterExtractor()
        result = extractor._rule_based_extract(
            "Create a chart",
            Intent.VISUALIZATION
        )
        extractor._validate_and_check_required(result, Intent.VISUALIZATION)
        
        assert "dataset_name" in result.missing_required
        assert "visualization_type" in result.missing_required or result.visualization_type is None

    def test_extract_with_fallback(self):
        """Test extract_with_fallback uses rule-based on error."""
        extractor = ParameterExtractor()
        result = extractor.extract_with_fallback(
            "Get data from sales table",
            Intent.DATA_QUERY
        )
        
        assert result.dataset_name == "sales"
        assert result.raw_extraction == "Rule-based extraction"
