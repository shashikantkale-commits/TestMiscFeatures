"""
Unit tests for Clarification Generation module.
"""
import pytest
from unittest.mock import Mock, patch
import json

from src.nlu_engine.intent_classification import Intent, IntentResult
from src.nlu_engine.parameter_extraction import ExtractedParameters, DateRange
from src.nlu_engine.parameter_extraction.parameters import VisualizationType, FilterCondition, FilterOperator
from src.nlu_engine.clarification import (
    ClarificationGenerator,
    ClarificationPrompt,
    ClarificationType,
)


class TestClarificationPrompt:
    """Tests for ClarificationPrompt dataclass."""

    def test_basic_creation(self):
        """Test creating a basic clarification prompt."""
        prompt = ClarificationPrompt(
            message="Which dataset would you like to use?",
            clarification_type=ClarificationType.MISSING_PARAMETER
        )
        assert prompt.message == "Which dataset would you like to use?"
        assert prompt.clarification_type == ClarificationType.MISSING_PARAMETER
        assert prompt.follow_up_required is True

    def test_with_suggestions(self):
        """Test prompt with suggestions."""
        prompt = ClarificationPrompt(
            message="Please specify the format",
            clarification_type=ClarificationType.MISSING_PARAMETER,
            suggestions=["CSV", "Excel", "JSON"]
        )
        assert len(prompt.suggestions) == 3

    def test_with_options(self):
        """Test prompt with options."""
        prompt = ClarificationPrompt(
            message="Select a visualization type",
            clarification_type=ClarificationType.MISSING_PARAMETER,
            options=[
                {"text": "Bar Chart", "value": "bar_chart"},
                {"text": "Line Chart", "value": "line_chart"}
            ]
        )
        assert len(prompt.options) == 2
        assert prompt.options[0]["value"] == "bar_chart"

    def test_to_dict(self):
        """Test converting prompt to dict."""
        prompt = ClarificationPrompt(
            message="Test message",
            clarification_type=ClarificationType.AMBIGUOUS_INTENT,
            parameter_name="dataset_name"
        )
        result = prompt.to_dict()
        assert result["message"] == "Test message"
        assert result["clarification_type"] == "ambiguous_intent"
        assert result["parameter_name"] == "dataset_name"

    def test_format_for_display(self):
        """Test formatting prompt for display."""
        prompt = ClarificationPrompt(
            message="Which dataset?",
            clarification_type=ClarificationType.MISSING_PARAMETER,
            suggestions=["sales", "customers"],
            options=[
                {"text": "Sales Dataset", "value": "sales"},
                {"text": "Customers Dataset", "value": "customers"}
            ]
        )
        display = prompt.format_for_display()
        assert "Which dataset?" in display
        assert "Suggestions:" in display
        assert "Options:" in display


class TestClarificationGenerator:
    """Tests for ClarificationGenerator."""

    def test_init_with_client(self):
        """Test initializing with a provided client."""
        mock_client = Mock()
        generator = ClarificationGenerator(bedrock_client=mock_client)
        assert generator._bedrock_client == mock_client

    def test_should_clarify_ambiguous_intent(self):
        """Test that ambiguous intent requires clarification."""
        generator = ClarificationGenerator()
        intent_result = IntentResult(
            primary_intent=Intent.DATA_QUERY,
            confidence=0.5,
            is_ambiguous=True
        )
        params = ExtractedParameters()
        
        assert generator.should_clarify(intent_result, params) is True

    def test_should_clarify_unknown_intent(self):
        """Test that unknown intent requires clarification."""
        generator = ClarificationGenerator()
        intent_result = IntentResult(
            primary_intent=Intent.UNKNOWN,
            confidence=0.0
        )
        params = ExtractedParameters()
        
        assert generator.should_clarify(intent_result, params) is True

    def test_should_clarify_missing_required(self):
        """Test that missing required params require clarification."""
        generator = ClarificationGenerator()
        intent_result = IntentResult(
            primary_intent=Intent.DATA_QUERY,
            confidence=0.9
        )
        params = ExtractedParameters(missing_required=["dataset_name"])
        
        assert generator.should_clarify(intent_result, params) is True

    def test_should_clarify_validation_errors(self):
        """Test that validation errors require clarification."""
        generator = ClarificationGenerator()
        intent_result = IntentResult(
            primary_intent=Intent.DATA_QUERY,
            confidence=0.9
        )
        params = ExtractedParameters(validation_errors=["Invalid date format"])
        
        assert generator.should_clarify(intent_result, params) is True

    def test_should_not_clarify_valid_request(self):
        """Test that valid request doesn't require clarification."""
        generator = ClarificationGenerator()
        intent_result = IntentResult(
            primary_intent=Intent.DATASET_INFO,
            confidence=0.9
        )
        params = ExtractedParameters()
        
        assert generator.should_clarify(intent_result, params) is False

    def test_generate_intent_clarification(self):
        """Test generating clarification for ambiguous intent."""
        generator = ClarificationGenerator()
        intent_result = IntentResult(
            primary_intent=Intent.DATA_QUERY,
            confidence=0.5,
            is_ambiguous=True,
            secondary_intents=[(Intent.VISUALIZATION, 0.4)]
        )
        params = ExtractedParameters()
        
        result = generator.generate("Show me the sales data", intent_result, params)
        
        assert result is not None
        assert result.clarification_type == ClarificationType.AMBIGUOUS_INTENT

    def test_generate_missing_dataset_clarification(self):
        """Test generating clarification for missing dataset."""
        generator = ClarificationGenerator()
        intent_result = IntentResult(
            primary_intent=Intent.DATA_QUERY,
            confidence=0.9
        )
        params = ExtractedParameters(missing_required=["dataset_name"])
        
        result = generator.generate("Get all records", intent_result, params)
        
        assert result is not None
        assert result.clarification_type == ClarificationType.MISSING_PARAMETER
        assert result.parameter_name == "dataset_name"
        assert "dataset" in result.message.lower()

    def test_generate_missing_visualization_type_clarification(self):
        """Test generating clarification for missing visualization type."""
        generator = ClarificationGenerator()
        intent_result = IntentResult(
            primary_intent=Intent.VISUALIZATION,
            confidence=0.9
        )
        params = ExtractedParameters(missing_required=["visualization_type"])
        
        result = generator.generate("Create a chart from sales", intent_result, params)
        
        assert result is not None
        assert result.parameter_name == "visualization_type"

    def test_generate_missing_export_format_clarification(self):
        """Test generating clarification for missing export format."""
        generator = ClarificationGenerator()
        intent_result = IntentResult(
            primary_intent=Intent.EXPORT,
            confidence=0.9
        )
        params = ExtractedParameters(missing_required=["export_format"])
        
        result = generator.generate("Export the data", intent_result, params)
        
        assert result is not None
        assert result.parameter_name == "export_format"

    def test_generate_validation_error_clarification(self):
        """Test generating clarification for validation errors."""
        generator = ClarificationGenerator()
        intent_result = IntentResult(
            primary_intent=Intent.DATA_QUERY,
            confidence=0.9
        )
        params = ExtractedParameters(validation_errors=["Invalid date format"])
        
        result = generator.generate("Get data from invalid-date", intent_result, params)
        
        assert result is not None
        assert result.clarification_type == ClarificationType.INVALID_PARAMETER

    def test_generate_with_available_datasets(self):
        """Test generating clarification with available datasets."""
        generator = ClarificationGenerator()
        intent_result = IntentResult(
            primary_intent=Intent.DATA_QUERY,
            confidence=0.9
        )
        params = ExtractedParameters(missing_required=["dataset_name"])
        
        result = generator.generate(
            "Get all records",
            intent_result,
            params,
            available_datasets=["sales", "customers", "products"]
        )
        
        assert result is not None
        assert len(result.options) > 0

    def test_generate_returns_none_when_no_clarification_needed(self):
        """Test that generate returns None when no clarification is needed."""
        generator = ClarificationGenerator()
        intent_result = IntentResult(
            primary_intent=Intent.DATASET_INFO,
            confidence=0.9
        )
        params = ExtractedParameters()
        
        result = generator.generate("What datasets are available?", intent_result, params)
        
        assert result is None

    def test_generate_confirmation_prompt(self):
        """Test generating a confirmation prompt."""
        generator = ClarificationGenerator()
        intent_result = IntentResult(
            primary_intent=Intent.DATA_QUERY,
            confidence=0.95
        )
        params = ExtractedParameters(
            dataset_name="sales",
            column_names=["revenue", "date"],
            limit=100
        )
        
        result = generator.generate_confirmation_prompt(intent_result, params)
        
        assert result is not None
        assert result.clarification_type == ClarificationType.CONFIRMATION_NEEDED
        assert len(result.options) == 3
        assert "sales" in result.message

    def test_format_params_summary(self):
        """Test formatting parameters summary."""
        generator = ClarificationGenerator()
        params = ExtractedParameters(
            dataset_name="sales",
            column_names=["revenue", "date"],
            visualization_type=VisualizationType.BAR_CHART,
            limit=50
        )
        
        summary = generator._format_params_summary(params)
        
        assert "sales" in summary
        assert "revenue" in summary
        assert "bar" in summary.lower()
        assert "50" in summary

    def test_get_intent_template_key_data_viz(self):
        """Test getting template key for data/viz ambiguity."""
        generator = ClarificationGenerator()
        
        key = generator._get_intent_template_key(
            Intent.DATA_QUERY,
            [(Intent.VISUALIZATION, 0.4)]
        )
        
        assert key == "ambiguous_data_viz"

    def test_get_intent_template_key_query_stats(self):
        """Test getting template key for query/stats ambiguity."""
        generator = ClarificationGenerator()
        
        key = generator._get_intent_template_key(
            Intent.DATA_QUERY,
            [(Intent.STATISTICS, 0.4)]
        )
        
        assert key == "ambiguous_query_stats"

    def test_get_intent_template_key_pattern_prediction(self):
        """Test getting template key for pattern/prediction ambiguity."""
        generator = ClarificationGenerator()
        
        key = generator._get_intent_template_key(
            Intent.PATTERN_DISCOVERY,
            [(Intent.COSMOS_PREDICTION, 0.4)]
        )
        
        assert key == "ambiguous_pattern_prediction"

    def test_get_intent_template_key_none(self):
        """Test getting template key when no matching ambiguity."""
        generator = ClarificationGenerator()
        
        key = generator._get_intent_template_key(
            Intent.EXPORT,
            [(Intent.SESSION_MANAGEMENT, 0.3)]
        )
        
        assert key is None
