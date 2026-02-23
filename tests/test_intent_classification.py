"""
Unit tests for Intent Classification module.
"""
import pytest
from unittest.mock import Mock, patch, MagicMock
import json

from src.nlu_engine.intent_classification import IntentClassifier, Intent, IntentResult
from src.nlu_engine.intent_classification.intents import INTENT_DESCRIPTIONS


class TestIntent:
    """Tests for Intent enum."""

    def test_from_string_valid_value(self):
        """Test converting valid string value to Intent."""
        assert Intent.from_string("dataset_info") == Intent.DATASET_INFO
        assert Intent.from_string("DATA_QUERY") == Intent.DATA_QUERY
        assert Intent.from_string("statistics") == Intent.STATISTICS

    def test_from_string_valid_name(self):
        """Test converting valid intent name to Intent."""
        assert Intent.from_string("DATASET_INFO") == Intent.DATASET_INFO
        assert Intent.from_string("data_query") == Intent.DATA_QUERY

    def test_from_string_invalid(self):
        """Test that invalid string returns UNKNOWN."""
        assert Intent.from_string("invalid_intent") == Intent.UNKNOWN
        assert Intent.from_string("") == Intent.UNKNOWN
        assert Intent.from_string("random") == Intent.UNKNOWN

    def test_all_intents_have_descriptions(self):
        """Test that all intents have descriptions."""
        for intent in Intent:
            assert intent in INTENT_DESCRIPTIONS


class TestIntentResult:
    """Tests for IntentResult dataclass."""

    def test_basic_creation(self):
        """Test basic IntentResult creation."""
        result = IntentResult(
            primary_intent=Intent.DATA_QUERY,
            confidence=0.95
        )
        assert result.primary_intent == Intent.DATA_QUERY
        assert result.confidence == 0.95
        assert result.is_ambiguous is False

    def test_ambiguous_with_low_confidence(self):
        """Test that low confidence with secondary intents is marked ambiguous."""
        result = IntentResult(
            primary_intent=Intent.DATA_QUERY,
            confidence=0.5,
            secondary_intents=[(Intent.STATISTICS, 0.4)]
        )
        assert result.is_ambiguous is True

    def test_not_ambiguous_with_high_confidence(self):
        """Test that high confidence is not marked ambiguous."""
        result = IntentResult(
            primary_intent=Intent.DATA_QUERY,
            confidence=0.9,
            secondary_intents=[(Intent.STATISTICS, 0.1)]
        )
        assert result.is_ambiguous is False

    def test_get_description(self):
        """Test getting intent description."""
        result = IntentResult(
            primary_intent=Intent.VISUALIZATION,
            confidence=0.8
        )
        description = result.get_description()
        assert "chart" in description.lower() or "visual" in description.lower()


class TestIntentClassifier:
    """Tests for IntentClassifier."""

    def test_init_with_client(self):
        """Test initializing with a provided client."""
        mock_client = Mock()
        classifier = IntentClassifier(bedrock_client=mock_client)
        assert classifier._bedrock_client == mock_client

    def test_init_without_client(self):
        """Test initializing without a client (lazy init)."""
        classifier = IntentClassifier()
        assert classifier._bedrock_client is None
        assert classifier._client_initialized is False

    def test_classify_empty_message(self):
        """Test classifying empty message returns UNKNOWN."""
        classifier = IntentClassifier()
        result = classifier.classify("")
        assert result.primary_intent == Intent.UNKNOWN
        assert result.confidence == 0.0
        assert result.is_ambiguous is True

    def test_classify_whitespace_only(self):
        """Test classifying whitespace-only message."""
        classifier = IntentClassifier()
        result = classifier.classify("   \n\t  ")
        assert result.primary_intent == Intent.UNKNOWN

    @patch.object(IntentClassifier, '_invoke_bedrock')
    def test_classify_success(self, mock_invoke):
        """Test successful classification with Bedrock."""
        mock_invoke.return_value = json.dumps({
            "primary_intent": "DATA_QUERY",
            "confidence": 0.92,
            "secondary_intents": [],
            "reasoning": "User wants to retrieve data"
        })
        
        classifier = IntentClassifier(bedrock_client=Mock())
        result = classifier.classify("Show me all sales data")
        
        assert result.primary_intent == Intent.DATA_QUERY
        assert result.confidence == 0.92
        assert result.is_ambiguous is False

    @patch.object(IntentClassifier, '_invoke_bedrock')
    def test_classify_with_secondary_intents(self, mock_invoke):
        """Test classification with secondary intents."""
        mock_response = json.dumps({
            "primary_intent": "DATA_QUERY",
            "confidence": 0.6,
            "secondary_intents": [
                {"intent": "STATISTICS", "confidence": 0.3}
            ],
            "reasoning": "Could be query or statistics"
        })
        mock_invoke.return_value = mock_response
        
        mock_client = Mock()
        classifier = IntentClassifier(bedrock_client=mock_client)
        # Directly parse the response to test the parsing logic
        result = classifier._parse_classification_response(mock_response)
        
        assert result.primary_intent == Intent.DATA_QUERY
        assert result.is_ambiguous is True
        assert len(result.secondary_intents) == 1
        assert result.secondary_intents[0][0] == Intent.STATISTICS

    @patch.object(IntentClassifier, '_invoke_bedrock')
    def test_classify_handles_json_parse_error(self, mock_invoke):
        """Test handling of JSON parse errors."""
        mock_invoke.return_value = "Invalid JSON response"
        
        classifier = IntentClassifier(bedrock_client=Mock())
        result = classifier.classify("Test message")
        
        assert result.primary_intent == Intent.UNKNOWN
        assert result.is_ambiguous is True

    def test_rule_based_classify_dataset_info(self):
        """Test rule-based classification for dataset info."""
        classifier = IntentClassifier()
        result = classifier._rule_based_classify("What datasets are available?")
        
        assert result.primary_intent == Intent.DATASET_INFO

    def test_rule_based_classify_data_query(self):
        """Test rule-based classification for data query."""
        classifier = IntentClassifier()
        result = classifier._rule_based_classify("Get all records from the sales table")
        
        assert result.primary_intent == Intent.DATA_QUERY

    def test_rule_based_classify_statistics(self):
        """Test rule-based classification for statistics."""
        classifier = IntentClassifier()
        result = classifier._rule_based_classify("Calculate the average revenue")
        
        assert result.primary_intent == Intent.STATISTICS

    def test_rule_based_classify_visualization(self):
        """Test rule-based classification for visualization."""
        classifier = IntentClassifier()
        result = classifier._rule_based_classify("Create a bar chart of monthly sales")
        
        assert result.primary_intent == Intent.VISUALIZATION

    def test_rule_based_classify_pattern_discovery(self):
        """Test rule-based classification for pattern discovery."""
        classifier = IntentClassifier()
        result = classifier._rule_based_classify("Find unusual patterns in the data")
        
        assert result.primary_intent == Intent.PATTERN_DISCOVERY

    def test_rule_based_classify_cosmos_prediction(self):
        """Test rule-based classification for COSMOS prediction."""
        classifier = IntentClassifier()
        result = classifier._rule_based_classify("Predict next month's sales")
        
        assert result.primary_intent == Intent.COSMOS_PREDICTION

    def test_rule_based_classify_export(self):
        """Test rule-based classification for export."""
        classifier = IntentClassifier()
        result = classifier._rule_based_classify("Export the results to CSV")
        
        assert result.primary_intent == Intent.EXPORT

    def test_rule_based_classify_session_management(self):
        """Test rule-based classification for session management."""
        classifier = IntentClassifier()
        result = classifier._rule_based_classify("Clear my session history")
        
        assert result.primary_intent == Intent.SESSION_MANAGEMENT

    def test_rule_based_classify_unknown(self):
        """Test rule-based classification returns UNKNOWN for unrecognized."""
        classifier = IntentClassifier()
        result = classifier._rule_based_classify("Hello, how are you doing today?")
        
        assert result.primary_intent == Intent.UNKNOWN

    def test_classify_with_fallback(self):
        """Test classify_with_fallback uses rule-based on error."""
        classifier = IntentClassifier()
        result = classifier.classify_with_fallback("Show me the chart of sales")
        
        assert result.primary_intent in [Intent.VISUALIZATION, Intent.DATA_QUERY]
        assert result.raw_response == "Rule-based classification"
