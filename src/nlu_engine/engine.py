"""
Main NLU Engine for ANDES chatbot.

This module integrates intent classification, parameter extraction,
and clarification generation into a unified NLU pipeline.
"""
from dataclasses import dataclass, field
from typing import Optional, Any, List, Dict

from .intent_classification import IntentClassifier, Intent, IntentResult
from .parameter_extraction import ParameterExtractor, ExtractedParameters
from .clarification import ClarificationGenerator, ClarificationPrompt


@dataclass
class NLUResult:
    """Complete result of NLU processing."""
    user_message: str
    intent_result: IntentResult
    extracted_parameters: ExtractedParameters
    clarification_needed: bool = False
    clarification_prompt: Optional[ClarificationPrompt] = None
    is_ready_for_execution: bool = False
    processing_errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "user_message": self.user_message,
            "intent": self.intent_result.primary_intent.value,
            "intent_confidence": self.intent_result.confidence,
            "is_ambiguous": self.intent_result.is_ambiguous,
            "parameters": self.extracted_parameters.to_dict(),
            "clarification_needed": self.clarification_needed,
            "clarification": self.clarification_prompt.to_dict() if self.clarification_prompt else None,
            "is_ready_for_execution": self.is_ready_for_execution,
            "processing_errors": self.processing_errors,
        }


class NLUEngine:
    """
    Natural Language Understanding Engine for ANDES chatbot.
    
    This engine processes user messages through a pipeline of:
    1. Intent classification using AWS Bedrock
    2. Parameter extraction based on identified intent
    3. Clarification generation when needed
    """

    def __init__(
        self,
        bedrock_client: Optional[Any] = None,
        model_id: str = "anthropic.claude-3-sonnet-20240229-v1:0",
        use_fallback: bool = True,
    ):
        """
        Initialize the NLU Engine.
        
        Args:
            bedrock_client: Boto3 Bedrock runtime client. If None, will be created on demand.
            model_id: The Bedrock model ID to use.
            use_fallback: Whether to use rule-based fallback when Bedrock is unavailable.
        """
        self.intent_classifier = IntentClassifier(
            bedrock_client=bedrock_client,
            model_id=model_id
        )
        self.parameter_extractor = ParameterExtractor(
            bedrock_client=bedrock_client,
            model_id=model_id
        )
        self.clarification_generator = ClarificationGenerator(
            bedrock_client=bedrock_client,
            model_id=model_id
        )
        self.use_fallback = use_fallback
        self._available_datasets: Optional[List[str]] = None
        self._available_columns: Optional[Dict[str, List[str]]] = None

    def set_available_datasets(self, datasets: List[str]) -> None:
        """Set the list of available datasets for better clarification suggestions."""
        self._available_datasets = datasets

    def set_available_columns(self, columns: Dict[str, List[str]]) -> None:
        """Set the available columns per dataset for better clarification suggestions."""
        self._available_columns = columns

    def process(self, user_message: str) -> NLUResult:
        """
        Process a user message through the NLU pipeline.
        
        Args:
            user_message: The user's input message.
            
        Returns:
            NLUResult containing intent, parameters, and any clarification needed.
        """
        result = NLUResult(
            user_message=user_message,
            intent_result=IntentResult(primary_intent=Intent.UNKNOWN, confidence=0.0),
            extracted_parameters=ExtractedParameters(),
        )

        if not user_message or not user_message.strip():
            result.processing_errors.append("Empty user message")
            result.clarification_needed = True
            result.clarification_prompt = ClarificationPrompt(
                message="I didn't receive a message. How can I help you today?",
                clarification_type=ClarificationPrompt.__class__,
                suggestions=[
                    "Ask about available datasets",
                    "Query data from a dataset",
                    "Create a visualization",
                    "Get statistical summaries",
                ],
            )
            return result

        try:
            if self.use_fallback:
                result.intent_result = self.intent_classifier.classify_with_fallback(user_message)
            else:
                result.intent_result = self.intent_classifier.classify(user_message)
        except Exception as e:
            result.processing_errors.append(f"Intent classification failed: {str(e)}")
            # Fall back to rule-based classification
            try:
                result.intent_result = self.intent_classifier._rule_based_classify(user_message)
            except Exception:
                result.intent_result = IntentResult(
                    primary_intent=Intent.UNKNOWN,
                    confidence=0.0,
                    is_ambiguous=True,
                )

        if result.intent_result.primary_intent != Intent.UNKNOWN:
            try:
                if self.use_fallback:
                    result.extracted_parameters = self.parameter_extractor.extract_with_fallback(
                        user_message, result.intent_result.primary_intent
                    )
                else:
                    result.extracted_parameters = self.parameter_extractor.extract(
                        user_message, result.intent_result.primary_intent
                    )
            except Exception as e:
                result.processing_errors.append(f"Parameter extraction failed: {str(e)}")

        result.clarification_needed = self.clarification_generator.should_clarify(
            result.intent_result, result.extracted_parameters
        )

        if result.clarification_needed:
            result.clarification_prompt = self.clarification_generator.generate(
                user_message,
                result.intent_result,
                result.extracted_parameters,
                self._available_datasets,
                self._available_columns,
            )
            result.is_ready_for_execution = False
        else:
            result.is_ready_for_execution = True

        return result

    def process_with_context(
        self,
        user_message: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        previous_intent: Optional[Intent] = None,
    ) -> NLUResult:
        """
        Process a user message with conversation context.
        
        Args:
            user_message: The user's input message.
            conversation_history: List of previous messages in the conversation.
            previous_intent: The intent from the previous turn.
            
        Returns:
            NLUResult with context-aware processing.
        """
        result = self.process(user_message)

        if result.intent_result.is_ambiguous and previous_intent:
            if self._is_follow_up_response(user_message, previous_intent):
                result.intent_result = IntentResult(
                    primary_intent=previous_intent,
                    confidence=0.8,
                    is_ambiguous=False,
                )
                result.extracted_parameters = self.parameter_extractor.extract_with_fallback(
                    user_message, previous_intent
                )
                result.clarification_needed = self.clarification_generator.should_clarify(
                    result.intent_result, result.extracted_parameters
                )
                if result.clarification_needed:
                    result.clarification_prompt = self.clarification_generator.generate(
                        user_message,
                        result.intent_result,
                        result.extracted_parameters,
                        self._available_datasets,
                        self._available_columns,
                    )
                else:
                    result.is_ready_for_execution = True

        return result

    def _is_follow_up_response(self, message: str, previous_intent: Intent) -> bool:
        """Check if the message appears to be a follow-up to a previous clarification."""
        message_lower = message.lower().strip()
        
        short_responses = ["yes", "no", "ok", "okay", "sure", "1", "2", "3", "4", "5"]
        if message_lower in short_responses:
            return True
        
        if len(message.split()) <= 5:
            return True
        
        return False

    def get_intent_from_response(
        self,
        response: str,
        clarification_prompt: ClarificationPrompt,
    ) -> Optional[Intent]:
        """
        Get the intent from a user's response to a clarification prompt.
        
        Args:
            response: The user's response to the clarification.
            clarification_prompt: The clarification prompt that was shown.
            
        Returns:
            The selected Intent if determinable, None otherwise.
        """
        response_lower = response.lower().strip()
        
        if clarification_prompt.options:
            try:
                index = int(response) - 1
                if 0 <= index < len(clarification_prompt.options):
                    value = clarification_prompt.options[index].get("value", "")
                    return Intent.from_string(value)
            except (ValueError, IndexError):
                pass
            
            for option in clarification_prompt.options:
                if response_lower in option.get("text", "").lower() or response_lower == option.get("value", "").lower():
                    return Intent.from_string(option.get("value", ""))
        
        return None

    def validate_and_prepare(self, result: NLUResult) -> Dict[str, Any]:
        """
        Validate the NLU result and prepare it for execution.
        
        Args:
            result: The NLU result to validate.
            
        Returns:
            Dictionary with execution-ready data or validation errors.
        """
        if not result.is_ready_for_execution:
            return {
                "ready": False,
                "clarification_needed": result.clarification_needed,
                "clarification": result.clarification_prompt.to_dict() if result.clarification_prompt else None,
                "errors": result.processing_errors,
            }

        return {
            "ready": True,
            "intent": result.intent_result.primary_intent.value,
            "confidence": result.intent_result.confidence,
            "parameters": result.extracted_parameters.to_dict(),
        }
