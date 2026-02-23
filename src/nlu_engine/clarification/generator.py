"""
Clarification Generator for ANDES NLU Engine.
"""
import json
from typing import Optional, Any, List, Dict

from ..intent_classification.intents import Intent, IntentResult, INTENT_DESCRIPTIONS
from ..parameter_extraction.parameters import ExtractedParameters
from .prompts import (
    ClarificationPrompt,
    ClarificationType,
    INTENT_CLARIFICATION_TEMPLATES,
    PARAMETER_CLARIFICATION_TEMPLATES,
)


class ClarificationGenerator:
    """
    Generates clarification prompts when user intent is ambiguous
    or when required parameters are missing.
    """

    CLARIFICATION_PROMPT_TEMPLATE = """You are a helpful assistant for the ANDES data analytics chatbot.
Generate a natural, conversational clarification prompt for the user based on the following context.

User's original message: "{user_message}"
Identified intent: {intent} (confidence: {confidence})
{secondary_intents_info}
Missing parameters: {missing_parameters}
Validation errors: {validation_errors}

Generate a friendly clarification message that:
1. Acknowledges what the user wants to do
2. Asks for the specific missing information or clarification needed
3. Provides helpful examples or suggestions
4. Keeps the tone conversational and helpful

Respond with a JSON object:
{{
    "message": "The main clarification message",
    "suggestions": ["Suggestion 1", "Suggestion 2"],
    "options": [{{"text": "Option 1", "value": "option1"}}]
}}

Respond only with the JSON object."""

    def __init__(self, bedrock_client: Optional[Any] = None, model_id: str = "anthropic.claude-3-sonnet-20240229-v1:0"):
        """
        Initialize the clarification generator.
        
        Args:
            bedrock_client: Boto3 Bedrock runtime client. If None, will be created on demand.
            model_id: The Bedrock model ID to use for generation.
        """
        self._bedrock_client = bedrock_client
        self.model_id = model_id
        self._client_initialized = False

    @property
    def bedrock_client(self):
        """Lazy initialization of Bedrock client."""
        if self._bedrock_client is None and not self._client_initialized:
            try:
                import boto3
                self._bedrock_client = boto3.client("bedrock-runtime")
                self._client_initialized = True
            except Exception as e:
                raise RuntimeError(f"Failed to initialize Bedrock client: {e}")
        return self._bedrock_client

    def generate(
        self,
        user_message: str,
        intent_result: IntentResult,
        extracted_params: ExtractedParameters,
        available_datasets: Optional[List[str]] = None,
        available_columns: Optional[Dict[str, List[str]]] = None,
    ) -> Optional[ClarificationPrompt]:
        """
        Generate a clarification prompt if needed.
        
        Args:
            user_message: The original user message.
            intent_result: The result of intent classification.
            extracted_params: The extracted parameters.
            available_datasets: List of available dataset names for suggestions.
            available_columns: Dict mapping dataset names to column lists.
            
        Returns:
            ClarificationPrompt if clarification is needed, None otherwise.
        """
        if intent_result.is_ambiguous:
            return self._generate_intent_clarification(user_message, intent_result)
        
        if extracted_params.missing_required:
            return self._generate_parameter_clarification(
                user_message,
                intent_result.primary_intent,
                extracted_params.missing_required,
                available_datasets,
                available_columns,
            )
        
        if extracted_params.validation_errors:
            return self._generate_validation_clarification(
                user_message,
                extracted_params.validation_errors,
            )
        
        return None

    def _generate_intent_clarification(
        self,
        user_message: str,
        intent_result: IntentResult,
    ) -> ClarificationPrompt:
        """Generate clarification for ambiguous intent."""
        primary = intent_result.primary_intent
        secondary_intents = intent_result.secondary_intents or []
        
        template_key = self._get_intent_template_key(primary, secondary_intents)
        if template_key and template_key in INTENT_CLARIFICATION_TEMPLATES:
            template = INTENT_CLARIFICATION_TEMPLATES[template_key]
            return ClarificationPrompt(
                message=template["message"],
                clarification_type=ClarificationType.AMBIGUOUS_INTENT,
                suggestions=template.get("suggestions", []),
                context={
                    "primary_intent": primary.value,
                    "confidence": intent_result.confidence,
                    "secondary_intents": [(i.value, c) for i, c in secondary_intents],
                },
            )
        
        suggestions = [
            f"{intent.name.replace('_', ' ').title()}: {INTENT_DESCRIPTIONS.get(intent, '')}"
            for intent, _ in secondary_intents[:3]
        ]
        
        if not suggestions:
            suggestions = [
                f"Query data from a dataset",
                f"Get statistics or summaries",
                f"Create a visualization",
            ]

        return ClarificationPrompt(
            message=f"I'm not entirely sure what you'd like to do. Could you please clarify your request?",
            clarification_type=ClarificationType.AMBIGUOUS_INTENT,
            suggestions=suggestions,
            options=[
                {"text": INTENT_DESCRIPTIONS.get(intent, intent.value), "value": intent.value}
                for intent, _ in secondary_intents[:4]
            ] if secondary_intents else [],
            context={
                "primary_intent": primary.value,
                "confidence": intent_result.confidence,
            },
        )

    def _get_intent_template_key(
        self,
        primary: Intent,
        secondary_intents: List[tuple[Intent, float]],
    ) -> Optional[str]:
        """Get the template key for intent clarification."""
        intent_set = {primary}
        for intent, _ in secondary_intents:
            intent_set.add(intent)
        
        if {Intent.DATA_QUERY, Intent.VISUALIZATION}.issubset(intent_set):
            return "ambiguous_data_viz"
        if {Intent.DATA_QUERY, Intent.STATISTICS}.issubset(intent_set):
            return "ambiguous_query_stats"
        if {Intent.PATTERN_DISCOVERY, Intent.COSMOS_PREDICTION}.issubset(intent_set):
            return "ambiguous_pattern_prediction"
        
        return None

    def _generate_parameter_clarification(
        self,
        user_message: str,
        intent: Intent,
        missing_params: List[str],
        available_datasets: Optional[List[str]] = None,
        available_columns: Optional[Dict[str, List[str]]] = None,
    ) -> ClarificationPrompt:
        """Generate clarification for missing parameters."""
        param_name = missing_params[0]
        
        if param_name in PARAMETER_CLARIFICATION_TEMPLATES:
            template = PARAMETER_CLARIFICATION_TEMPLATES[param_name]
            suggestions = template.get("suggestions", []).copy()
            options = []
            
            if param_name == "dataset_name" and available_datasets:
                options = [{"text": ds, "value": ds} for ds in available_datasets[:5]]
                suggestions.insert(0, f"Available datasets: {', '.join(available_datasets[:5])}")
            
            if param_name == "column_names" and available_columns:
                all_columns = []
                for cols in available_columns.values():
                    all_columns.extend(cols[:5])
                if all_columns:
                    suggestions.insert(0, f"Example columns: {', '.join(set(all_columns[:5]))}")
            
            return ClarificationPrompt(
                message=template["message"],
                clarification_type=ClarificationType.MISSING_PARAMETER,
                suggestions=suggestions,
                options=options,
                parameter_name=param_name,
                context={
                    "intent": intent.value,
                    "all_missing": missing_params,
                },
            )
        
        return ClarificationPrompt(
            message=f"I need more information to complete your request. Could you please provide the {param_name.replace('_', ' ')}?",
            clarification_type=ClarificationType.MISSING_PARAMETER,
            suggestions=[f"Please specify the {param_name.replace('_', ' ')} in your request."],
            parameter_name=param_name,
            context={
                "intent": intent.value,
                "all_missing": missing_params,
            },
        )

    def _generate_validation_clarification(
        self,
        user_message: str,
        validation_errors: List[str],
    ) -> ClarificationPrompt:
        """Generate clarification for validation errors."""
        error_messages = "\n".join(f"• {error}" for error in validation_errors)
        
        return ClarificationPrompt(
            message=f"I found some issues with your request:\n{error_messages}\n\nCould you please correct these and try again?",
            clarification_type=ClarificationType.INVALID_PARAMETER,
            suggestions=[
                "Check the parameter values and formats",
                "Ensure dates are in the correct format (YYYY-MM-DD)",
                "Verify that column and dataset names are correct",
            ],
            context={
                "validation_errors": validation_errors,
            },
        )

    def generate_with_bedrock(
        self,
        user_message: str,
        intent_result: IntentResult,
        extracted_params: ExtractedParameters,
    ) -> ClarificationPrompt:
        """
        Generate clarification using Bedrock for more natural responses.
        
        Args:
            user_message: The original user message.
            intent_result: The result of intent classification.
            extracted_params: The extracted parameters.
            
        Returns:
            Generated ClarificationPrompt.
        """
        secondary_info = ""
        if intent_result.secondary_intents:
            secondary_info = "Possible alternative intents: " + ", ".join(
                f"{i.value} ({c:.2f})" for i, c in intent_result.secondary_intents
            )

        prompt = self.CLARIFICATION_PROMPT_TEMPLATE.format(
            user_message=user_message,
            intent=intent_result.primary_intent.value,
            confidence=f"{intent_result.confidence:.2f}",
            secondary_intents_info=secondary_info,
            missing_parameters=", ".join(extracted_params.missing_required) or "None",
            validation_errors=", ".join(extracted_params.validation_errors) or "None",
        )

        try:
            response = self._invoke_bedrock(prompt)
            return self._parse_clarification_response(response, intent_result, extracted_params)
        except Exception as e:
            return self.generate(user_message, intent_result, extracted_params)

    def _invoke_bedrock(self, prompt: str) -> str:
        """Invoke Bedrock with the given prompt."""
        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 1024,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.7
        })

        response = self.bedrock_client.invoke_model(
            modelId=self.model_id,
            body=body,
            contentType="application/json",
            accept="application/json"
        )

        response_body = json.loads(response["body"].read())
        return response_body["content"][0]["text"]

    def _parse_clarification_response(
        self,
        response: str,
        intent_result: IntentResult,
        extracted_params: ExtractedParameters,
    ) -> ClarificationPrompt:
        """Parse the Bedrock response into a ClarificationPrompt."""
        import re
        
        try:
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                response = json_match.group()
            
            data = json.loads(response)
            
            clarification_type = ClarificationType.MISSING_PARAMETER
            if intent_result.is_ambiguous:
                clarification_type = ClarificationType.AMBIGUOUS_INTENT
            elif extracted_params.validation_errors:
                clarification_type = ClarificationType.INVALID_PARAMETER
            
            return ClarificationPrompt(
                message=data.get("message", "Could you please provide more information?"),
                clarification_type=clarification_type,
                suggestions=data.get("suggestions", []),
                options=data.get("options", []),
                parameter_name=extracted_params.missing_required[0] if extracted_params.missing_required else None,
                context={
                    "intent": intent_result.primary_intent.value,
                    "confidence": intent_result.confidence,
                },
            )
        except (json.JSONDecodeError, KeyError, ValueError):
            return ClarificationPrompt(
                message=response if response else "Could you please clarify your request?",
                clarification_type=ClarificationType.CONTEXT_NEEDED,
                suggestions=["Please provide more details about what you'd like to do."],
            )

    def should_clarify(
        self,
        intent_result: IntentResult,
        extracted_params: ExtractedParameters,
    ) -> bool:
        """
        Determine if clarification is needed.
        
        Args:
            intent_result: The result of intent classification.
            extracted_params: The extracted parameters.
            
        Returns:
            True if clarification is needed, False otherwise.
        """
        if intent_result.is_ambiguous:
            return True
        
        if intent_result.primary_intent == Intent.UNKNOWN:
            return True
        
        if extracted_params.missing_required:
            return True
        
        if extracted_params.validation_errors:
            return True
        
        return False

    def generate_confirmation_prompt(
        self,
        intent_result: IntentResult,
        extracted_params: ExtractedParameters,
    ) -> ClarificationPrompt:
        """
        Generate a confirmation prompt before executing a complex action.
        
        Args:
            intent_result: The result of intent classification.
            extracted_params: The extracted parameters.
            
        Returns:
            ClarificationPrompt for confirmation.
        """
        intent = intent_result.primary_intent
        params_summary = self._format_params_summary(extracted_params)
        
        action_descriptions = {
            Intent.DATA_QUERY: "retrieve data",
            Intent.STATISTICS: "calculate statistics",
            Intent.VISUALIZATION: "create a visualization",
            Intent.PATTERN_DISCOVERY: "analyze patterns",
            Intent.COSMOS_PREDICTION: "run predictions",
            Intent.EXPORT: "export data",
            Intent.SESSION_MANAGEMENT: "manage your session",
        }
        
        action = action_descriptions.get(intent, "perform this action")
        
        return ClarificationPrompt(
            message=f"I'm going to {action} with the following parameters:\n{params_summary}\n\nWould you like to proceed?",
            clarification_type=ClarificationType.CONFIRMATION_NEEDED,
            options=[
                {"text": "Yes, proceed", "value": "confirm"},
                {"text": "No, let me modify", "value": "modify"},
                {"text": "Cancel", "value": "cancel"},
            ],
            context={
                "intent": intent.value,
                "parameters": extracted_params.to_dict(),
            },
            follow_up_required=True,
        )

    def _format_params_summary(self, params: ExtractedParameters) -> str:
        """Format extracted parameters as a readable summary."""
        lines = []
        
        if params.dataset_name:
            lines.append(f"• Dataset: {params.dataset_name}")
        if params.column_names:
            lines.append(f"• Columns: {', '.join(params.column_names)}")
        if params.date_range and params.date_range.is_valid():
            if params.date_range.relative_description:
                lines.append(f"• Date range: {params.date_range.relative_description}")
            else:
                lines.append(f"• Date range: {params.date_range.start_date} to {params.date_range.end_date}")
        if params.filter_conditions:
            filters = [f"{fc.column} {fc.operator.value} {fc.value}" for fc in params.filter_conditions]
            lines.append(f"• Filters: {', '.join(filters)}")
        if params.visualization_type:
            lines.append(f"• Visualization: {params.visualization_type.value.replace('_', ' ')}")
        if params.export_format:
            lines.append(f"• Format: {params.export_format.value.upper()}")
        if params.aggregation_function:
            lines.append(f"• Aggregation: {params.aggregation_function}")
        if params.limit:
            lines.append(f"• Limit: {params.limit} records")
        
        return "\n".join(lines) if lines else "No specific parameters extracted"
