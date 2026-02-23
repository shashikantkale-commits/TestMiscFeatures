"""
Intent Classifier using AWS Bedrock for ANDES chatbot.
"""
import json
import re
from typing import Optional, Any
from .intents import Intent, IntentResult


class IntentClassifier:
    """
    Intent classifier that uses AWS Bedrock to classify user messages
    into predefined intents for the ANDES chatbot.
    """

    INTENT_CLASSIFICATION_PROMPT = """You are an intent classifier for the ANDES data analytics chatbot. 
Your task is to classify user messages into one of the following intents:

1. DATASET_INFO: User wants information about available datasets, their structure, columns, or metadata
   Examples: "What datasets are available?", "Show me the columns in the sales dataset", "What is the schema of customers table?"

2. DATA_QUERY: User wants to retrieve, filter, or search specific data from datasets
   Examples: "Get all orders from last month", "Find customers who spent over $1000", "Show me products with low inventory"

3. STATISTICS: User wants statistical analysis, aggregations, summaries, or metrics
   Examples: "What is the average order value?", "Calculate total revenue by region", "Give me a summary of sales data"

4. VISUALIZATION: User wants to create charts, graphs, plots, or visual representations
   Examples: "Create a bar chart of monthly sales", "Plot the trend of user growth", "Show me a pie chart of revenue by category"

5. PATTERN_DISCOVERY: User wants to find patterns, trends, anomalies, or insights
   Examples: "Find unusual patterns in transactions", "What trends do you see in the data?", "Identify anomalies in customer behavior"

6. COSMOS_PREDICTION: User wants predictive analysis or forecasting using COSMOS models
   Examples: "Predict next month's sales", "Forecast customer churn", "What will be the demand for product X?"

7. EXPORT: User wants to export, download, or save data in various formats
   Examples: "Export this to CSV", "Download the report as PDF", "Save results to Excel"

8. SESSION_MANAGEMENT: User wants to manage chat sessions, history, or preferences
   Examples: "Clear my chat history", "Save this conversation", "Start a new session", "Show my recent queries"

Analyze the user message and respond with a JSON object containing:
- "primary_intent": The most likely intent (use the exact intent name like "DATASET_INFO")
- "confidence": A confidence score between 0 and 1
- "secondary_intents": An array of other possible intents with their confidence scores (only if applicable)
- "reasoning": Brief explanation of why you chose this intent

User message: "{user_message}"

Respond only with the JSON object, no additional text."""

    def __init__(self, bedrock_client: Optional[Any] = None, model_id: str = "anthropic.claude-3-sonnet-20240229-v1:0"):
        """
        Initialize the intent classifier.
        
        Args:
            bedrock_client: Boto3 Bedrock runtime client. If None, will be created on demand.
            model_id: The Bedrock model ID to use for classification.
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

    def classify(self, user_message: str) -> IntentResult:
        """
        Classify a user message into an intent.
        
        Args:
            user_message: The user's input message to classify.
            
        Returns:
            IntentResult containing the classified intent and confidence.
        """
        if not user_message or not user_message.strip():
            return IntentResult(
                primary_intent=Intent.UNKNOWN,
                confidence=0.0,
                is_ambiguous=True,
                raw_response=None
            )

        prompt = self.INTENT_CLASSIFICATION_PROMPT.format(
            user_message=user_message.strip()
        )

        try:
            response = self._invoke_bedrock(prompt)
            return self._parse_classification_response(response)
        except Exception as e:
            return IntentResult(
                primary_intent=Intent.UNKNOWN,
                confidence=0.0,
                is_ambiguous=True,
                raw_response=str(e)
            )

    def _invoke_bedrock(self, prompt: str) -> str:
        """
        Invoke Bedrock with the given prompt.
        
        Args:
            prompt: The prompt to send to Bedrock.
            
        Returns:
            The response text from Bedrock.
        """
        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 1024,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.1
        })

        response = self.bedrock_client.invoke_model(
            modelId=self.model_id,
            body=body,
            contentType="application/json",
            accept="application/json"
        )

        response_body = json.loads(response["body"].read())
        return response_body["content"][0]["text"]

    def _parse_classification_response(self, response: str) -> IntentResult:
        """
        Parse the Bedrock response into an IntentResult.
        
        Args:
            response: The raw response from Bedrock.
            
        Returns:
            Parsed IntentResult.
        """
        try:
            # Try to find JSON object in response - handle nested objects
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                response = json_match.group()
            
            data = json.loads(response)
            
            primary_intent = Intent.from_string(data.get("primary_intent", "unknown"))
            confidence = float(data.get("confidence", 0.0))
            
            secondary_intents = []
            for item in data.get("secondary_intents", []):
                if isinstance(item, dict):
                    intent = Intent.from_string(item.get("intent", "unknown"))
                    conf = float(item.get("confidence", 0.0))
                    secondary_intents.append((intent, conf))

            is_ambiguous = confidence < 0.7 and len(secondary_intents) > 0
            
            return IntentResult(
                primary_intent=primary_intent,
                confidence=confidence,
                secondary_intents=secondary_intents,
                is_ambiguous=is_ambiguous,
                raw_response=response
            )
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            return IntentResult(
                primary_intent=Intent.UNKNOWN,
                confidence=0.0,
                is_ambiguous=True,
                raw_response=f"Parse error: {e}. Response: {response}"
            )

    def classify_with_fallback(self, user_message: str) -> IntentResult:
        """
        Classify with rule-based fallback for when Bedrock is unavailable.
        
        Args:
            user_message: The user's input message to classify.
            
        Returns:
            IntentResult from Bedrock or rule-based classification.
        """
        try:
            result = self.classify(user_message)
            # If Bedrock classification returned UNKNOWN due to an error,
            # fall back to rule-based classification
            if result.primary_intent == Intent.UNKNOWN and result.raw_response and "Failed to initialize" in str(result.raw_response):
                return self._rule_based_classify(user_message)
            return result
        except Exception:
            return self._rule_based_classify(user_message)

    def _rule_based_classify(self, user_message: str) -> IntentResult:
        """
        Simple rule-based classification as fallback.
        
        Args:
            user_message: The user's input message to classify.
            
        Returns:
            IntentResult based on keyword matching.
        """
        message_lower = user_message.lower()
        
        keyword_mapping = {
            Intent.DATASET_INFO: ["dataset", "schema", "columns", "structure", "metadata", "available data", "what data"],
            Intent.DATA_QUERY: ["get", "find", "retrieve", "search", "show me", "filter", "where", "query"],
            Intent.STATISTICS: ["average", "sum", "count", "total", "mean", "median", "statistics", "aggregate", "summary"],
            Intent.VISUALIZATION: ["chart", "graph", "plot", "visualize", "diagram", "bar chart", "pie chart", "histogram"],
            Intent.PATTERN_DISCOVERY: ["pattern", "trend", "anomaly", "unusual", "insight", "correlation", "cluster"],
            Intent.COSMOS_PREDICTION: ["predict", "forecast", "future", "projection", "estimate", "cosmos"],
            Intent.EXPORT: ["export", "download", "save", "csv", "excel", "pdf", "file"],
            Intent.SESSION_MANAGEMENT: ["session", "history", "clear", "reset", "preference", "settings"],
        }

        scores = {}
        for intent, keywords in keyword_mapping.items():
            score = sum(1 for keyword in keywords if keyword in message_lower)
            if score > 0:
                scores[intent] = score

        if not scores:
            return IntentResult(
                primary_intent=Intent.UNKNOWN,
                confidence=0.0,
                is_ambiguous=True,
                raw_response="No keywords matched"
            )

        sorted_intents = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        primary_intent, primary_score = sorted_intents[0]
        
        max_possible_score = len(keyword_mapping[primary_intent])
        confidence = min(primary_score / max_possible_score, 1.0)
        
        secondary_intents = [
            (intent, min(score / len(keyword_mapping[intent]), 1.0))
            for intent, score in sorted_intents[1:3]
        ]

        return IntentResult(
            primary_intent=primary_intent,
            confidence=confidence,
            secondary_intents=secondary_intents,
            is_ambiguous=confidence < 0.5,
            raw_response="Rule-based classification"
        )
