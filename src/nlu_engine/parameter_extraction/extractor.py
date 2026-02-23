"""
Parameter Extractor using AWS Bedrock for ANDES chatbot.
"""
import json
import re
from typing import Optional, Any, Dict, List
from datetime import datetime, date, timedelta

from ..intent_classification.intents import Intent
from .parameters import (
    ExtractedParameters,
    ParameterDefinition,
    ParameterType,
    DateRange,
    FilterCondition,
    FilterOperator,
    VisualizationType,
    ExportFormat,
)


INTENT_PARAMETER_REQUIREMENTS: Dict[Intent, List[ParameterDefinition]] = {
    Intent.DATASET_INFO: [
        ParameterDefinition("dataset_name", ParameterType.DATASET_NAME, required=False, 
                          description="Name of the dataset to get information about"),
    ],
    Intent.DATA_QUERY: [
        ParameterDefinition("dataset_name", ParameterType.DATASET_NAME, required=True,
                          description="Name of the dataset to query"),
        ParameterDefinition("column_names", ParameterType.LIST, required=False,
                          description="Columns to retrieve"),
        ParameterDefinition("filter_conditions", ParameterType.LIST, required=False,
                          description="Filter conditions to apply"),
        ParameterDefinition("limit", ParameterType.INTEGER, required=False, default_value=100,
                          min_value=1, max_value=10000),
    ],
    Intent.STATISTICS: [
        ParameterDefinition("dataset_name", ParameterType.DATASET_NAME, required=True,
                          description="Name of the dataset for statistics"),
        ParameterDefinition("column_names", ParameterType.LIST, required=False,
                          description="Columns to compute statistics for"),
        ParameterDefinition("aggregation_function", ParameterType.STRING, required=False,
                          allowed_values=["sum", "avg", "count", "min", "max", "median", "std"]),
        ParameterDefinition("group_by", ParameterType.LIST, required=False,
                          description="Columns to group by"),
    ],
    Intent.VISUALIZATION: [
        ParameterDefinition("dataset_name", ParameterType.DATASET_NAME, required=True,
                          description="Name of the dataset to visualize"),
        ParameterDefinition("visualization_type", ParameterType.VISUALIZATION_TYPE, required=True,
                          description="Type of visualization to create"),
        ParameterDefinition("column_names", ParameterType.LIST, required=True,
                          description="Columns to include in visualization"),
    ],
    Intent.PATTERN_DISCOVERY: [
        ParameterDefinition("dataset_name", ParameterType.DATASET_NAME, required=True,
                          description="Name of the dataset to analyze"),
        ParameterDefinition("column_names", ParameterType.LIST, required=False,
                          description="Columns to analyze for patterns"),
    ],
    Intent.COSMOS_PREDICTION: [
        ParameterDefinition("dataset_name", ParameterType.DATASET_NAME, required=True,
                          description="Name of the dataset for prediction"),
        ParameterDefinition("prediction_target", ParameterType.COLUMN_NAME, required=True,
                          description="Column to predict"),
        ParameterDefinition("prediction_horizon", ParameterType.INTEGER, required=False,
                          default_value=7, min_value=1, max_value=365,
                          description="Number of time periods to predict"),
    ],
    Intent.EXPORT: [
        ParameterDefinition("dataset_name", ParameterType.DATASET_NAME, required=True,
                          description="Name of the dataset to export"),
        ParameterDefinition("export_format", ParameterType.EXPORT_FORMAT, required=True,
                          description="Format to export data in"),
    ],
    Intent.SESSION_MANAGEMENT: [
        ParameterDefinition("session_action", ParameterType.STRING, required=True,
                          allowed_values=["clear", "save", "load", "new", "list", "delete"],
                          description="Session management action to perform"),
    ],
}


class ParameterExtractor:
    """
    Extracts parameters from user queries based on the identified intent
    using AWS Bedrock.
    """

    PARAMETER_EXTRACTION_PROMPT = """You are a parameter extractor for the ANDES data analytics chatbot.
Given the user message and identified intent, extract all relevant parameters.

Intent: {intent}
User message: "{user_message}"

Extract the following parameters as applicable:
- dataset_name: Name of the dataset mentioned
- column_names: List of column names mentioned
- date_range: Date range with start_date and end_date (use ISO format YYYY-MM-DD) or relative_description
- filter_conditions: Array of {{column, operator, value}} where operator is one of: =, !=, >, <, >=, <=, contains, in, between, like, is_null, is_not_null
- visualization_type: One of: bar_chart, line_chart, pie_chart, scatter_plot, histogram, heatmap, box_plot, area_chart, table
- export_format: One of: csv, excel, json, pdf, parquet, html
- limit: Maximum number of records to return
- sort_by: Column to sort by
- sort_order: asc or desc
- aggregation_function: One of: sum, avg, count, min, max, median, std
- group_by: List of columns to group by
- prediction_target: Column to predict
- prediction_horizon: Number of time periods to predict
- session_action: One of: clear, save, load, new, list, delete

Respond with a JSON object containing only the parameters that are explicitly mentioned or clearly implied.
If a parameter cannot be determined, do not include it in the response.

Example response:
{{
    "dataset_name": "sales",
    "column_names": ["revenue", "date"],
    "date_range": {{"start_date": "2024-01-01", "end_date": "2024-12-31"}},
    "filter_conditions": [{{"column": "status", "operator": "=", "value": "active"}}],
    "limit": 100
}}

Respond only with the JSON object, no additional text."""

    def __init__(self, bedrock_client: Optional[Any] = None, model_id: str = "anthropic.claude-3-sonnet-20240229-v1:0"):
        """
        Initialize the parameter extractor.
        
        Args:
            bedrock_client: Boto3 Bedrock runtime client. If None, will be created on demand.
            model_id: The Bedrock model ID to use for extraction.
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

    def extract(self, user_message: str, intent: Intent) -> ExtractedParameters:
        """
        Extract parameters from a user message based on the intent.
        
        Args:
            user_message: The user's input message.
            intent: The classified intent.
            
        Returns:
            ExtractedParameters containing the extracted and validated parameters.
        """
        if not user_message or not user_message.strip():
            return ExtractedParameters(
                missing_required=self._get_required_parameters(intent),
                validation_errors=["Empty user message"]
            )

        prompt = self.PARAMETER_EXTRACTION_PROMPT.format(
            intent=intent.value,
            user_message=user_message.strip()
        )

        try:
            response = self._invoke_bedrock(prompt)
            params = self._parse_extraction_response(response)
            self._validate_and_check_required(params, intent)
            return params
        except Exception as e:
            params = self._rule_based_extract(user_message, intent)
            self._validate_and_check_required(params, intent)
            params.validation_errors.append(f"Bedrock extraction failed: {str(e)}")
            return params

    def _invoke_bedrock(self, prompt: str) -> str:
        """Invoke Bedrock with the given prompt."""
        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 2048,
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

    def _parse_extraction_response(self, response: str) -> ExtractedParameters:
        """Parse the Bedrock response into ExtractedParameters."""
        params = ExtractedParameters(raw_extraction=response)
        
        try:
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                response = json_match.group()
            
            data = json.loads(response)
            
            if "dataset_name" in data:
                params.dataset_name = str(data["dataset_name"])
            
            if "column_names" in data:
                params.column_names = [str(c) for c in data["column_names"]] if isinstance(data["column_names"], list) else [str(data["column_names"])]
            
            if "date_range" in data:
                dr = data["date_range"]
                params.date_range = self._parse_date_range(dr)
            
            if "filter_conditions" in data:
                for fc in data.get("filter_conditions", []):
                    if isinstance(fc, dict) and "column" in fc:
                        params.filter_conditions.append(
                            self._parse_filter_condition(fc)
                        )
            
            if "visualization_type" in data:
                params.visualization_type = self._parse_visualization_type(data["visualization_type"])
            
            if "export_format" in data:
                params.export_format = self._parse_export_format(data["export_format"])
            
            if "limit" in data:
                try:
                    params.limit = int(data["limit"])
                except (ValueError, TypeError):
                    pass
            
            if "offset" in data:
                try:
                    params.offset = int(data["offset"])
                except (ValueError, TypeError):
                    pass
            
            if "sort_by" in data:
                params.sort_by = str(data["sort_by"])
            
            if "sort_order" in data:
                params.sort_order = str(data["sort_order"]).lower()
            
            if "aggregation_function" in data:
                params.aggregation_function = str(data["aggregation_function"]).lower()
            
            if "group_by" in data:
                params.group_by = [str(g) for g in data["group_by"]] if isinstance(data["group_by"], list) else [str(data["group_by"])]
            
            if "prediction_target" in data:
                params.prediction_target = str(data["prediction_target"])
            
            if "prediction_horizon" in data:
                try:
                    params.prediction_horizon = int(data["prediction_horizon"])
                except (ValueError, TypeError):
                    pass
            
            if "session_action" in data:
                params.session_action = str(data["session_action"]).lower()
            
            for key, value in data.items():
                if key not in ["dataset_name", "column_names", "date_range", "filter_conditions",
                             "visualization_type", "export_format", "limit", "offset", "sort_by",
                             "sort_order", "aggregation_function", "group_by", "prediction_target",
                             "prediction_horizon", "session_action"]:
                    params.custom_parameters[key] = value
                    
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            params.validation_errors.append(f"Failed to parse extraction response: {e}")
        
        return params

    def _parse_date_range(self, dr: dict) -> DateRange:
        """Parse a date range dictionary."""
        start_date = None
        end_date = None
        relative_description = None
        
        if isinstance(dr, dict):
            if "start_date" in dr and dr["start_date"]:
                try:
                    start_date = datetime.strptime(dr["start_date"], "%Y-%m-%d").date()
                except (ValueError, TypeError):
                    pass
            
            if "end_date" in dr and dr["end_date"]:
                try:
                    end_date = datetime.strptime(dr["end_date"], "%Y-%m-%d").date()
                except (ValueError, TypeError):
                    pass
            
            if "relative_description" in dr:
                relative_description = str(dr["relative_description"])
        
        return DateRange(start_date=start_date, end_date=end_date, relative_description=relative_description)

    def _parse_filter_condition(self, fc: dict) -> FilterCondition:
        """Parse a filter condition dictionary."""
        column = str(fc.get("column", ""))
        operator_str = str(fc.get("operator", "=")).lower()
        value = fc.get("value")
        second_value = fc.get("second_value")
        
        operator_mapping = {
            "=": FilterOperator.EQUALS,
            "==": FilterOperator.EQUALS,
            "!=": FilterOperator.NOT_EQUALS,
            "<>": FilterOperator.NOT_EQUALS,
            ">": FilterOperator.GREATER_THAN,
            "<": FilterOperator.LESS_THAN,
            ">=": FilterOperator.GREATER_THAN_OR_EQUAL,
            "<=": FilterOperator.LESS_THAN_OR_EQUAL,
            "contains": FilterOperator.CONTAINS,
            "not_contains": FilterOperator.NOT_CONTAINS,
            "in": FilterOperator.IN,
            "not_in": FilterOperator.NOT_IN,
            "is_null": FilterOperator.IS_NULL,
            "is_not_null": FilterOperator.IS_NOT_NULL,
            "between": FilterOperator.BETWEEN,
            "like": FilterOperator.LIKE,
        }
        
        operator = operator_mapping.get(operator_str, FilterOperator.EQUALS)
        
        return FilterCondition(column=column, operator=operator, value=value, second_value=second_value)

    def _parse_visualization_type(self, vtype: str) -> Optional[VisualizationType]:
        """Parse visualization type string."""
        vtype_lower = str(vtype).lower().replace(" ", "_").replace("-", "_")
        for vt in VisualizationType:
            if vt.value == vtype_lower or vt.name.lower() == vtype_lower:
                return vt
        return None

    def _parse_export_format(self, fmt: str) -> Optional[ExportFormat]:
        """Parse export format string."""
        fmt_lower = str(fmt).lower()
        for ef in ExportFormat:
            if ef.value == fmt_lower or ef.name.lower() == fmt_lower:
                return ef
        return None

    def _validate_and_check_required(self, params: ExtractedParameters, intent: Intent) -> None:
        """Validate parameters and check for missing required ones."""
        requirements = INTENT_PARAMETER_REQUIREMENTS.get(intent, [])
        
        for req in requirements:
            if not req.required:
                continue
            
            value = None
            if req.name == "dataset_name":
                value = params.dataset_name
            elif req.name == "column_names":
                value = params.column_names if params.column_names else None
            elif req.name == "visualization_type":
                value = params.visualization_type
            elif req.name == "export_format":
                value = params.export_format
            elif req.name == "prediction_target":
                value = params.prediction_target
            elif req.name == "session_action":
                value = params.session_action
            
            if value is None or (isinstance(value, list) and len(value) == 0):
                params.missing_required.append(req.name)
            else:
                is_valid, error = req.validate(value)
                if not is_valid:
                    params.validation_errors.append(error)

    def _get_required_parameters(self, intent: Intent) -> List[str]:
        """Get list of required parameter names for an intent."""
        requirements = INTENT_PARAMETER_REQUIREMENTS.get(intent, [])
        return [req.name for req in requirements if req.required]

    def _rule_based_extract(self, user_message: str, intent: Intent) -> ExtractedParameters:
        """
        Rule-based parameter extraction as fallback.
        """
        params = ExtractedParameters(raw_extraction="Rule-based extraction")
        message_lower = user_message.lower()
        
        dataset_patterns = [
            r"(?:from|in|of|the)\s+['\"]?(\w+)['\"]?\s+(?:dataset|table|data)",
            r"(?:dataset|table|data)\s+['\"]?(\w+)['\"]?",
            r"(?:from|in)\s+['\"]?(\w+)['\"]?\b",
        ]
        
        for pattern in dataset_patterns:
            match = re.search(pattern, message_lower)
            if match:
                params.dataset_name = match.group(1)
                break
        
        column_patterns = [
            r"columns?\s+['\"]?([^'\"]+)['\"]?",
            r"(?:show|get|select)\s+(?:the\s+)?([a-zA-Z_,\s]+)\s+(?:from|of)",
        ]
        
        for pattern in column_patterns:
            match = re.search(pattern, message_lower)
            if match:
                columns_str = match.group(1)
                columns = [c.strip() for c in columns_str.split(",") if c.strip()]
                if columns:
                    params.column_names = columns
                break
        
        viz_mapping = {
            "bar chart": VisualizationType.BAR_CHART,
            "bar graph": VisualizationType.BAR_CHART,
            "line chart": VisualizationType.LINE_CHART,
            "line graph": VisualizationType.LINE_CHART,
            "pie chart": VisualizationType.PIE_CHART,
            "scatter plot": VisualizationType.SCATTER_PLOT,
            "scatter": VisualizationType.SCATTER_PLOT,
            "histogram": VisualizationType.HISTOGRAM,
            "heatmap": VisualizationType.HEATMAP,
            "heat map": VisualizationType.HEATMAP,
            "box plot": VisualizationType.BOX_PLOT,
            "boxplot": VisualizationType.BOX_PLOT,
            "area chart": VisualizationType.AREA_CHART,
            "table": VisualizationType.TABLE,
        }
        
        for keyword, viz_type in viz_mapping.items():
            if keyword in message_lower:
                params.visualization_type = viz_type
                break
        
        format_mapping = {
            "csv": ExportFormat.CSV,
            "excel": ExportFormat.EXCEL,
            "xlsx": ExportFormat.EXCEL,
            "json": ExportFormat.JSON,
            "pdf": ExportFormat.PDF,
            "parquet": ExportFormat.PARQUET,
            "html": ExportFormat.HTML,
        }
        
        for keyword, fmt in format_mapping.items():
            if keyword in message_lower:
                params.export_format = fmt
                break
        
        date_patterns = [
            (r"last\s+(\d+)\s+days?", lambda m: (date.today() - timedelta(days=int(m.group(1))), date.today())),
            (r"last\s+month", lambda m: (date.today().replace(day=1) - timedelta(days=1), date.today())),
            (r"this\s+month", lambda m: (date.today().replace(day=1), date.today())),
            (r"last\s+year", lambda m: ((date.today() - timedelta(days=365)).replace(month=1, day=1), 
                                       date.today().replace(month=1, day=1) - timedelta(days=1))),
        ]
        
        for pattern, date_func in date_patterns:
            match = re.search(pattern, message_lower)
            if match:
                start_date, end_date = date_func(match)
                params.date_range = DateRange(
                    start_date=start_date,
                    end_date=end_date,
                    relative_description=match.group(0)
                )
                break
        
        limit_match = re.search(r"(?:top|first|limit|show)\s+(\d+)", message_lower)
        if limit_match:
            params.limit = int(limit_match.group(1))
        
        session_actions = ["clear", "save", "load", "new", "list", "delete"]
        for action in session_actions:
            if action in message_lower and any(word in message_lower for word in ["session", "history", "conversation"]):
                params.session_action = action
                break
        
        agg_mapping = {
            "sum": "sum",
            "total": "sum",
            "average": "avg",
            "avg": "avg",
            "mean": "avg",
            "count": "count",
            "minimum": "min",
            "min": "min",
            "maximum": "max",
            "max": "max",
            "median": "median",
            "standard deviation": "std",
            "std": "std",
        }
        
        for keyword, agg in agg_mapping.items():
            if keyword in message_lower:
                params.aggregation_function = agg
                break
        
        return params

    def extract_with_fallback(self, user_message: str, intent: Intent) -> ExtractedParameters:
        """
        Extract parameters with rule-based fallback.
        """
        try:
            return self.extract(user_message, intent)
        except Exception:
            params = self._rule_based_extract(user_message, intent)
            self._validate_and_check_required(params, intent)
            return params
