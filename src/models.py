"""Pydantic data models for function definitions, prompts, and outputs."""

import math
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

JsonSchemaType = Literal[
    "number",
    "integer",
    "string",
    "boolean",
    "array",
    "object",
]

AllowedValue = str | int | float | bool


class ParameterSpec(BaseModel):
    """Schema specification for a single function parameter or return value.

    Attributes:
        type: Expected JSON Schema primitive or container type.
        description: Optional human-readable explanation of the parameter.
        enum: Optional list of allowed literal values for this parameter.
    """

    type: JsonSchemaType
    description: str | None = Field(default=None)
    enum: list[AllowedValue] | None = Field(default=None)

    @field_validator("enum")
    @classmethod
    def validate_non_empty_enum(
        cls, value: list[AllowedValue] | None
    ) -> list[AllowedValue] | None:
        """Ensure that if an enum constraint is given, it is not empty."""
        if value is not None and len(value) == 0:
            raise ValueError("Parameter 'enum' list cannot be empty.")
        return value

    @model_validator(mode="after")
    def validate_enum_matches_type(self) -> "ParameterSpec":
        """Ensure every enum option is compatible with the declared type."""
        if self.enum is None:
            return self
        for item in self.enum:
            if self.type == "string" and not isinstance(item, str):
                raise ValueError(f"Enum item {item!r} must be a string.")
            if self.type == "boolean" and not isinstance(item, bool):
                raise ValueError(f"Enum item {item!r} must be a boolean.")
            if self.type == "integer" and (
                not isinstance(item, int) or isinstance(item, bool)
            ):
                raise ValueError(f"Enum item {item!r} must be an integer.")
            if self.type == "number" and (
                not isinstance(item, (int, float)) or isinstance(item, bool)
            ):
                raise ValueError(f"Enum item {item!r} must be a number.")
        return self


class FunctionDefinition(BaseModel):
    """Schema representation of a callable function from input definitions.

    Attributes:
        name: Unique identifier of the function to call.
        description: Explanation of what the function does.
        parameters: Mapping of argument names to their ParameterSpec.
        returns: Specification of the function's return type.
    """

    name: str
    description: str
    parameters: dict[str, ParameterSpec]
    returns: ParameterSpec

    @field_validator("name")
    @classmethod
    def validate_function_name(cls, value: str) -> str:
        """Ensure the function name is non-empty after stripping spaces."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Function 'name' cannot be empty.")
        return cleaned

    @field_validator("parameters")
    @classmethod
    def validate_parameter_names(
        cls, value: dict[str, ParameterSpec]
    ) -> dict[str, ParameterSpec]:
        """Ensure no parameter key is an empty or whitespace-only string."""
        for param_name in value:
            if not param_name.strip():
                raise ValueError("Parameter name cannot be empty.")
        return value


class PromptTest(BaseModel):
    """Single natural-language test request from the input test suite.

    Attributes:
        prompt: Exact natural-language prompt string to process.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    prompt: str


class FunctionCallOutput(BaseModel):
    """Structured function call result produced for a single prompt.

    Attributes:
        prompt: Original natural-language request string.
        name: Selected function name to invoke.
        parameters: Mapping of argument names to their extracted JSON values.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    prompt: str
    name: str
    parameters: dict[str, JsonValue]

    @field_validator("name")
    @classmethod
    def validate_output_name(cls, value: str) -> str:
        """Ensure the selected function name is non-empty."""
        if not value.strip():
            raise ValueError("Output function 'name' cannot be empty.")
        return value

    def validate_against_definition(
        self, definition: FunctionDefinition
    ) -> None:
        """Verify that name, argument keys, types, and enums match schema.

        Args:
            definition: Target FunctionDefinition to validate against.

        Raises:
            ValueError: If function name, keys, types, or enum values mismatch.
        """
        if self.name != definition.name:
            raise ValueError(
                f"Function name '{self.name}' does not match "
                f"definition '{definition.name}'."
            )

        expected_keys = set(definition.parameters.keys())
        actual_keys = set(self.parameters.keys())
        if actual_keys != expected_keys:
            missing = expected_keys - actual_keys
            extra = actual_keys - expected_keys
            raise ValueError(
                f"Parameter mismatch for '{self.name}': "
                f"missing={missing}, extra={extra}."
            )

        for param_name, spec in definition.parameters.items():
            val = self.parameters[param_name]
            self._check_value_type(param_name, val, spec)

    @staticmethod
    def _check_value_type(
        param_name: str, val: JsonValue, spec: ParameterSpec
    ) -> None:
        """Check a single argument value against its ParameterSpec."""
        expected = spec.type
        valid = False
        if expected == "number":
            valid = isinstance(val, float) and math.isfinite(val)
        elif expected == "integer":
            valid = isinstance(val, int) and not isinstance(val, bool)
        elif expected == "string":
            valid = isinstance(val, str)
        elif expected == "boolean":
            valid = isinstance(val, bool)
        elif expected == "array":
            valid = isinstance(val, list)
        elif expected == "object":
            valid = isinstance(val, dict)

        if not valid:
            raise ValueError(
                f"Parameter '{param_name}' expected '{expected}', "
                f"got {type(val).__name__} ({val!r})."
            )

        if spec.enum is not None:
            matched = any(
                isinstance(val, bool) is isinstance(item, bool) and val == item
                for item in spec.enum
            )
            if not matched:
                raise ValueError(
                    f"Parameter '{param_name}' value {val!r} "
                    f"not in allowed enum {spec.enum!r}."
                )
