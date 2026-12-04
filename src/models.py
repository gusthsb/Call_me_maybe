"""Pydantic data models for function definitions, prompts, and outputs."""

from typing import Literal
from pydantic import BaseModel, Field, field_validator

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
