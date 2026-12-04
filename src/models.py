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
