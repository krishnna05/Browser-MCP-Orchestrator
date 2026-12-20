"""Optional local rates. YAML decimal literals never pass through a binary float."""

from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .config import ConfigurationError

Money = Annotated[Decimal, Field(ge=0, max_digits=24, decimal_places=15, allow_inf_nan=False)]
Identifier = Annotated[str, Field(pattern=r"^[\w.-]+(?:/[\w.-]+)?$", max_length=160)]


class Price(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    provider: Literal["groq", "openai"]
    model: Identifier
    currency: Literal["USD"] = "USD"
    input_price_per_million_tokens: Money
    output_price_per_million_tokens: Money
    cached_input_price_per_million_tokens: Money | None = None
    effective_date: date | None = None
    pricing_source: str | None = Field(None, pattern=r"^[\w .:/-]{1,160}$")
    pricing_version: str | None = Field(None, pattern=r"^[\w.-]{1,48}$")
    enabled: bool = Field(True, strict=True)
    hard_input_token_limit: int | None = Field(None, gt=0, le=100_000_000, strict=True)
    output_limit_enforced: bool = Field(False, strict=True)

    @field_validator("effective_date", mode="before")
    @classmethod
    def date_only(cls, value):
        if value is None or type(value) is date:
            return value
        if not isinstance(value, str):
            raise ValueError("Expected ISO date")
        return date.fromisoformat(value)

    @field_validator("model", "pricing_source", "pricing_version")
    @classmethod
    def public_label(cls, value):
        if value and (any(s in value.lower() for s in ("gsk_", "sk-", "..", "file:", ":/users/"))
                      or value.startswith(("/", "."))):
            raise ValueError("Expected public pricing metadata")
        return value


class Prices(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    prices: tuple[Price, ...] = ()

    @model_validator(mode="after")
    def unique(self):
        if len({(p.provider, p.model) for p in self.prices}) != len(self.prices):
            raise ValueError("Duplicate provider and model rate")
        return self

    def lookup(self, provider: str, model: str) -> Price | None:
        today = datetime.now(timezone.utc).date()
        return next((p for p in self.prices if p.provider == provider and p.model == model
                     and p.enabled and (not p.effective_date or p.effective_date <= today)), None)


class DecimalLoader(yaml.SafeLoader):
    pass


DecimalLoader.add_constructor("tag:yaml.org,2002:float", lambda loader, node: Decimal(node.value))


def load_prices(path: Path) -> Prices:
    try:
        if not path.exists():
            return Prices()
        return Prices.model_validate(yaml.load(path.read_text(encoding="utf-8"), Loader=DecimalLoader))
    except (OSError, ValueError, yaml.YAMLError, InvalidOperation):
        raise ConfigurationError("Invalid local pricing configuration.") from None
