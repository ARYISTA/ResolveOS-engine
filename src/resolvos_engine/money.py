"""Exact money handling. Amounts are Decimals in memory and plain strings in state and RPCs."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

_CENT = Decimal("0.01")
# Spring stores money as NUMERIC(14, 2). Within this bound a JSON number is also lossless.
MONEY_LIMIT = Decimal(10) ** 12
_PATTERN = re.compile(r"[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]{1,2})?")


class MoneyError(ValueError):
    """An amount is missing, malformed, negative, too large, or has more than 2 decimals."""


def parse_money(raw: str | Decimal | None, field: str, *, positive: bool = False) -> Decimal:
    """Parse an amount without ever rounding it.

    Accepts the scientific notation that Java's BigDecimal.toString() can produce.
    """
    text = str(raw).strip() if raw is not None else ""
    if not _PATTERN.fullmatch(text):
        raise MoneyError(f"{field} is missing or not a valid amount")
    try:
        value = Decimal(text)
        exact = value.quantize(_CENT)
    except InvalidOperation:
        raise MoneyError(f"{field} is not a valid amount") from None
    if exact != value:
        raise MoneyError(f"{field} has more than 2 decimal places")
    if exact >= MONEY_LIMIT:
        raise MoneyError(f"{field} is too large")
    if positive and exact <= 0:
        raise MoneyError(f"{field} must be strictly positive")
    return exact


def money_str(value: Decimal) -> str:
    """Plain 2-decimal string, never scientific notation."""
    return f"{value:.2f}"
