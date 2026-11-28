"""Tool registry the factory chooses from.

Each tool declares:
* ``description`` / ``parameters`` - shown to the generated agent
* ``trigger_terms`` - words in a brief that suggest the tool is needed; the
  generator's LLM choice must be backed by a quote, and these give a cheap
  deterministic cross-check
* ``corpus_gate`` - a hard precondition on the documents (e.g. CSV lookup is
  useless without a CSV). A tool that fails its gate is never attached.
"""

from __future__ import annotations

import ast
import json
import operator
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import httpx

from .docs import Document


@dataclass
class ToolContext:
    documents: list[Document] = field(default_factory=list)
    today: date | None = None  # fixed in evals for reproducibility


class ToolError(Exception):
    pass


class Tool(ABC):
    name: str
    description: str
    parameters: dict[str, Any]
    trigger_terms: tuple[str, ...] = ()

    def corpus_gate(self, documents: list[Document]) -> bool:
        return True

    @abstractmethod
    def run(self, args: dict[str, Any], ctx: ToolContext) -> str: ...

    def spec(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


# --------------------------------------------------------------------------- #


class CsvLookup(Tool):
    name = "csv_lookup"
    description = (
        "Search rows of the CSV files in the knowledge base. Returns matching rows as JSON. "
        "Use for exact attributes such as part numbers, prices, stock, IDs."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "value to search for (case-insensitive substring)"},
            "column": {"type": "string", "description": "optional column to restrict the search to"},
            "file": {"type": "string", "description": "optional CSV doc_id"},
        },
        "required": ["query"],
    }
    trigger_terms = ("catalogue", "catalog", "part number", "part", "sku", "price", "stock", "inventory", "lookup", "look up", "spare", "csv", "item", "product")
    max_rows = 10

    def corpus_gate(self, documents: list[Document]) -> bool:
        return any(d.kind == "csv" for d in documents)

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        query = str(args.get("query", "")).strip().lower()
        if not query:
            raise ToolError("query is required")
        column = (args.get("column") or "").strip().lower()
        wanted_file = args.get("file")
        matches: list[dict[str, str]] = []
        for d in ctx.documents:
            if d.kind != "csv" or (wanted_file and d.doc_id != wanted_file):
                continue
            for row in d.rows or []:
                cells = {k: v for k, v in row.items() if not column or k.lower() == column}
                if any(query in v.lower() for v in cells.values()):
                    matches.append({"_source": d.doc_id, **row})
                    if len(matches) >= self.max_rows:
                        break
        if not matches:
            return json.dumps({"rows": [], "note": "no matching rows"})
        return json.dumps({"rows": matches, "truncated": len(matches) >= self.max_rows})


# --------------------------------------------------------------------------- #

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_FUNCS = {"round": round, "min": min, "max": max, "abs": abs, "sum": lambda *a: sum(a)}


def safe_eval(expr: str) -> float:
    def ev(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ToolError("exponent too large")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ToolError(f"unsupported expression element: {type(node).__name__}")

    try:
        return ev(ast.parse(expr.replace(",", "") if "(" not in expr else expr, mode="eval"))
    except ZeroDivisionError as e:
        raise ToolError("division by zero") from e
    except SyntaxError as e:
        raise ToolError(f"invalid expression: {expr!r}") from e


class Calculator(Tool):
    name = "calculator"
    description = "Evaluate an arithmetic expression exactly (+ - * / // % ** round min max abs)."
    parameters = {
        "type": "object",
        "properties": {"expression": {"type": "string", "description": "e.g. '12 * 4.5 + 3'"}},
        "required": ["expression"],
    }
    trigger_terms = ("calculate", "calculation", "total", "sum", "quantity", "quantities", "compute", "budget", "work out", "multiply", "percentage", "arithmetic")

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        expr = str(args.get("expression", ""))
        if len(expr) > 200:
            raise ToolError("expression too long")
        return json.dumps({"expression": expr, "result": safe_eval(expr)})


# --------------------------------------------------------------------------- #


class Weather(Tool):
    name = "weather"
    description = "Current weather forecast for a named place (open-meteo, no key)."
    parameters = {
        "type": "object",
        "properties": {
            "location": {"type": "string"},
            "days": {"type": "integer", "minimum": 1, "maximum": 7},
        },
        "required": ["location"],
    }
    trigger_terms = ("weather", "forecast", "wind", "rain", "sea state", "storm", "marine conditions")
    timeout = 15.0

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        loc = str(args.get("location", "")).strip()
        if not loc:
            raise ToolError("location is required")
        days = int(args.get("days", 3) or 3)
        try:
            with httpx.Client(timeout=self.timeout) as c:
                g = c.get("https://geocoding-api.open-meteo.com/v1/search", params={"name": loc, "count": 1}).json()
                if not g.get("results"):
                    return json.dumps({"error": f"location not found: {loc}"})
                place = g["results"][0]
                f = c.get(
                    "https://api.open-meteo.com/v1/forecast",
                    params={
                        "latitude": place["latitude"],
                        "longitude": place["longitude"],
                        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max",
                        "forecast_days": max(1, min(days, 7)),
                        "timezone": "auto",
                    },
                ).json()
        except httpx.HTTPError as e:
            raise ToolError(f"weather API unavailable: {e}") from e
        return json.dumps({"place": f"{place.get('name')}, {place.get('country', '')}", "daily": f.get("daily", {})})


# --------------------------------------------------------------------------- #


class CurrentDate(Tool):
    name = "current_date"
    description = "Today's date (ISO) and weekday. Use for deadlines, ages, 'how many days until'."
    parameters = {"type": "object", "properties": {}}
    trigger_terms = ("today", "current date", "date", "deadline", "days until", "expire", "expiry", "how long ago", "this week", "next week")

    def run(self, args: dict[str, Any], ctx: ToolContext) -> str:
        d = ctx.today or date.today()
        return json.dumps({"date": d.isoformat(), "weekday": d.strftime("%A")})


# --------------------------------------------------------------------------- #

REGISTRY: dict[str, Tool] = {t.name: t for t in (CsvLookup(), Calculator(), Weather(), CurrentDate())}


def get_tool(name: str) -> Tool:
    if name not in REGISTRY:
        raise KeyError(f"Unknown tool {name!r}. Registry: {sorted(REGISTRY)}")
    return REGISTRY[name]


def trigger_hits(tool: Tool, text: str, extra_terms: tuple[str, ...] = ()) -> list[str]:
    """Whole-word (optionally plural) matches, so 'date' does not hit 'update'."""
    low = text.lower()
    return [t for t in (*tool.trigger_terms, *extra_terms) if re.search(rf"\b{re.escape(t)}(s|es)?\b", low)]
