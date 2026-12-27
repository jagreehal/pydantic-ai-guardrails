"""Small shared helpers."""

from __future__ import annotations

import inspect
import json
import os
import re
from collections.abc import Iterable
from typing import Any

import pydantic_core
from pydantic_ai.messages import (
    MULTI_MODAL_CONTENT_TYPES,
    BinaryContent,
    CachePoint,
    CapabilityPart,
    StructuredContent,
    TextContent,
    ToolReturn,
    UnknownCapabilityPart,
)

__all__ = ('text_of', 'maybe_await', 'check_known', 'check_unit_interval', 'trace_reasons', 'loggable')


_PLAIN_MEDIA_TYPE = re.compile(r'[\w.+-]+/[\w.+-]+(?:\s*;\s*charset=[\w-]+)?')


def _is_text_file(value: Any) -> bool:
    if not isinstance(value, BinaryContent):
        return False
    media_type = value.media_type.split(';', 1)[0].strip().lower()  # drop '; charset=utf-8'
    return media_type.startswith('text/') or media_type.endswith(('json', 'jsonl', 'xml', 'yaml', 'toml'))


def text_of(value: Any) -> str:
    """The text a model would read in *value*: a prompt, a tool result, or a part of either.

    Text files are decoded; PDFs, images, audio and other binary content have no text
    to check. A file's own ``identifier``, often its name, and an unusual media type are
    included: the model is shown both.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, StructuredContent):
        # Most models are sent the text, and some the value itself.
        structured = text_of(value.value)
        return value.content if structured in value.content else f'{value.content}\n{structured}'
    if isinstance(value, TextContent):
        return value.content
    if isinstance(value, BinaryContent):
        # Most providers are sent text files decoded as UTF-8, and some decode the bytes themselves.
        detected = json.detect_encoding(value.data).removesuffix('-sig')
        encodings = dict.fromkeys(['utf-8', detected]) if _is_text_file(value) else ()
        body = '\n'.join(value.data.decode(encoding, 'replace') for encoding in encodings)
        generated = BinaryContent(value.data, media_type=value.media_type).identifier
        header = [] if value.identifier == generated else [value.identifier]
        if not _PLAIN_MEDIA_TYPE.fullmatch(value.media_type):
            header.append(value.media_type)
        return '\n'.join(filter(None, [*header, body]))
    if isinstance(value, CapabilityPart):
        # A part of a kind this process does not know keeps its fields in ``data``.
        fields = (value.data or {}) if isinstance(value, UnknownCapabilityPart) else {}
        attributes = [fields.get(name, getattr(value, name, None)) for name in value.rendering.attributes]
        return text_of([getattr(value, 'content', None), *attributes])
    if isinstance(value, ToolReturn):
        return text_of([value.return_value, value.content])
    if isinstance(value, (list, tuple)):
        # Images and the like go last, so that one placed between two strings cannot split a phrase.
        parts = sorted(value, key=lambda item: isinstance(item, MULTI_MODAL_CONTENT_TYPES) and not _is_text_file(item))
        return '\n'.join(filter(None, map(text_of, parts)))
    if value is None or isinstance(value, CachePoint):
        return ''
    return pydantic_core.to_json(value, serialize_unknown=True, bytes_mode='base64').decode()


async def maybe_await(value: Any) -> Any:
    """Await *value* if it is awaitable, otherwise return it unchanged."""
    if inspect.isawaitable(value):
        return await value
    return value


def check_known(kind: str, names: Iterable[str], known: Iterable[str]) -> None:
    """Raise ``ValueError`` if any of *names* is not in *known*."""
    known = list(known)
    unknown = [n for n in names if n not in known]
    if unknown:
        raise ValueError(
            f'unknown {kind}: {", ".join(map(repr, unknown))} (known: {", ".join(known)})'
        )


def check_unit_interval(name: str, value: float) -> None:
    """Raise ``ValueError`` unless *value* is in [0, 1] (rejects NaN too)."""
    if not 0.0 <= value <= 1.0:
        raise ValueError(f'{name} must be in [0, 1], got {value}')


def trace_reasons() -> bool:
    """Whether violation reasons may leave the process in telemetry and exception messages.

    Reasons can quote user content (schema errors, judge reasoning, custom
    guards), so they are withheld unless ``PYDANTIC_AI_GUARDRAILS_TRACE_REASONS=1``.
    """
    return os.environ.get('PYDANTIC_AI_GUARDRAILS_TRACE_REASONS') == '1'


def loggable(reason: object) -> str:
    """*reason* as it may appear in a log line, which an OpenTelemetry setup may export.

    The full text only when :func:`trace_reasons` allows it, else the detected categories.
    """
    if trace_reasons():
        return str(reason)
    return ', '.join(getattr(reason, 'categories', ())) or 'check failed (reason withheld)'
