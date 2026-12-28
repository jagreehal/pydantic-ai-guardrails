"""Base classes and helpers for guardrail capabilities.

Each guardrail is a native pydantic-ai :class:`~pydantic_ai.capabilities.AbstractCapability`,
so it drops straight into ``Agent(..., capabilities=[...])`` alongside built-in
capabilities like ``FileSystem`` or ``Shell``.

Input guardrails run in :meth:`before_run` and block by raising
:class:`~pydantic_ai_guardrails.InputBlocked`. Output guardrails run in
:meth:`after_output_process` (the one hook that fires for both text and
structured output) and, by default, raise :class:`pydantic_ai.exceptions.ModelRetry`
so the model can rewrite a failing response.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from opentelemetry import metrics, trace
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.messages import (
    CapabilityPart,
    CompactionPart,
    InstructionDeltaPart,
    ModelMessage,
    ModelRequestPart,
    ModelResponse,
    RetryFeedbackPart,
    RetryPromptPart,
    SpeechPart,
    UserPromptPart,
)
from pydantic_ai.tools import RunContext

from pydantic_ai_guardrails.__version__ import __version__
from pydantic_ai_guardrails._exceptions import InputBlocked, OutputBlocked
from pydantic_ai_guardrails._types import (
    ContextGuardFunc,
    GuardFunc,
    OnInputFail,
    OnOutputFail,
    OutputCheckFunc,
    OutputContextCheckFunc,
)
from pydantic_ai_guardrails._utils import loggable, maybe_await, text_of, trace_reasons

logger = logging.getLogger('pydantic_ai_guardrails')
_tracer = trace.get_tracer('pydantic_ai_guardrails', __version__)
_decisions = metrics.get_meter('pydantic_ai_guardrails', __version__).create_counter(
    'guardrail.decisions',
    unit='{decision}',
    description='Guardrail decisions, by guardrail, decision and what was checked.',
)

#: One JSON object per guardrail decision, for SIEM / compliance export. Silent
#: until you attach a handler; a plain FileHandler produces JSON Lines:
#: ``logging.getLogger('pydantic_ai_guardrails.audit').addHandler(logging.FileHandler('audit.jsonl'))``
audit_logger = logging.getLogger('pydantic_ai_guardrails.audit')
audit_logger.setLevel(logging.INFO)
audit_logger.propagate = False  # keep JSON records out of the application's own logs

Decision = Literal['pass', 'block', 'retry', 'warn', 'redact', 'error']
Target = Literal['input', 'output', 'tool_call', 'tool_result', 'model_request']


class Violation(str):
    """A violation reason that also names what was detected.

    Return one from ``check`` in place of a plain ``str``. ``categories`` go on the
    span and audit record even when reasons are withheld, so use fixed names
    (``'jailbreak'``, ``'ssn'``), never text taken from the prompt or output.
    """

    categories: tuple[str, ...]

    def __new__(cls, reason: str, categories: Iterable[str] = ()) -> Violation:
        violation = super().__new__(cls, reason)
        violation.categories = tuple(categories)
        return violation


__all__ = (
    'GuardrailCapability',
    'InputGuardrailBase',
    'OutputGuardrailBase',
    'InputGuardrail',
    'OutputGuardrail',
    'Violation',
    'normalize_check_result',
    'guardrail_span',
)


#: Audit record field -> the span attribute it repeats.
_AUDIT_FIELDS = {
    'target': 'guardrail.target',
    'agent': 'gen_ai.agent.name',
    'conversation_id': 'gen_ai.conversation.id',
    'tool': 'gen_ai.tool.name',
}


class _Span:
    def __init__(
        self, span: trace.Span, name: str, run_id: str | None, trace_reasons: bool, attributes: dict[str, str]
    ) -> None:
        self._span = span
        self._name = name
        self._run_id = run_id
        self._attributes = attributes
        self._trace_reasons = trace_reasons
        self.recorded = False

    def record(self, decision: Decision, reason: str | None = None, exception_type: str | None = None) -> None:
        self.recorded = True
        self._span.set_attribute('guardrail.decision', decision)
        categories = getattr(reason, 'categories', ())
        if categories:
            self._span.set_attribute('guardrail.categories', categories)
        # Conversation IDs are unbounded, so they stay off the metric.
        _decisions.add(
            1,
            {k: v for k, v in self._attributes.items() if k != 'gen_ai.conversation.id'} | {'guardrail.decision': decision},
        )
        if reason is not None and self._trace_reasons:
            self._span.set_attribute('guardrail.reason', reason)
        if audit_logger.hasHandlers():
            span_ctx = self._span.get_span_context()
            entry: dict[str, Any] = {
                'timestamp': datetime.now(UTC).isoformat(),
                'guardrail': self._name,
                'decision': decision,
                'run_id': self._run_id,
                'trace_id': format(span_ctx.trace_id, '032x') if span_ctx.is_valid else None,
                'span_id': format(span_ctx.span_id, '016x') if span_ctx.is_valid else None,
            }
            for key, attribute in _AUDIT_FIELDS.items():
                if attribute in self._attributes:
                    entry[key] = self._attributes[attribute]
            if categories:
                entry['categories'] = list(categories)
            if exception_type is not None:
                entry['exception_type'] = exception_type
            if reason is not None and self._trace_reasons:
                entry['reason'] = reason
            audit_logger.info(json.dumps(entry))


@contextmanager
def guardrail_span(
    name: str, ctx: RunContext[Any] | None = None, *, target: Target, tool_name: str | None = None
) -> Iterator[_Span]:
    """Open an OpenTelemetry span ``guardrail <name>`` around one guardrail check.

    Uses the global tracer provider, so the span shows up nested in pydantic-ai's
    own agent trace (Logfire, or any OTel SDK). It is a no-op without an SDK.
    Each decision also adds one to the ``guardrail.decisions`` counter, which
    counts every check even when the trace is sampled out.
    ``guardrail.reason`` is recorded only when
    ``PYDANTIC_AI_GUARDRAILS_TRACE_REASONS=1``, since reasons may contain user content.
    Every decision is also written to :data:`audit_logger` (same reason rule).
    """
    reasons = trace_reasons()
    candidates = {
        'guardrail.name': name,
        'guardrail.target': target,
        'gen_ai.agent.name': getattr(getattr(ctx, 'agent', None), 'name', None),
        'gen_ai.conversation.id': getattr(ctx, 'conversation_id', None),
        'gen_ai.tool.name': tool_name,
    }
    attributes = {k: v for k, v in candidates.items() if v is not None}
    # Guardrail exceptions carry the reason in their message, and OTel's automatic
    # exception recording would copy it into an event and the status description.
    # Unless reasons are enabled, record only the exception type.
    with _tracer.start_as_current_span(
        f'guardrail {name}',
        attributes=attributes,
        record_exception=reasons,
        set_status_on_exception=reasons,
    ) as span:
        wrapper = _Span(span, name, getattr(ctx, 'run_id', None), reasons, attributes)
        try:
            yield wrapper
        except BaseException as exc:
            if not wrapper.recorded:  # the check itself errored (e.g. a judge or key function)
                wrapper.record('error', exception_type=type(exc).__name__)
            span.set_attribute('error.type', type(exc).__name__)
            if not reasons:
                span.set_attribute('guardrail.exception_type', type(exc).__name__)
                span.set_status(trace.StatusCode.ERROR)
            raise


class GuardrailCapability(AbstractCapability[Any]):
    """Shared base for every guardrail in this package.

    Guardrails are not part of pydantic-ai's serializable capability specs, so
    they opt out of a serialization name. ``name`` is used in log messages and
    on raised errors; a guardrail may expose a ``label`` attribute to override it.
    """

    @classmethod
    def get_serialization_name(cls) -> str | None:
        return None

    @property
    def name(self) -> str:
        return getattr(self, 'label', None) or type(self).__name__


def normalize_check_result(result: Any, *, default_reason: str) -> str | None:
    """Coerce a user check result into a violation reason, or ``None`` if it passes.

    Accepts ``True``/``None`` (pass), ``False`` (fail with *default_reason*),
    a ``str`` (fail with that reason), or ``(passed, reason)``.
    """
    if result is None or result is True:
        return None
    if result is False:
        return default_reason
    if isinstance(result, str):
        return result
    if isinstance(result, tuple):
        passed, reason = result
        return None if passed else (reason or default_reason)
    # Truthy/falsy fallback for anything exotic.
    return None if result else default_reason


def pending_parts(messages: Sequence[ModelMessage]) -> tuple[list[ModelRequestPart], ModelResponse | None]:
    """The parts the model has yet to answer, and the last response it gave.

    Requests with no response between them reach the model as one.
    """
    parts: list[ModelRequestPart] = []
    for message in reversed(messages):
        if isinstance(message, ModelResponse):
            return parts, message
        parts[:0] = message.parts
    return parts, None


def _prompt_text(ctx: RunContext[Any]) -> str | None:
    """The user text this run starts from, or ``None`` if there is none.

    Without a ``prompt`` argument the run answers the end of ``message_history``,
    which is how the UI adapters pass the user's message.
    """
    if ctx.prompt is not None:
        return text_of(ctx.prompt)
    prompts: list[str] = []
    for part in pending_parts(ctx.messages)[0]:
        if isinstance(part, (UserPromptPart, RetryFeedbackPart, CompactionPart)) or (
            isinstance(part, RetryPromptPart) and not part.tool_name
        ):
            prompts.append(text_of(part.content))
        elif isinstance(part, CapabilityPart) and part.source.authority != 'operator':
            # A client's system prompt arrives this way once it has been sanitized.
            prompts.append(text_of(part))
        elif isinstance(part, InstructionDeltaPart) and part.authority != 'operator':
            prompts.append(text_of(part.content))
        elif isinstance(part, SpeechPart) and part.transcript:
            prompts.append(part.transcript)
    return '\n'.join(prompts) if prompts else None


class InputGuardrailBase(GuardrailCapability):
    """Base for guardrails that validate the user prompt before the run starts.

    Subclasses implement :meth:`check` and declare an ``on_fail`` field.
    """

    on_fail: OnInputFail = 'raise'

    async def check(self, ctx: RunContext[Any], text: str) -> str | None:
        """Return a violation reason, or ``None`` if the input is allowed."""
        raise NotImplementedError

    async def before_run(self, ctx: RunContext[Any]) -> None:
        text = _prompt_text(ctx)
        if text is not None:
            await self._guard(ctx, text, 'input')

    async def _guard(self, ctx: RunContext[Any], text: str, target: Target, tool_name: str | None = None) -> None:
        """Check *text* and apply ``on_fail``."""
        with guardrail_span(self.name, ctx, target=target, tool_name=tool_name) as span:
            reason = await self.check(ctx, text)
            if reason is None:
                span.record('pass')
                return
            message = f'{self.name}: {reason}'
            if self.on_fail == 'warn':
                span.record('warn', reason)
                logger.warning('%s: %s', self.name, loggable(reason))
                return
            span.record('block', reason)
            raise InputBlocked(message, guardrail=self.name, reason=reason)


class OutputGuardrailBase(GuardrailCapability):
    """Base for guardrails that validate model output after the run produces it.

    Subclasses implement :meth:`check` (to block/retry) and/or :meth:`transform`
    (to rewrite the output, e.g. redaction), and declare an ``on_fail`` field.
    Runs in ``after_output_process``, which fires for both text and structured output.
    """

    on_fail: OnOutputFail = 'retry'

    async def check(self, ctx: RunContext[Any], output: Any, text: str) -> str | None:
        """Return a violation reason, or ``None`` if the output is allowed."""
        return None

    async def transform(self, ctx: RunContext[Any], output: Any, text: str) -> Any:
        """Optionally return a rewritten output. Return *output* unchanged to skip."""
        return output

    async def after_output_process(
        self,
        ctx: RunContext[Any],
        *,
        output_context: Any,
        output: Any,
    ) -> Any:
        # Skip streaming partials; the final output is validated when the stream ends.
        if getattr(ctx, 'partial_output', False):
            return output

        text = output if isinstance(output, str) else str(output)

        with guardrail_span(self.name, ctx, target='output') as span:
            rewritten = await self.transform(ctx, output, text)
            if rewritten is not output:
                span.record('redact')
                return rewritten

            reason = await self.check(ctx, output, text)
            if reason is None:
                span.record('pass')
                return output

            message = f'{self.name}: {reason}'
            if self.on_fail == 'warn':
                span.record('warn', reason)
                logger.warning('%s: %s', self.name, loggable(reason))
                return output
            if self.on_fail == 'retry':
                span.record('retry', reason)
                raise ModelRetry(message)
            span.record('block', reason)
            raise OutputBlocked(message, guardrail=self.name, reason=reason)


@dataclass
class InputGuardrail(InputGuardrailBase):
    """Run a custom check against the user prompt.

    Provide either ``guard`` (receives the prompt text) or ``context_guard``
    (receives the :class:`~pydantic_ai.tools.RunContext` and the prompt text).
    The check may be sync or async and return a ``bool``, a reason ``str``, or
    ``(passed, reason)``.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai_guardrails import InputGuardrail

    def not_too_long(text: str) -> bool:
        return len(text) <= 1000

    agent = Agent('openai:gpt-4o', capabilities=[InputGuardrail(guard=not_too_long)])
    ```
    """

    guard: GuardFunc | None = None
    context_guard: ContextGuardFunc | None = None
    on_fail: OnInputFail = 'raise'
    label: str | None = None

    def __post_init__(self) -> None:
        if self.guard is None and self.context_guard is None:
            raise ValueError('InputGuardrail needs either guard or context_guard')
        if self.guard is not None and self.context_guard is not None:
            raise ValueError('InputGuardrail accepts only one of guard or context_guard')

    async def check(self, ctx: RunContext[Any], text: str) -> str | None:
        if self.context_guard is not None:
            result = await maybe_await(self.context_guard(ctx, text))
        else:
            assert self.guard is not None
            result = await maybe_await(self.guard(text))
        return normalize_check_result(result, default_reason='input blocked')


@dataclass
class OutputGuardrail(OutputGuardrailBase):
    """Run a custom check against the model output.

    Provide either ``guard`` (receives the output value) or ``context_guard``
    (receives the :class:`~pydantic_ai.tools.RunContext` and the output value).
    On failure the default ``on_fail='retry'`` asks the model to try again.

    ```python
    from pydantic_ai import Agent
    from pydantic_ai_guardrails import OutputGuardrail

    def long_enough(output: str) -> bool:
        return len(output) >= 10

    agent = Agent('openai:gpt-4o', capabilities=[OutputGuardrail(guard=long_enough)])
    ```
    """

    guard: OutputCheckFunc | None = None
    context_guard: OutputContextCheckFunc | None = None
    on_fail: OnOutputFail = 'retry'
    label: str | None = None

    def __post_init__(self) -> None:
        if self.guard is None and self.context_guard is None:
            raise ValueError('OutputGuardrail needs either guard or context_guard')
        if self.guard is not None and self.context_guard is not None:
            raise ValueError('OutputGuardrail accepts only one of guard or context_guard')

    async def check(self, ctx: RunContext[Any], output: Any, text: str) -> str | None:
        if self.context_guard is not None:
            result = await maybe_await(self.context_guard(ctx, output))
        else:
            assert self.guard is not None
            result = await maybe_await(self.guard(output))
        return normalize_check_result(result, default_reason='output blocked')
