"""Swarm assembly and a resilient, observable turn runner."""

from __future__ import annotations

import logging
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.store.memory import InMemoryStore
from langgraph_swarm import create_swarm

from .agents import COORDINATOR, create_agents
from .config import Settings

log = logging.getLogger(__name__)


def build_model(settings: Settings) -> BaseChatModel:
    """Provider-agnostic model, e.g. ``anthropic:claude-sonnet-5-5`` or ``openai:gpt-4o``."""
    kwargs = {} if settings.temperature is None else {"temperature": settings.temperature}
    return init_chat_model(settings.model, **kwargs)


@contextmanager
def open_checkpointer(db_path: str | None) -> Iterator[BaseCheckpointSaver]:
    """In-memory by default; SQLite when a path is given, so conversations survive restarts."""
    if not db_path:
        yield InMemorySaver()
        return
    from langgraph.checkpoint.sqlite import SqliteSaver

    conn = sqlite3.connect(db_path, check_same_thread=False)
    try:
        yield SqliteSaver(conn)
    finally:
        conn.close()


def build_app(model: BaseChatModel, checkpointer: BaseCheckpointSaver | None = None):
    agents = create_agents(model)
    workflow = create_swarm(list(agents.values()), default_active_agent=COORDINATOR)
    return workflow.compile(checkpointer=checkpointer or InMemorySaver(), store=InMemoryStore())


# --------------------------------------------------------------------------- #
# Running a turn
# --------------------------------------------------------------------------- #


@dataclass
class TraceEvent:
    kind: str  # "handoff" | "tool" | "message"
    agent: str
    detail: str


@dataclass
class TurnResult:
    reply: str
    agent: str
    trace: list[TraceEvent] = field(default_factory=list)
    elapsed_s: float = 0.0


def _text(msg: BaseMessage) -> str:
    content = msg.content
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if isinstance(part, dict))


def _events_from(agent: str, messages: list[BaseMessage], seen: set[str]) -> Iterator[TraceEvent]:
    # Agent updates carry the whole shared history; only report messages not seen yet.
    for msg in messages:
        if msg.id:
            if msg.id in seen:
                continue
            seen.add(msg.id)
        if isinstance(msg, AIMessage):
            for call in msg.tool_calls:
                if call["name"].startswith("transfer_to_"):
                    continue  # reported from the ToolMessage below
                args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
                yield TraceEvent("tool", msg.name or agent, f"{call['name']}({args})")
        elif isinstance(msg, ToolMessage) and (msg.name or "").startswith("transfer_to_"):
            yield TraceEvent("handoff", agent, _text(msg).replace("Successfully transferred to ", ""))


_TRANSIENT_HINTS = ("rate", "overloaded", "timeout", "temporarily", "529", "503", "502", "connection")


def _is_transient(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return any(h in text for h in _TRANSIENT_HINTS)


def run_turn(
    app,
    user_input: str,
    thread_id: str,
    settings: Settings,
    on_event: Callable[[TraceEvent], None] | None = None,
) -> TurnResult:
    """Send one user message and stream agent activity until the swarm replies.

    Retries transient provider errors with exponential backoff. A retry RESUMES from
    the last checkpoint instead of re-sending the user's message, so partial progress
    (tool calls, handoffs) is never duplicated.
    """
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": settings.recursion_limit}
    start = time.monotonic()
    trace: list[TraceEvent] = []
    payload: dict[str, Any] | None = {"messages": [{"role": "user", "content": user_input}]}
    prior = app.get_state(config).values.get("messages", [])
    seen: set[str] = {m.id for m in prior if m.id}

    for attempt in range(1, settings.max_retries + 1):
        try:
            for update in app.stream(payload, config, stream_mode="updates"):
                for agent, delta in update.items():
                    for event in _events_from(agent, (delta or {}).get("messages", []), seen):
                        trace.append(event)
                        if on_event:
                            on_event(event)
            break
        except GraphRecursionError as exc:
            raise RuntimeError(
                "The agents kept handing off without resolving the request. "
                "Try rephrasing, or raise SWARM_RECURSION_LIMIT."
            ) from exc
        except Exception as exc:
            if attempt == settings.max_retries or not _is_transient(exc):
                raise
            delay = settings.retry_base_delay * 2 ** (attempt - 1)
            log.warning("Transient error (%s); retry %d in %.1fs", exc, attempt, delay)
            time.sleep(delay)
            # Resume an interrupted run rather than replaying the input.
            payload = None if app.get_state(config).next else payload

    state = app.get_state(config).values
    last_ai = next((m for m in reversed(state["messages"]) if isinstance(m, AIMessage) and _text(m)), None)
    return TurnResult(
        reply=_text(last_ai) if last_ai else "(no reply)",
        agent=state.get("active_agent") or COORDINATOR,
        trace=trace,
        elapsed_s=time.monotonic() - start,
    )
