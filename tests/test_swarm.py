"""Offline tests: a scripted fake model drives real handoffs through the swarm graph."""

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from travel_swarm.agents import ALL_SPECS, AgentSpec, mermaid_diagram, validate_specs
from travel_swarm.config import Settings
from travel_swarm.swarm import build_app, run_turn


class ScriptedModel(GenericFakeChatModel):
    """Fake chat model that accepts bind_tools and replays scripted messages."""

    def bind_tools(self, tools, **kwargs):
        return self


def test_registry_is_valid():
    validate_specs()
    assert len(ALL_SPECS) == 12


def test_every_specialist_can_return_to_coordinator_or_is_terminal():
    coordinator = ALL_SPECS[0]
    assert {s.name for s in ALL_SPECS[1:]} == set(coordinator.handoffs)


def test_validation_rejects_unknown_target():
    with pytest.raises(ValueError, match="unknown agent"):
        validate_specs([AgentSpec("A", "A", "a", "p", handoffs=("Ghost",))])


def test_validation_rejects_self_handoff():
    with pytest.raises(ValueError, match="itself"):
        validate_specs([AgentSpec("A", "A", "a", "p", handoffs=("A",))])


def test_mermaid_contains_edges():
    diagram = mermaid_diagram()
    assert diagram.startswith("flowchart")
    assert "EmergencyCoordinator --> MedicalEvacuationSpecialist" in diagram


def test_end_to_end_handoff_and_tool_call():
    script = iter(
        [
            # Coordinator delegates to the medical specialist.
            AIMessage("", tool_calls=[{"name": "transfer_to_medicalevacuationspecialist", "args": {}, "id": "1"}]),
            # Specialist triages with a real tool...
            AIMessage(
                "", tool_calls=[{"name": "assess_medical_urgency", "args": {"symptoms": "chest pain"}, "id": "2"}]
            ),
            # ...then replies.
            AIMessage("Call 119 now. This is CRITICAL."),
        ]
    )
    app = build_app(ScriptedModel(messages=script))
    settings = Settings(model="fake", max_retries=1)
    events = []
    result = run_turn(app, "My dad has chest pain in Tokyo", "t1", settings, events.append)

    assert result.agent == "MedicalEvacuationSpecialist"
    assert "119" in result.reply
    kinds = [(e.kind, e.agent) for e in events]
    assert ("handoff", "EmergencyCoordinator") in kinds
    assert ("tool", "MedicalEvacuationSpecialist") in kinds

    # Follow-up turns go straight to the active agent (swarm memory).
    app2_state = app.get_state({"configurable": {"thread_id": "t1"}}).values
    assert app2_state["active_agent"] == "MedicalEvacuationSpecialist"


def test_strip_foreign_reasoning_keeps_only_current_loop():
    from langchain_core.messages import HumanMessage, ToolMessage

    from travel_swarm.agents import strip_foreign_reasoning

    think = {"type": "thinking", "thinking": "...", "signature": "sig"}
    text = {"type": "text", "text": "hi"}
    history = [
        HumanMessage("help"),
        AIMessage([think, text], name="EmergencyCoordinator"),
        ToolMessage("ok", tool_call_id="1"),
        AIMessage([think, text], name="MedicalEvacuationSpecialist"),
        ToolMessage("ok", tool_call_id="2"),
    ]
    out = strip_foreign_reasoning(history, "MedicalEvacuationSpecialist")
    assert out[1].content == [text]  # coordinator's block removed
    assert out[3].content == [think, text]  # own current loop kept
