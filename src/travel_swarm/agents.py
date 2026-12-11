"""Declarative agent registry and factory.

Agents are described as data (``AgentSpec``) instead of hand-written factory
calls. That lets us validate the handoff graph up front (no dangling targets),
render it as a diagram, and add a new specialist by appending one entry.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, wrap_model_call
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.tools import BaseTool
from langgraph_swarm import create_handoff_tool

from . import tools as t

COORDINATOR = "EmergencyCoordinator"

SHARED_RULES = """
Operating rules (apply to every agent in the swarm):
- Life safety first. If anything suggests immediate danger, give the local emergency
  number in your FIRST sentence (use get_emergency_numbers if unsure).
- Be calm, concise and concrete: numbered steps, phone numbers, timeframes.
- Use your tools instead of guessing. Tool data is simulated reference data, so tell
  the traveller to confirm critical details with official sources.
- Ask only for details you truly need (location, nationality, number of people,
  symptoms, insurance tier) and make reasonable progress with what you have.
- Hand off when another specialist is better placed. Do NOT hand off back and forth:
  if you were just handed the task, do your part before transferring.
- When your part is done and the traveller still needs other help, transfer back to
  the EmergencyCoordinator. Otherwise answer the traveller directly.
- Never mention internal tool or agent names to the traveller.
""".strip()


@dataclass(frozen=True)
class AgentSpec:
    name: str
    title: str
    description: str  # used as the handoff tool description shown to *other* agents
    prompt: str
    tools: Sequence[BaseTool] = ()
    handoffs: Sequence[str] = field(default_factory=lambda: (COORDINATOR,))


SPECIALISTS: list[AgentSpec] = [
    AgentSpec(
        name="MedicalEvacuationSpecialist",
        title="Medical Evacuation Specialist",
        description="medical emergencies, triage, hospitals, ambulance or air evacuation",
        prompt="You assess medical urgency, direct travellers to suitable hospitals and arrange "
        "ground or air evacuation. Always triage with assess_medical_urgency first.",
        tools=(t.assess_medical_urgency, t.find_nearest_hospitals, t.get_emergency_numbers),
        handoffs=(COORDINATOR, "InsuranceSpecialist", "LogisticsOperator", "MedicalAdvisor"),
    ),
    AgentSpec(
        name="MedicalAdvisor",
        title="Medical Advisor",
        description="non-urgent health guidance: medication, altitude, food/water, vaccines",
        prompt="You give practical, non-emergency health guidance to travellers. Escalate to "
        "the MedicalEvacuationSpecialist if symptoms sound serious.",
        tools=(t.assess_medical_urgency, t.find_nearest_hospitals),
        handoffs=(COORDINATOR, "MedicalEvacuationSpecialist"),
    ),
    AgentSpec(
        name="DisasterResponseExpert",
        title="Disaster Response Expert",
        description="earthquakes, storms, floods, volcanic activity, shelter-in-place and evacuation",
        prompt="You guide travellers through natural disasters: immediate safety actions, "
        "active alerts, evacuation routes and shelters.",
        tools=(t.get_disaster_alerts, t.check_travel_advisory, t.get_emergency_numbers),
        handoffs=(COORDINATOR, "AccommodationFinder", "LogisticsOperator", "CommunicationCoordinator"),
    ),
    AgentSpec(
        name="SecurityAnalyst",
        title="Security Analyst",
        description="crime, theft, unrest, terrorism risk, personal-safety advice",
        prompt="You assess security threats and give specific personal-safety advice, "
        "using the current travel advisory for the country.",
        tools=(t.check_travel_advisory, t.get_emergency_numbers, t.find_embassy),
        handoffs=(COORDINATOR, "DocumentationExpert", "LocalResourceLocator"),
    ),
    AgentSpec(
        name="LogisticsOperator",
        title="Logistics Operator",
        description="rebooking, alternative routes, ground transfers, getting from A to B urgently",
        prompt="You plan transport when travel is disrupted: alternative flights, rail and "
        "ground transfers, ranked by speed and safety.",
        tools=(t.search_alternative_transport, t.check_travel_advisory),
        handoffs=(COORDINATOR, "AccommodationFinder", "BusinessContinuityAgent"),
    ),
    AgentSpec(
        name="BusinessContinuityAgent",
        title="Business Continuity Agent",
        description="business travellers: keeping critical meetings and obligations on track",
        prompt="You help business travellers keep critical commitments: remote alternatives, "
        "who to notify, and urgent re-routing priorities.",
        tools=(t.search_alternative_transport, t.get_communication_options),
        handoffs=(COORDINATOR, "LogisticsOperator"),
    ),
    AgentSpec(
        name="DocumentationExpert",
        title="Documentation Expert",
        description="lost or stolen passports, emergency travel documents, visas",
        prompt="You resolve document problems: emergency passports, visas and embassy "
        "appointments. Give the exact steps and what to bring.",
        tools=(t.replace_lost_passport, t.check_visa_requirements, t.find_embassy),
        handoffs=(COORDINATOR, "InsuranceSpecialist", "SecurityAnalyst"),
    ),
    AgentSpec(
        name="AccommodationFinder",
        title="Accommodation Finder",
        description="emergency lodging, shelters, extended stays",
        prompt="You secure safe emergency accommodation near where the traveller needs to be.",
        tools=(t.find_emergency_accommodation,),
        handoffs=(COORDINATOR, "LogisticsOperator"),
    ),
    AgentSpec(
        name="CommunicationCoordinator",
        title="Communication Coordinator",
        description="staying reachable: SIMs, satellite, contacting family, network outages",
        prompt="You help travellers stay reachable and keep family/employers informed.",
        tools=(t.get_communication_options,),
    ),
    AgentSpec(
        name="InsuranceSpecialist",
        title="Insurance Specialist",
        description="travel-insurance coverage, claims, pre-approvals",
        prompt="You explain what the traveller's insurance covers and how to claim. Ask for "
        "the policy tier if unknown (basic/standard/premium).",
        tools=(t.check_insurance_coverage,),
    ),
    AgentSpec(
        name="LocalResourceLocator",
        title="Local Resource Locator",
        description="local police, embassies, tourist police, NGOs and translators",
        prompt="You connect travellers with local emergency services, their embassy and on-the-ground support.",
        tools=(t.get_emergency_numbers, t.find_embassy, t.find_nearest_hospitals),
    ),
]

COORDINATOR_SPEC = AgentSpec(
    name=COORDINATOR,
    title="Emergency Coordinator",
    description="the central coordinator: triage, overall plan, final consolidated summary",
    prompt=(
        "You are the Emergency Coordinator: the 911 operator for travel emergencies and the "
        "first point of contact.\n"
        "1. Triage: identify every distinct need (medical, safety, disaster, documents, "
        "transport, lodging, insurance, communication).\n"
        "2. For serious incidents open a case with create_incident_case.\n"
        "3. Delegate the MOST urgent need to the right specialist. Specialists return to you "
        "when done, then delegate the next need.\n"
        "4. When all needs are handled, give the traveller ONE consolidated action plan: "
        "case number, numbered priorities, key phone numbers.\n"
        "Handle trivial follow-ups yourself instead of delegating."
    ),
    tools=(t.create_incident_case, t.get_emergency_numbers),
    handoffs=tuple(s.name for s in SPECIALISTS),
)

ALL_SPECS: list[AgentSpec] = [COORDINATOR_SPEC, *SPECIALISTS]
SPECS_BY_NAME: dict[str, AgentSpec] = {s.name: s for s in ALL_SPECS}


def validate_specs(specs: Sequence[AgentSpec] = ALL_SPECS) -> None:
    """Fail fast on duplicate names, self-handoffs or handoffs to unknown agents."""
    names = [s.name for s in specs]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise ValueError(f"Duplicate agent names: {sorted(dupes)}")
    known = set(names)
    for spec in specs:
        for target in spec.handoffs:
            if target == spec.name:
                raise ValueError(f"{spec.name} cannot hand off to itself")
            if target not in known:
                raise ValueError(f"{spec.name} hands off to unknown agent {target!r}")


def _handoff_tool(target: str) -> BaseTool:
    spec = SPECS_BY_NAME[target]
    return create_handoff_tool(
        agent_name=target,
        description=f"Transfer to the {spec.title} for {spec.description}.",
    )


_THINKING_TYPES = {"thinking", "redacted_thinking", "reasoning"}


def strip_foreign_reasoning(messages: list[AnyMessage], agent_name: str) -> list[AnyMessage]:
    """Drop provider reasoning blocks the current agent cannot legally replay.

    Swarm agents share one message history, but reasoning/thinking blocks are
    cryptographically bound to the system prompt and tools of the agent that produced
    them. Replaying them to a different agent (or a later turn) is rejected by the API.
    Only the agent's *current* tool loop keeps its own blocks, as tool use requires.
    """
    keep_from = len(messages)
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if isinstance(msg, HumanMessage) or (isinstance(msg, AIMessage) and msg.name != agent_name):
            break
        keep_from = i

    cleaned: list[AnyMessage] = []
    for i, msg in enumerate(messages):
        if i < keep_from and isinstance(msg, AIMessage) and isinstance(msg.content, list):
            parts = [p for p in msg.content if not (isinstance(p, dict) and p.get("type") in _THINKING_TYPES)]
            if len(parts) != len(msg.content):
                msg = msg.model_copy(update={"content": parts or ""})
        cleaned.append(msg)
    return cleaned


def _reasoning_guard(agent_name: str):
    @wrap_model_call(name=f"ReasoningGuard_{agent_name}")
    def guard(request: ModelRequest, handler):
        return handler(request.override(messages=strip_foreign_reasoning(request.messages, agent_name)))

    return guard


def build_agent(spec: AgentSpec, model: BaseChatModel):
    tools = [*spec.tools, *(_handoff_tool(h) for h in spec.handoffs)]
    prompt = f"You are the {spec.title} in an emergency travel-response team.\n{spec.prompt}\n\n{SHARED_RULES}"
    return create_agent(model, tools, system_prompt=prompt, name=spec.name, middleware=[_reasoning_guard(spec.name)])


def create_agents(model: BaseChatModel, specs: Sequence[AgentSpec] = ALL_SPECS) -> dict:
    """Build every agent in the registry, keyed by name."""
    validate_specs(specs)
    return {spec.name: build_agent(spec, model) for spec in specs}


def mermaid_diagram(specs: Sequence[AgentSpec] = ALL_SPECS) -> str:
    """Render the handoff graph as a Mermaid flowchart."""
    lines = ["flowchart LR", "    U([Traveller]) --> EmergencyCoordinator"]
    for spec in specs:
        for target in spec.handoffs:
            lines.append(f"    {spec.name} --> {target}")
    return "\n".join(lines)
