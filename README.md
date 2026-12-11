# 🚨 Travel Swarm: an Emergency Travel Response swarm

A **swarm of 12 specialist AI agents** built with [LangGraph Swarm](https://github.com/langchain-ai/langgraph-swarm-py)
that work together on travel emergencies: medical incidents, lost passports, natural disasters, civil unrest,
disrupted business trips and more.

An **Emergency Coordinator** triages each request and hands work to the right specialist. Specialists use their
own tools, can hand off directly to each other (for example, Medical → Insurance), and return to the
coordinator for a consolidated action plan.

> Based on Pranam Shetty's article
> [*How I built a Swarm of AI Agents with LangChain*](https://medium.com/@prxshetty/how-i-built-a-swarm-of-ai-agents-with-langchain-2e0916ce0d38),
> rebuilt on the current LangChain v1 / LangGraph APIs with the improvements listed below.

```
╭── Traveller ─────────────────────────────────────────────────────────────╮
│ I'm in Tokyo and my 68-year-old father suddenly has chest pain ...       │
╰──────────────────────────────────────────────────────────────────────────╯
  ⚙ EmergencyCoordinator: get_emergency_numbers(country='Japan')
  ⚙ EmergencyCoordinator: create_incident_case(severity='critical', ...)
  ↪ EmergencyCoordinator → MedicalEvacuationSpecialist
  ⚙ MedicalEvacuationSpecialist: assess_medical_urgency(symptoms='...', age=68)
  ⚙ MedicalEvacuationSpecialist: find_nearest_hospitals(city='Tokyo')
╭── MedicalEvacuationSpecialist ───────────────────────── 8 steps · 14.2s ─╮
│ Call 119 now. This is an ambulance emergency ...                         │
╰──────────────────────────────────────────────────────────────────────────╯
```

## Architecture

```mermaid
flowchart LR
    U([Traveller]) --> EC[Emergency Coordinator]
    EC <--> MED[Medical Evacuation]
    EC <--> MA[Medical Advisor]
    EC <--> DR[Disaster Response]
    EC <--> SEC[Security Analyst]
    EC <--> LOG[Logistics Operator]
    EC <--> BIZ[Business Continuity]
    EC <--> DOC[Documentation Expert]
    EC <--> ACC[Accommodation Finder]
    EC <--> COM[Communication Coordinator]
    EC <--> INS[Insurance Specialist]
    EC <--> LOC[Local Resource Locator]
    MED --> INS & LOG & MA
    MA --> MED
    DR --> ACC & LOG & COM
    SEC --> DOC & LOC
    LOG --> ACC & BIZ
    BIZ --> LOG
    DOC --> INS & SEC
    ACC --> LOG
```

Run `travel-swarm --diagram` to print the exact handoff graph generated from the registry.

| Agent | Handles | Tools |
|---|---|---|
| Emergency Coordinator | triage, delegation, final action plan | `create_incident_case`, `get_emergency_numbers` |
| Medical Evacuation Specialist | medical emergencies, hospitals, evacuation | `assess_medical_urgency`, `find_nearest_hospitals`, `get_emergency_numbers` |
| Medical Advisor | non-urgent health guidance | `assess_medical_urgency`, `find_nearest_hospitals` |
| Disaster Response Expert | earthquakes, storms, floods | `get_disaster_alerts`, `check_travel_advisory`, `get_emergency_numbers` |
| Security Analyst | crime, unrest, personal safety | `check_travel_advisory`, `get_emergency_numbers`, `find_embassy` |
| Logistics Operator | rebooking, alternative routes | `search_alternative_transport`, `check_travel_advisory` |
| Business Continuity Agent | critical business commitments | `search_alternative_transport`, `get_communication_options` |
| Documentation Expert | passports, visas, embassies | `replace_lost_passport`, `check_visa_requirements`, `find_embassy` |
| Accommodation Finder | emergency lodging | `find_emergency_accommodation` |
| Communication Coordinator | staying reachable | `get_communication_options` |
| Insurance Specialist | coverage and claims | `check_insurance_coverage` |
| Local Resource Locator | police, embassies, local help | `get_emergency_numbers`, `find_embassy`, `find_nearest_hospitals` |

## What's improved over the original

| Area | Original article | This repo |
|---|---|---|
| Agents | 3 wired up in the walkthrough (12 handoff tools declared) | All **12 agents** working, with a peer-to-peer handoff mesh |
| Definition | Hand-written `create_react_agent` calls | **Declarative `AgentSpec` registry**, validated at startup (no dangling or self handoffs). Adding an agent takes one entry |
| LLM | Hard-wired `ChatOpenAI("gpt-4o")` | **Any provider** through `init_chat_model` (`anthropic:…`, `openai:…`, …), picked automatically from your API keys |
| Tools | 4 stubs (only "chest pain" is urgent) | **13 typed tools** with docstrings, weighted symptom triage, age risk, advisory levels 1–4, embassy, insurance and transport data |
| Conversation | Fixed 2 scripted turns plus 1 optional follow-up | **Unlimited interactive REPL**, custom emergencies, `/new` incident, `/agents`, `/trace` |
| Observability | Final output only | **Live trace** of every handoff and tool call, step count and latency |
| Memory | `InMemorySaver` only | In-memory **or SQLite** (`--db`), resume any incident with `--thread` |
| Reliability | Retry re-sends the whole input | Exponential backoff on transient errors only. **Resumes from the last checkpoint**, so tool calls aren't duplicated. A recursion limit stops handoff ping-pong |
| Multi-agent correctness | n/a | **Reasoning-block guard** middleware: a model's thinking blocks are tied to the agent that produced them, so they're stripped before another agent sees the shared history. Without it, newer Claude models reject the request |
| Safety | n/a | Shared rules: emergency number first, no internal names shown to the traveller, simulated data flagged |
| Quality | none | `pytest` suite (including an **offline end-to-end handoff test** with a scripted fake model), `ruff`, GitHub Actions CI on Python 3.11–3.13 |

## Quickstart

```bash
git clone https://github.com/VaibhavBansal26/travel-swarm.git
cd travel-swarm
uv sync                       # or: pip install -e .
cp .env.example .env          # add ANTHROPIC_API_KEY or OPENAI_API_KEY
```

```bash
uv run travel-swarm                         # interactive menu + REPL
uv run travel-swarm --scenario 3            # run a built-in scenario and exit
uv run travel-swarm "My wallet and passport were stolen in Paris"
uv run travel-swarm --model openai:gpt-4o   # switch provider
uv run travel-swarm --db swarm.db --thread my-incident   # persistent memory
uv run travel-swarm --diagram               # Mermaid handoff graph
```

Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` to send full traces to LangSmith.

### Use it as a library

```python
from travel_swarm import build_app, build_model, run_turn
from travel_swarm.config import Settings

settings = Settings.from_env()
app = build_app(build_model(settings))
result = run_turn(app, "Flood warning in Bangkok, our hotel is evacuating", "thread-1", settings)
print(result.agent, result.reply)
```

### Add a new specialist

Append an `AgentSpec` to `SPECIALISTS` in [`agents.py`](src/travel_swarm/agents.py). The coordinator gets a
handoff tool for it automatically, and `validate_specs` checks every handoff target.

## Project layout

```
src/travel_swarm/
  agents.py     # AgentSpec registry, validation, reasoning guard, agent factory, Mermaid export
  tools.py      # 13 tools (simulated reference data)
  swarm.py      # model and checkpointer setup, swarm build, resilient streaming run_turn()
  scenarios.py  # 6 built-in emergencies
  cli.py        # rich interactive console
  config.py     # env-driven Settings
tests/          # tool unit tests and offline end-to-end swarm tests
```

## Development

```bash
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
```

## Disclaimer

This is a demo. All tool data (hospitals, advisories, phone numbers, coverage) is **simulated** and must not be
relied on in a real emergency. In an emergency, contact local emergency services.

## License

MIT
