"""Built-in emergency scenarios for demos and smoke tests."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Scenario:
    key: str
    title: str
    initial: str
    followup: str


SCENARIOS: list[Scenario] = [
    Scenario(
        "1",
        "Medical emergency in Japan",
        "I'm in Tokyo and my 68-year-old father suddenly has chest pain and shortness of breath. "
        "We're US citizens and don't speak Japanese. What do we do?",
        "The ambulance took him to St. Luke's. We have standard travel insurance - "
        "will it cover this and a possible medical flight home?",
    ),
    Scenario(
        "2",
        "Lost passport in Italy",
        "My passport was stolen in Rome and my flight home to the US is in 2 days.",
        "I filed a police report. What exactly do I need to bring to the embassy?",
    ),
    Scenario(
        "3",
        "Earthquake in Morocco",
        "There was just a strong earthquake near Marrakech. We're a family of 4, "
        "UK citizens, and our hotel was evacuated.",
        "We need somewhere to stay tonight and a way to get to the airport tomorrow.",
    ),
    Scenario(
        "4",
        "Civil unrest in Egypt",
        "There are protests and road blockades near my hotel in Cairo. I'm alone and worried.",
        "My phone network keeps dropping. How can I stay in touch with my family?",
    ),
    Scenario(
        "5",
        "Business trip disrupted by typhoon",
        "A typhoon cancelled all flights out of Bangkok and I have a board meeting in Singapore in 36 hours.",
        "Is there a ground or rail option, and what should I tell my company?",
    ),
    Scenario(
        "6",
        "Altitude sickness while trekking in Nepal",
        "My friend has a bad headache, dizziness and confusion at 4,500m on the Everest trek.",
        "We descended 500m and she feels slightly better. Do we still need a helicopter?",
    ),
]

SCENARIOS_BY_KEY = {s.key: s for s in SCENARIOS}
