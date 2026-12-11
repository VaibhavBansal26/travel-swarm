"""Tools the specialist agents can call.

All data here is SIMULATED reference data so the swarm runs end-to-end without
third-party API keys. Every function is deterministic and returns a plain dict,
which makes them easy to unit-test and to swap for real integrations later
(the agent layer only depends on the function signatures and docstrings).
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

from langchain_core.tools import tool

SIMULATED = "SIMULATED DATA - verify with official sources before acting."


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _key(text: str) -> str:
    return text.strip().lower()


# --------------------------------------------------------------------------- #
# Reference data
# --------------------------------------------------------------------------- #

EMERGENCY_NUMBERS: dict[str, dict[str, str]] = {
    "japan": {"police": "110", "ambulance": "119", "fire": "119"},
    "italy": {"general": "112", "police": "113", "ambulance": "118"},
    "egypt": {"police": "122", "ambulance": "123", "tourist_police": "126"},
    "thailand": {"police": "191", "ambulance": "1669", "tourist_police": "1155"},
    "mexico": {"general": "911"},
    "france": {"general": "112", "ambulance": "15", "police": "17"},
    "nepal": {"police": "100", "ambulance": "102", "tourist_police": "1144"},
    "united states": {"general": "911"},
    "india": {"general": "112", "ambulance": "108"},
    "morocco": {"police": "19", "ambulance": "15"},
}

# Level 1 (normal) .. 4 (do not travel)
TRAVEL_ADVISORIES: dict[str, tuple[int, str]] = {
    "japan": (1, "Exercise normal precautions."),
    "italy": (2, "Exercise increased caution due to terrorism."),
    "france": (2, "Exercise increased caution due to terrorism and civil unrest."),
    "egypt": (3, "Reconsider travel to some regions; avoid Sinai and border areas."),
    "thailand": (1, "Exercise normal precautions; avoid far-southern provinces."),
    "mexico": (2, "Exercise increased caution; several states are Level 4."),
    "nepal": (2, "Exercise increased caution in monsoon and trekking seasons."),
    "india": (2, "Exercise increased caution due to crime and terrorism."),
    "morocco": (2, "Exercise increased caution due to terrorism."),
}

ADVISORY_LABELS = {
    1: "EXERCISE NORMAL PRECAUTIONS",
    2: "EXERCISE INCREASED CAUTION",
    3: "RECONSIDER TRAVEL",
    4: "DO NOT TRAVEL",
}

HOSPITALS: dict[str, list[dict[str, str]]] = {
    "tokyo": [
        {"name": "St. Luke's International Hospital", "english": "yes", "level": "Tertiary / ER 24h"},
        {"name": "Tokyo Medical University Hospital", "english": "partial", "level": "Tertiary / ER 24h"},
    ],
    "rome": [
        {"name": "Policlinico Umberto I", "english": "partial", "level": "Tertiary / ER 24h"},
        {"name": "Rome American Hospital", "english": "yes", "level": "Private / ER 24h"},
    ],
    "cairo": [
        {"name": "As-Salam International Hospital", "english": "yes", "level": "Private / ER 24h"},
    ],
    "bangkok": [
        {"name": "Bumrungrad International Hospital", "english": "yes", "level": "Private / ER 24h"},
    ],
    "kathmandu": [
        {"name": "CIWEC Hospital", "english": "yes", "level": "Travel medicine / ER"},
    ],
}

ACTIVE_ALERTS: dict[str, list[str]] = {
    "japan": ["Seismic activity watch along Pacific coast", "Typhoon season advisory (Jun-Oct)"],
    "nepal": ["Monsoon landslide risk on mountain roads", "Flights to Lukla frequently delayed"],
    "thailand": ["Seasonal flooding in central provinces"],
    "mexico": ["Hurricane season advisory for Pacific and Gulf coasts"],
    "italy": ["Volcanic activity monitoring near Etna"],
    "morocco": ["Aftershock risk in High Atlas region"],
}

VISA_FREE: dict[str, set[str]] = {
    "united states": {"japan", "italy", "france", "mexico", "thailand", "morocco"},
    "india": {"nepal", "thailand"},
    "united kingdom": {"japan", "italy", "france", "mexico", "thailand", "morocco", "egypt"},
}

INSURANCE_COVERAGE: dict[str, dict[str, str]] = {
    "basic": {
        "medical": "Up to $50,000",
        "evacuation": "Not covered",
        "trip_interruption": "Up to $1,000",
        "lost_documents": "Not covered",
        "natural_disaster": "Not covered",
        "theft": "Up to $500",
    },
    "standard": {
        "medical": "Up to $250,000",
        "evacuation": "Up to $100,000",
        "trip_interruption": "Up to $5,000",
        "lost_documents": "Up to $500",
        "natural_disaster": "Trip interruption only",
        "theft": "Up to $2,000",
    },
    "premium": {
        "medical": "Up to $1,000,000",
        "evacuation": "Unlimited (pre-approval required)",
        "trip_interruption": "Up to $15,000",
        "lost_documents": "Up to $1,500",
        "natural_disaster": "Full re-routing and lodging",
        "theft": "Up to $5,000",
    },
}

# Symptom keywords weighted by severity.
CRITICAL_SYMPTOMS = {
    "chest pain",
    "not breathing",
    "difficulty breathing",
    "shortness of breath",
    "unconscious",
    "unresponsive",
    "seizure",
    "stroke",
    "slurred speech",
    "severe bleeding",
    "anaphylaxis",
    "allergic reaction",
    "overdose",
    "head injury",
    "suicidal",
    "heart attack",
    "paralysis",
    "crushing",
}
URGENT_SYMPTOMS = {
    "high fever",
    "fracture",
    "broken",
    "burn",
    "vomiting blood",
    "dehydration",
    "severe pain",
    "altitude sickness",
    "confusion",
    "dizziness",
    "fainting",
    "deep cut",
    "bite",
    "pregnant",
    "fever",
}


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #


@tool
def assess_medical_urgency(symptoms: str, age: int | None = None) -> dict:
    """Triage reported symptoms into CRITICAL / URGENT / ROUTINE.

    Args:
        symptoms: Free-text description of the symptoms.
        age: Patient age in years, if known (raises urgency for 65+ or under 2).
    """
    text = _key(symptoms)
    critical = sorted(s for s in CRITICAL_SYMPTOMS if s in text)
    urgent = sorted(s for s in URGENT_SYMPTOMS if s in text)
    vulnerable = age is not None and (age >= 65 or age < 2)

    if critical:
        level, action = "CRITICAL", "Call local emergency services immediately; consider air evacuation."
    elif urgent or vulnerable:
        level, action = "URGENT", "Seek care at an emergency department within hours."
    else:
        level, action = "ROUTINE", "Visit a clinic or telehealth provider; monitor symptoms."

    return {
        "urgency_level": level,
        "red_flags": critical + urgent,
        "vulnerable_patient": vulnerable,
        "recommended_action": action,
        "assessed_at": _now(),
        "disclaimer": "Automated triage is not a diagnosis.",
    }


@tool
def find_nearest_hospitals(city: str) -> dict:
    """List hospitals with emergency departments in a city, flagging English-speaking staff."""
    hospitals = HOSPITALS.get(_key(city))
    return {
        "city": city,
        "hospitals": hospitals or [],
        "note": None if hospitals else "No cached data; ask local emergency services or the embassy.",
        "source": SIMULATED,
    }


@tool
def get_emergency_numbers(country: str) -> dict:
    """Return police / ambulance / fire numbers for a country."""
    numbers = EMERGENCY_NUMBERS.get(_key(country))
    return {
        "country": country,
        "numbers": numbers or {"general_eu_or_gsm": "112"},
        "note": None if numbers else "Unknown country; 112 works on most GSM networks worldwide.",
    }


@tool
def check_travel_advisory(country: str) -> dict:
    """Get the government travel-advisory level (1-4) and summary for a country."""
    level, summary = TRAVEL_ADVISORIES.get(_key(country), (0, "No advisory on file."))
    return {
        "country": country,
        "level": level,
        "advisory": ADVISORY_LABELS.get(level, "UNKNOWN"),
        "summary": summary,
        "as_of": datetime.now(UTC).strftime("%Y-%m-%d"),
        "source": SIMULATED,
    }


@tool
def get_disaster_alerts(country: str) -> dict:
    """Get active natural-hazard alerts (earthquake, storm, flood, volcanic) for a country."""
    alerts = ACTIVE_ALERTS.get(_key(country), [])
    return {"country": country, "active_alerts": alerts, "count": len(alerts), "source": SIMULATED}


@tool
def find_emergency_accommodation(location: str, num_people: int = 1, accessible: bool = False) -> dict:
    """Find emergency lodging (shelters and partner hotels) for a group.

    Args:
        location: City or area.
        num_people: Number of people needing a bed.
        accessible: Whether wheelchair-accessible rooms are required.
    """
    rooms = max(1, (num_people + 1) // 2)
    return {
        "location": location,
        "options": [
            {
                "type": "Partner hotel",
                "rooms_held": rooms,
                "accessible": accessible,
                "est_rate_usd": 140 * rooms,
                "contact": "+1-800-555-0101",
            },
            {"type": "Red Cross / municipal shelter", "capacity": "open", "accessible": True, "cost": "free"},
        ],
        "source": SIMULATED,
    }


@tool
def check_visa_requirements(citizenship: str, destination: str, purpose: str = "tourism") -> dict:
    """Check entry/visa needs, including emergency or medical-visa fast tracks."""
    visa_free = _key(destination) in VISA_FREE.get(_key(citizenship), set())
    emergency = _key(purpose) in {"medical", "emergency", "evacuation"}
    return {
        "citizenship": citizenship,
        "destination": destination,
        "visa_required": not visa_free,
        "fast_track_available": emergency and not visa_free,
        "processing_time": "none" if visa_free else ("24-48 hours" if emergency else "5-10 business days"),
        "source": SIMULATED,
    }


@tool
def find_embassy(citizenship: str, country: str) -> dict:
    """Locate the traveller's embassy/consulate in a country and its 24h duty line."""
    digest = int(hashlib.sha1(f"{citizenship}{country}".lower().encode()).hexdigest(), 16)
    return {
        "embassy_of": citizenship,
        "in_country": country,
        "duty_officer_24h": f"+{digest % 90 + 10}-{digest % 900 + 100}-555-{digest % 9000 + 1000}",
        "services": ["Emergency passport (same/next day)", "Welfare checks", "Evacuation assistance"],
        "source": SIMULATED,
    }


@tool
def replace_lost_passport(citizenship: str, country: str, has_police_report: bool = False) -> dict:
    """Explain the steps and documents needed for an emergency travel document."""
    steps = [
        "File a police report for the loss/theft" + (" (done)" if has_police_report else ""),
        "Book an urgent appointment at your embassy/consulate",
        "Bring 2 passport photos, any ID copy, and proof of onward travel",
        "Pay the emergency document fee (~$100-$165)",
    ]
    return {
        "citizenship": citizenship,
        "country": country,
        "steps": steps,
        "typical_turnaround": "same day to 2 business days",
    }


@tool
def search_alternative_transport(origin: str, destination: str, urgent: bool = True) -> dict:
    """Find alternative routes (flight / rail / ground) when travel is disrupted."""
    return {
        "origin": origin,
        "destination": destination,
        "options": [
            {
                "mode": "flight",
                "via": "nearest hub",
                "departs_in": "3-6h" if urgent else "next day",
                "est_cost_usd": 650,
            },
            {"mode": "rail", "departs_in": "1-2h", "est_cost_usd": 120},
            {"mode": "private transfer", "departs_in": "within 1h", "est_cost_usd": 400},
        ],
        "source": SIMULATED,
    }


@tool
def check_insurance_coverage(incident_type: str, policy_tier: str = "standard") -> dict:
    """Check what a travel-insurance tier (basic/standard/premium) covers for an incident.

    Args:
        incident_type: One of medical, evacuation, trip_interruption, lost_documents,
            natural_disaster, theft.
        policy_tier: basic, standard or premium.
    """
    tier = INSURANCE_COVERAGE.get(_key(policy_tier), INSURANCE_COVERAGE["standard"])
    incident = _key(incident_type).replace(" ", "_")
    return {
        "policy_tier": policy_tier,
        "incident_type": incident,
        "coverage": tier.get(incident, "Unknown incident type; ask your insurer."),
        "claim_tips": [
            "Call the insurer's 24h assistance line BEFORE paying large bills if possible",
            "Keep all receipts, medical reports and police reports",
        ],
    }


@tool
def get_communication_options(country: str) -> dict:
    """Suggest reliable ways to communicate (eSIM, satellite, Wi-Fi) when networks are down."""
    return {
        "country": country,
        "options": [
            "Buy a local or travel eSIM (works within minutes if the phone is unlocked)",
            "Use hotel/airport Wi-Fi with Wi-Fi calling",
            "SMS often gets through when voice networks are congested",
            "Satellite messenger or iPhone/Android satellite SOS in remote areas",
        ],
        "tip": "Share a single status message with a check-in schedule to save battery.",
    }


@tool
def create_incident_case(summary: str, severity: str, location: str) -> dict:
    """Open a tracked incident case so every specialist works from one reference number."""
    case_id = "ETR-" + hashlib.sha1(f"{summary}{location}".encode()).hexdigest()[:8].upper()
    return {
        "case_id": case_id,
        "severity": severity.upper(),
        "location": location,
        "opened_at": _now(),
    }


ALL_TOOLS = [
    assess_medical_urgency,
    find_nearest_hospitals,
    get_emergency_numbers,
    check_travel_advisory,
    get_disaster_alerts,
    find_emergency_accommodation,
    check_visa_requirements,
    find_embassy,
    replace_lost_passport,
    search_alternative_transport,
    check_insurance_coverage,
    get_communication_options,
    create_incident_case,
]
