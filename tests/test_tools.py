from travel_swarm import tools as t


def test_medical_triage_levels():
    assert t.assess_medical_urgency.invoke({"symptoms": "Chest pain and sweating"})["urgency_level"] == "CRITICAL"
    assert t.assess_medical_urgency.invoke({"symptoms": "high fever"})["urgency_level"] == "URGENT"
    assert t.assess_medical_urgency.invoke({"symptoms": "mild cough"})["urgency_level"] == "ROUTINE"


def test_age_escalates_routine_to_urgent():
    out = t.assess_medical_urgency.invoke({"symptoms": "mild cough", "age": 80})
    assert out["urgency_level"] == "URGENT" and out["vulnerable_patient"]


def test_travel_advisory_known_and_unknown():
    assert t.check_travel_advisory.invoke({"country": "Egypt"})["level"] == 3
    assert t.check_travel_advisory.invoke({"country": "Atlantis"})["advisory"] == "UNKNOWN"


def test_emergency_numbers_fallback():
    assert t.get_emergency_numbers.invoke({"country": "Japan"})["numbers"]["ambulance"] == "119"
    assert "112" in t.get_emergency_numbers.invoke({"country": "Nowhere"})["numbers"].values()


def test_visa_fast_track():
    out = t.check_visa_requirements.invoke({"citizenship": "India", "destination": "Japan", "purpose": "medical"})
    assert out["visa_required"] and out["fast_track_available"]
    out = t.check_visa_requirements.invoke({"citizenship": "United States", "destination": "Japan"})
    assert not out["visa_required"]


def test_insurance_coverage():
    out = t.check_insurance_coverage.invoke({"incident_type": "evacuation", "policy_tier": "basic"})
    assert out["coverage"] == "Not covered"


def test_incident_case_is_deterministic():
    a = t.create_incident_case.invoke({"summary": "x", "severity": "high", "location": "Rome"})
    b = t.create_incident_case.invoke({"summary": "x", "severity": "high", "location": "Rome"})
    assert a["case_id"] == b["case_id"] and a["case_id"].startswith("ETR-")
