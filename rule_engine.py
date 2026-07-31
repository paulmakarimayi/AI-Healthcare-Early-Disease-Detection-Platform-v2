"""
Rule-based symptom scoring engine for Dengue and Malaria.
No reliable public ML dataset exists for these at symptom-level, so we use
a transparent WEIGHTED SCORING system based on WHO clinical symptom guidance.
This is intentionally NOT a black-box model — weights are shown to the user,
which is itself a form of explainability.
"""

# Symptom weights (WHO-informed, simplified for a screening tool)
DENGUE_WEIGHTS = {
    "high_fever": 25,
    "severe_headache": 15,
    "pain_behind_eyes": 15,
    "joint_muscle_pain": 20,
    "skin_rash": 15,
    "nausea_vomiting": 10,
    "mild_bleeding": 20,   # gums/nose - higher weight, warning sign
}

MALARIA_WEIGHTS = {
    "high_fever": 20,
    "chills_shivering": 25,
    "sweating": 15,
    "headache": 10,
    "nausea_vomiting": 10,
    "body_ache": 15,
    "fatigue": 10,
}

MAX_DENGUE_SCORE = sum(DENGUE_WEIGHTS.values())      # 120
MAX_MALARIA_SCORE = sum(MALARIA_WEIGHTS.values())    # 105

# Cholera weights - WHO/MSF clinical guidance: profuse "rice-water" watery
# diarrhea and vomiting are the hallmark signs; dehydration signs (sunken
# eyes, dry mouth) and rapid weak pulse indicate progression toward
# hypovolemic shock, which can be fatal within 12-72 hours untreated.
CHOLERA_WEIGHTS = {
    "watery_diarrhea": 30,       # profuse, "rice-water" appearance
    "vomiting": 15,              # typically painless, colourless
    "severe_dehydration": 25,    # sunken eyes, dry mouth, extreme thirst
    "muscle_cramps": 15,         # leg/muscle cramps from fluid/electrolyte loss
    "rapid_weak_pulse": 15,      # sign of progressing hypovolemic shock
}
MAX_CHOLERA_SCORE = sum(CHOLERA_WEIGHTS.values())    # 100

# Rabies weights - WHO guidance: rabies risk is driven almost entirely by
# EXPOSURE (an animal bite/scratch), not by symptoms - once neurological
# symptoms appear, rabies is close to 100% fatal. Any suspected exposure
# warrants immediate post-exposure prophylaxis (PEP) regardless of score.
# The weighting below reflects exposure severity; app.py additionally
# forces a "High" risk recommendation whenever a bite/scratch is reported,
# since that clinical urgency should never be softened by a percentage.
RABIES_WEIGHTS = {
    "animal_bite_scratch": 40,      # bitten/scratched by any animal
    "unprovoked_animal_attack": 20, # animal behaved strangely/unprovoked
    "wound_not_washed": 10,         # wound not washed immediately with water
    "tingling_at_wound": 15,        # tingling, itching, or pain at bite site
    "fever_after_bite": 10,         # fever/headache days after the bite
    "hydrophobia_agitation": 25,    # fear of water, agitation - late-stage emergency sign
}
MAX_RABIES_SCORE = sum(RABIES_WEIGHTS.values())      # 120


def score_condition(symptoms: dict, weights: dict, max_score: int):
    """
    symptoms: dict of {symptom_name: True/False}
    Returns: (risk_percent, contributing_factors sorted by weight desc)
    """
    total = 0
    contributions = []
    for symptom, present in symptoms.items():
        if present and symptom in weights:
            w = weights[symptom]
            total += w
            contributions.append((symptom, w))

    risk_percent = round((total / max_score) * 100, 1) if max_score else 0
    contributions.sort(key=lambda x: x[1], reverse=True)
    return risk_percent, contributions


def dengue_risk(symptoms: dict):
    return score_condition(symptoms, DENGUE_WEIGHTS, MAX_DENGUE_SCORE)


def malaria_risk(symptoms: dict):
    return score_condition(symptoms, MALARIA_WEIGHTS, MAX_MALARIA_SCORE)


def cholera_risk(symptoms: dict):
    return score_condition(symptoms, CHOLERA_WEIGHTS, MAX_CHOLERA_SCORE)


def rabies_risk(symptoms: dict):
    """
    Returns (risk_percent, contributions, force_urgent).
    force_urgent is True whenever an animal bite/scratch was reported -
    WHO guidance is that ANY suspected rabies exposure needs immediate
    post-exposure prophylaxis (PEP), regardless of how mild the symptom
    score looks. Rabies is essentially 100% fatal once symptomatic, so a
    screening tool must never let a low percentage discourage someone
    with a genuine bite from seeking urgent care.
    """
    risk_percent, contributions = score_condition(symptoms, RABIES_WEIGHTS, MAX_RABIES_SCORE)
    force_urgent = bool(symptoms.get("animal_bite_scratch"))
    return risk_percent, contributions, force_urgent


def risk_label(percent: float):
    if percent >= 60:
        return "High", "🔴"
    elif percent >= 30:
        return "Moderate", "🟠"
    else:
        return "Low", "🟢"
