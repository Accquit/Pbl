"""Fixture-based regression evaluation for the tourism entity extraction rules.

The examples are explicit project test cases, not a representative corpus or
external human study. Their metrics are regression checks only.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"
BUNDLED_LIB = BACKEND_DIR / "lib"
sys.path.insert(0, str(BACKEND_DIR))
if BUNDLED_LIB.is_dir():
    sys.path.insert(0, str(BUNDLED_LIB))

from nlp.entity_extractor import extract_entities  # noqa: E402
from nlp.evaluate import RESULTS_ROOT, write_json  # noqa: E402


FIXTURES = [
    {"case_id": "luxury_honeymoon", "text": "Plan a luxury honeymoon trip to Bali for six days under ₹80,000.",
     "expected": {"destination": "Bali", "duration": {"value": 6, "unit": "days"},
                  "budget": {"amount": 80000, "currency": "INR"}, "travel_style": "luxury"}},
    {"case_id": "hinglish_budget", "text": "Jaipur jaana hai 3 din ke liye, budget 10k hai.",
     "expected": {"destination": "Jaipur", "duration": {"value": 3, "unit": "days"},
                  "budget": {"amount": 10000, "currency": None}}},
    {"case_id": "replacement_train", "text": "Switch the bus to a train and reduce the hotel budget.",
     "expected": {"transport_mode": "train", "accommodation_type": "hotel"}},
    {"case_id": "dubai_hotel", "text": "Which hotels should I book for a trip to Dubai with an airport shuttle?",
     "expected": {"destination": "Dubai", "accommodation_type": "hotel"}},
    {"case_id": "budget_trip", "text": "Plan a budget trip to Tokyo for 3 days.",
     "expected": {"destination": "Tokyo", "duration": {"value": 3, "unit": "days"}, "travel_style": "budget"}},
    {"case_id": "goa_group", "text": "A four-night adventure trip to Goa for 4 people by flight, staying in a hostel during monsoon.",
     "expected": {"destination": "Goa", "duration": {"value": 4, "unit": "nights"}, "travel_style": "adventure",
                  "group_size": 4, "transport_mode": "flight", "accommodation_type": "hostel", "season": "monsoon"}},
    {"case_id": "varanasi_cultural", "text": "Plan a cultural trip to Varanasi for 7 days in autumn, for 2 adults.",
     "expected": {"destination": "Varanasi", "duration": {"value": 7, "unit": "days"}, "travel_style": "cultural",
                  "group_size": 2, "season": "autumn"}},
    {"case_id": "prague_winter", "text": "A romantic 3-night trip to Prague by train, staying at a resort this winter.",
     "expected": {"destination": "Prague", "duration": {"value": 3, "unit": "nights"}, "travel_style": "romantic",
                  "transport_mode": "train", "accommodation_type": "resort", "season": "winter"}},
    {"case_id": "nepal_backpacking", "text": "Plan a backpacking trip to Nepal for 10 days, travelling by bus, with 3 travelers.",
     "expected": {"destination": "Nepal", "duration": {"value": 10, "unit": "days"}, "travel_style": "backpacking",
                  "group_size": 3, "transport_mode": "bus"}},
    {"case_id": "singapore_family", "text": "Take a family trip to Singapore for 2 weeks next summer, for 4 people.",
     "expected": {"destination": "Singapore", "duration": {"value": 2, "unit": "weeks"}, "travel_style": "family",
                  "group_size": 4, "season": "summer"}},
    {"case_id": "iceland_wellness", "text": "Plan a wellness retreat in Iceland for six nights, with a budget of USD 2,000.",
     "expected": {"destination": "Iceland", "duration": {"value": 6, "unit": "nights"},
                  "budget": {"amount": 2000, "currency": "USD"}, "travel_style": "wellness"}},
    {"case_id": "maldives_luxury", "text": "Plan a 5-day luxury trip to the Maldives, under Rs. 90,000, by plane.",
     "expected": {"destination": "Maldives", "duration": {"value": 5, "unit": "days"},
                  "budget": {"amount": 90000, "currency": "INR"}, "travel_style": "luxury", "transport_mode": "flight"}},
    {"case_id": "jaipur_guesthouse", "text": "Plan a three-day monsoon trip to Jaipur and find a guesthouse.",
     "expected": {"destination": "Jaipur", "duration": {"value": 3, "unit": "days"},
                  "accommodation_type": "guesthouse", "season": "monsoon"}},
    {"case_id": "ferry_replacement", "text": "Switch the flight to a ferry and the hostel to a hotel for our 3-day trip to Bali in spring.",
     "expected": {"destination": "Bali", "duration": {"value": 3, "unit": "days"},
                  "transport_mode": "ferry", "accommodation_type": "hotel", "season": "spring"}},
    {"case_id": "sri_lanka_bus", "text": "I will spend ₹25k on a 4-night adventure trip to Sri Lanka by bus.",
     "expected": {"destination": "Sri Lanka", "duration": {"value": 4, "unit": "nights"},
                  "budget": {"amount": 25000, "currency": "INR"}, "travel_style": "adventure", "transport_mode": "bus"}},
    {"case_id": "paris_no_budget", "text": "Plan an 8-day trip to Paris; I am not sure what to spend.",
     "expected": {"destination": "Paris", "duration": {"value": 8, "unit": "days"}}},
    {"case_id": "london_weather", "text": "Plan a winter trip to London, and tell me the weather.",
     "expected": {"destination": "London", "season": "winter"}},
    {"case_id": "rome_cultural", "text": "Plan a 1-week cultural trip through Rome with 2 people in spring.",
     "expected": {"destination": "Rome", "duration": {"value": 1, "unit": "weeks"}, "travel_style": "cultural",
                  "group_size": 2, "season": "spring"}},
    {"case_id": "peru_backpacking", "text": "Suggest a backpacking trip to Peru for five days.",
     "expected": {"destination": "Peru", "duration": {"value": 5, "unit": "days"}, "travel_style": "backpacking"}},
    {"case_id": "kyoto_relaxation", "text": "We want a relaxation trip in Kyoto for 2 nights and a group of 6 people.",
     "expected": {"destination": "Kyoto", "duration": {"value": 2, "unit": "nights"}, "travel_style": "relaxation", "group_size": 6}},
    {"case_id": "context_free_budget", "text": "The budget is 12k; what does the train ticket cost?",
     "expected": {"budget": {"amount": 12000, "currency": None}, "transport_mode": "train"}},
    {"case_id": "kerala_replacements", "text": "Plan a trip to Kerala; change the hotel to a resort and take the train.",
     "expected": {"destination": "Kerala", "transport_mode": "train", "accommodation_type": "resort"}},
    {"case_id": "sydney_family", "text": "Plan a 4-day family trip to Sydney for 5 travelers, staying in a homestay.",
     "expected": {"destination": "Sydney", "duration": {"value": 4, "unit": "days"}, "travel_style": "family",
                  "group_size": 5, "accommodation_type": "homestay"}},
    {"case_id": "bali_honeymoon", "text": "I want a romantic honeymoon in Bali for 7 nights under $3,000.",
     "expected": {"destination": "Bali", "duration": {"value": 7, "unit": "nights"},
                  "budget": {"amount": 3000, "currency": "USD"}, "travel_style": "romantic"}},
    {"case_id": "costa_rica_hostel", "text": "Book an adventure tour in Costa Rica for 2 weeks, staying at hostels, in summer.",
     "expected": {"destination": "Costa Rica", "duration": {"value": 2, "unit": "weeks"},
                  "travel_style": "adventure", "accommodation_type": "hostel", "season": "summer"}},
    {"case_id": "agra_two_days", "text": "Plan a 2-day trip to Agra.",
     "expected": {"destination": "Agra", "duration": {"value": 2, "unit": "days"}}},
    {"case_id": "peru_backpacking_multientity", "text": "A 10-day backpacking trip through Peru by bus, staying at a hostel.",
     "expected": {"destination": "Peru", "duration": {"value": 10, "unit": "days"},
                  "travel_style": "backpacking", "transport_mode": "bus", "accommodation_type": "hostel"}},
    {"case_id": "chennai_family_five", "text": "Plan a 4-night family trip to Chennai for 5 people.",
     "expected": {"destination": "Chennai", "duration": {"value": 4, "unit": "nights"},
                  "travel_style": "family", "group_size": 5}},
    {"case_id": "goa_ferry_homestay", "text": "Plan a trip to Goa by ferry and stay in a homestay.",
     "expected": {"destination": "Goa", "transport_mode": "ferry", "accommodation_type": "homestay"}},
    {"case_id": "agra_cultural_six_days", "text": "Plan a cultural 6-day trip to Agra.",
     "expected": {"destination": "Agra", "duration": {"value": 6, "unit": "days"}, "travel_style": "cultural"}},
    {"case_id": "delhi_train_three_nights", "text": "Travel to Delhi for 3 nights by train.",
     "expected": {"destination": "Delhi", "duration": {"value": 3, "unit": "nights"}, "transport_mode": "train"}},
    {"case_id": "switzerland_luxury_autumn", "text": "A luxury trip to Switzerland in autumn.",
     "expected": {"destination": "Switzerland", "travel_style": "luxury", "season": "autumn"}},
    {"case_id": "jaipur_budget_style", "text": "Plan a budget trip to Jaipur for 5 days by train.",
     "expected": {"destination": "Jaipur", "duration": {"value": 5, "unit": "days"},
                  "travel_style": "budget", "transport_mode": "train"}},
    {"case_id": "manali_explicit_no_budget", "text": "No budget specified for a trip to Manali in spring.",
     "expected": {"destination": "Manali", "season": "spring"}},
    {"case_id": "agra_cultural_two_people_winter", "text": "A cultural trip to Agra for 2 people in winter.",
     "expected": {"destination": "Agra", "travel_style": "cultural", "group_size": 2, "season": "winter"}},
    {"case_id": "maldives_honeymoon_budget", "text": "Plan a 5-night honeymoon in the Maldives under ₹75,000.",
     "expected": {"destination": "Maldives", "duration": {"value": 5, "unit": "nights"},
                  "budget": {"amount": 75000, "currency": "INR"}, "travel_style": "honeymoon"}},
    {"case_id": "bali_relaxation_six_adults", "text": "A 3-day relaxation trip in Bali for 6 adults.",
     "expected": {"destination": "Bali", "duration": {"value": 3, "unit": "days"},
                  "travel_style": "relaxation", "group_size": 6}},
    {"case_id": "goa_two_weeks_bus_monsoon_group", "text": "Plan a 2-week trip to Goa by bus in monsoon for 4 people.",
     "expected": {"destination": "Goa", "duration": {"value": 2, "unit": "weeks"},
                  "group_size": 4, "transport_mode": "bus", "season": "monsoon"}},
    {"case_id": "paris_budget_autumn_train", "text": "Plan a budget trip to Paris during autumn, traveling by train.",
     "expected": {"destination": "Paris", "travel_style": "budget", "transport_mode": "train", "season": "autumn"}},
    {"case_id": "jaipur_budget_50000", "text": "Plan a 7-day trip to Jaipur with a budget of ₹50,000.",
     "expected": {"destination": "Jaipur", "duration": {"value": 7, "unit": "days"},
                  "budget": {"amount": 50000, "currency": "INR"}}},
    {"case_id": "kerala_car_four_days", "text": "Plan a 4-day trip to Kerala by car.",
     "expected": {"destination": "Kerala", "duration": {"value": 4, "unit": "days"}, "transport_mode": "car"}},
    {"case_id": "maldives_plane_three_days", "text": "Plan a 3-day trip to the Maldives by plane.",
     "expected": {"destination": "Maldives", "duration": {"value": 3, "unit": "days"},
                  "transport_mode": "flight"}},
    {"case_id": "nepal_adventure_two_people", "text": "Plan a 3-night adventure trip to Nepal with 2 people.",
     "expected": {"destination": "Nepal", "duration": {"value": 3, "unit": "nights"},
                  "travel_style": "adventure", "group_size": 2}},
]

FIELD_NAMES = (
    "destination",
    "duration",
    "budget",
    "travel_style",
    "transport_mode",
    "accommodation_type",
    "group_size",
    "season",
)


def _normalized_prediction(entities: dict[str, Any], field: str):
    structured = entities.get("structured", {})
    if field == "destination":
        key = "destination"
    else:
        key = field
    return structured.get(key, {}).get("normalized")


def field_metrics(expected_values: list[Any], predicted_values: list[Any]) -> dict[str, Any]:
    true_positive = false_positive = false_negative = 0
    for expected, predicted in zip(expected_values, predicted_values):
        if expected is None:
            if predicted is not None:
                false_positive += 1
        elif predicted == expected:
            true_positive += 1
        else:
            false_negative += 1
            if predicted is not None:
                false_positive += 1

    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = true_positive / precision_denominator if precision_denominator else 0.0
    recall = true_positive / recall_denominator if recall_denominator else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "fixture_support": recall_denominator,
        "gold_positive_support": sum(value is not None for value in expected_values),
        "predicted_positive_count": sum(value is not None for value in predicted_values),
        "fixture_count": len(expected_values),
    }


def run_entity_evaluation(output_dir: Path | None = None) -> dict[str, Any]:
    predictions = [extract_entities(fixture["text"]) for fixture in FIXTURES]
    metrics = {}
    for field in FIELD_NAMES:
        expected_values = [fixture["expected"].get(field) for fixture in FIXTURES]
        predicted_values = [_normalized_prediction(result, field) for result in predictions]
        metrics[field] = field_metrics(expected_values, predicted_values)

    result = {
        "experiment_id": f"tourai_entity_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "fixture_count": len(FIXTURES),
        "ground_truth_note": (
            f"{len(FIXTURES)} manually authored synthetic fixtures with explicit expected values and absences. "
            "The expected values were checked against the literal text, and the rule-only regression run disables spaCy for deterministic fallback coverage. "
            "This remains a small targeted regression suite, not a representative or external annotated corpus; its metrics do not estimate general accuracy."
        ),
        "entity_extractor_scope": "Rule-assisted output; destination NER uses the installed spaCy model when available, followed by deterministic travel-construction fallbacks.",
        "field_metrics": metrics,
        "cases": [
            {
                "text": fixture["text"],
                "case_id": fixture["case_id"],
                "expected": fixture["expected"],
                "predicted": {
                    field: _normalized_prediction(prediction, field)
                    for field in FIELD_NAMES
                },
            }
            for fixture, prediction in zip(FIXTURES, predictions)
        ],
    }

    if output_dir is None:
        output_dir = RESULTS_ROOT / result["experiment_id"]
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / "entity_evaluation.json", result)
    print(json.dumps({"experiment_id": result["experiment_id"], "field_metrics": metrics, "results": str(output_dir)}, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    run_entity_evaluation(args.output_dir)


if __name__ == "__main__":
    main()
