import sys
import unittest
from pathlib import Path
from unittest.mock import patch


BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(BACKEND_DIR / "lib"))

from nlp import entity_extractor  # noqa: E402
from nlp.evaluate_entities import FIELD_NAMES, FIXTURES, _normalized_prediction  # noqa: E402


class TourismEntityExtractionTests(unittest.TestCase):
    def setUp(self):
        self._old_nlp = entity_extractor._nlp
        self._old_unavailable = entity_extractor._nlp_unavailable
        entity_extractor._nlp = None
        entity_extractor._nlp_unavailable = False

    def tearDown(self):
        entity_extractor._nlp = self._old_nlp
        entity_extractor._nlp_unavailable = self._old_unavailable

    def test_hinglish_duration_and_budget_normalize_without_inventing_currency(self):
        with patch.object(entity_extractor, "load_nlp", return_value=None):
            result = entity_extractor.extract_entities("Jaipur jaana hai 3 din ke liye, budget 10k hai.")

        self.assertEqual(result["duration"], "3 din")
        self.assertEqual(result["structured"]["duration"]["normalized"], {"value": 3, "unit": "days"})
        self.assertEqual(result["structured"]["budget"]["normalized"], {"amount": 10000, "currency": None})
        self.assertEqual(result["structured"]["budget"]["status"], "uncertain")
        self.assertEqual(result["location"], "Jaipur")
        self.assertEqual(result["structured"]["destination"]["status"], "recognized")
        self.assertEqual(result["structured"]["travel_style"]["status"], "missing")

    def test_currency_and_duration_are_normalized(self):
        with patch.object(entity_extractor, "load_nlp", return_value=None):
            result = entity_extractor.extract_entities("Plan a luxury trip for six days under ₹80,000.")

        self.assertEqual(result["structured"]["duration"]["normalized"], {"value": 6, "unit": "days"})
        self.assertEqual(result["structured"]["budget"]["normalized"], {"amount": 80000, "currency": "INR"})
        self.assertEqual(result["style"], "luxury")

        hyphenated = entity_extractor._extract_duration("Plan a 5-day trip")
        self.assertEqual(hyphenated, ("5-day", {"value": 5, "unit": "days"}))

    def test_transport_change_uses_requested_replacement_mode(self):
        with patch.object(entity_extractor, "load_nlp", return_value=None):
            result = entity_extractor.extract_entities("Switch the bus to a train and reduce the hotel budget.")

        self.assertEqual(result["structured"]["transport_mode"]["normalized"], "train")
        self.assertEqual(result["structured"]["accommodation_type"]["normalized"], "hotel")
        self.assertEqual(result["structured"]["budget"]["status"], "missing")
        self.assertEqual(result["structured"]["travel_style"]["status"], "missing")

    def test_budget_style_requires_a_trip_or_travel_context(self):
        with patch.object(entity_extractor, "load_nlp", return_value=None):
            result = entity_extractor.extract_entities("Suggest a budget trip to Tokyo.")

        self.assertEqual(result["style"], "budget")

    def test_accommodation_change_uses_requested_replacement_type(self):
        with patch.object(entity_extractor, "load_nlp", return_value=None):
            result = entity_extractor.extract_entities("Replace the hotel with a homestay in Kerala.")

        self.assertEqual(result["structured"]["accommodation_type"]["normalized"], "homestay")

    def test_bus_ferry_and_travel_destination_fallbacks(self):
        with patch.object(entity_extractor, "load_nlp", return_value=None):
            bus = entity_extractor.extract_entities("Plan a backpacking trip to Nepal by bus.")
            ferry = entity_extractor.extract_entities("Switch the flight to a ferry for our trip to Goa.")

        self.assertEqual(bus["structured"]["transport_mode"]["normalized"], "bus")
        self.assertEqual(bus["structured"]["destination"]["normalized"], "Nepal")
        self.assertEqual(ferry["structured"]["transport_mode"]["normalized"], "ferry")
        self.assertEqual(ferry["structured"]["destination"]["normalized"], "Goa")

    def test_manually_authored_entity_fixtures_match_rules_without_spacy(self):
        with patch.object(entity_extractor, "load_nlp", return_value=None):
            for fixture in FIXTURES:
                with self.subTest(case_id=fixture["case_id"]):
                    result = entity_extractor.extract_entities(fixture["text"])
                    for field in FIELD_NAMES:
                        self.assertEqual(
                            _normalized_prediction(result, field),
                            fixture["expected"].get(field),
                            f"{fixture['case_id']} field={field}",
                        )

    def test_missing_spacy_model_uses_rule_fallback_without_download(self):
        with patch.object(entity_extractor.spacy, "load", side_effect=OSError("model missing")) as load_model:
            result = entity_extractor.extract_entities("Plan a trip to Paris for five days.")

        load_model.assert_called_once_with("en_core_web_sm")
        self.assertEqual(result["location"], "Paris")
        self.assertEqual(result["structured"]["destination"]["status"], "recognized")


if __name__ == "__main__":
    unittest.main()
