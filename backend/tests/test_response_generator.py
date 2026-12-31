import sys
import unittest
from pathlib import Path
from unittest.mock import patch


BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(BACKEND_DIR / "lib"))

from ai import response_generator  # noqa: E402


class ResponseGeneratorTests(unittest.TestCase):
    def test_missing_credentials_use_explicit_local_fallback(self):
        with patch.object(response_generator, "configure_gemini", side_effect=RuntimeError("missing")):
            result = response_generator.generate_tour_response_result(
                "plan_trip",
                {"location": "Paris", "duration": "5 days"},
                "Plan a trip to Paris for five days.",
            )

        self.assertEqual(result["generation"]["provider"], "local")
        self.assertEqual(result["generation"]["mode"], "fallback")
        self.assertIn("Local fallback response", result["text"])
        self.assertIn("Day 5", result["text"])

    def test_missing_trip_entities_request_clarification_without_api_call(self):
        with patch.object(response_generator, "configure_gemini") as configure:
            result = response_generator.generate_tour_response_result("plan_trip", {}, "Plan a trip")

        configure.assert_not_called()
        self.assertEqual(result["generation"]["mode"], "clarification")
        self.assertEqual(result["generation"]["reason"], "missing_destination")

    def test_quota_errors_are_reported_as_fallback_without_exposing_provider_error(self):
        class FailingModel:
            def generate_content(self, prompt, request_options):
                raise RuntimeError("429 quota exceeded: private provider details")

        class FakeSdk:
            @staticmethod
            def GenerativeModel(name):
                return FailingModel()

        with patch.object(response_generator, "configure_gemini", return_value=FakeSdk()):
            result = response_generator.generate_tour_response_result("budget_query", {}, "How much should I budget?")

        self.assertEqual(result["generation"]["reason"], "quota_exceeded")
        self.assertNotIn("private provider details", result["text"])
        self.assertIn("Local fallback response", result["text"])

    def test_live_response_has_explicit_provenance_and_timeout(self):
        class LiveModel:
            def __init__(self):
                self.options = None

            def generate_content(self, prompt, request_options):
                self.options = request_options
                return type("Result", (), {"text": "A grounded general travel suggestion."})()

        live_model = LiveModel()

        class FakeSdk:
            @staticmethod
            def GenerativeModel(name):
                return live_model

        with patch.object(response_generator, "configure_gemini", return_value=FakeSdk()):
            result = response_generator.generate_tour_response_result("travel_information", {}, "Tell me about Kyoto")

        self.assertEqual(result["generation"]["provider"], "gemini")
        self.assertEqual(result["generation"]["mode"], "live")
        self.assertEqual(live_model.options, {"timeout": 30, "retry": None})

    def test_provider_deadline_uses_bounded_local_fallback(self):
        class FailingModel:
            def generate_content(self, prompt, request_options):
                self.options = request_options
                raise TimeoutError("provider deadline exceeded")

        class FakeSdk:
            @staticmethod
            def GenerativeModel(name):
                return FailingModel()

        with patch.object(response_generator, "configure_gemini", return_value=FakeSdk()):
            result = response_generator.generate_tour_response_result(
                "travel_information", {}, "Tell me about Kyoto"
            )

        self.assertEqual(result["generation"], {
            "provider": "local", "mode": "fallback", "reason": "provider_timeout"
        })
        self.assertIn("Local fallback response", result["text"])
        self.assertNotIn("provider deadline exceeded", result["text"])


if __name__ == "__main__":
    unittest.main()
