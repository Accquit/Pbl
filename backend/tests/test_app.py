import sys
import unittest
from pathlib import Path
from unittest.mock import patch


BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(BACKEND_DIR / "lib"))

import app as tourai_app  # noqa: E402
from nlp.entity_extractor import extract_entities as extract_entities_impl  # noqa: E402
from nlp.intent_classifier import get_intent as get_intent_impl  # noqa: E402


class ChatApiTests(unittest.TestCase):
    def setUp(self):
        self.client = tourai_app.app.test_client()
        self.intent_patch = patch.object(tourai_app, "get_intent", return_value=("plan_trip", 0.91))
        self.entity_patch = patch.object(tourai_app, "extract_entities", return_value={"location": "Paris"})
        self.response_patch = patch.object(
            tourai_app,
            "generate_tour_response_result",
            return_value={
                "text": "Local fallback response.",
                "generation": {"provider": "local", "mode": "fallback", "reason": "missing_api_key"},
            },
        )
        self.intent_patch.start()
        self.entity_patch.start()
        self.response_patch.start()

    def tearDown(self):
        self.intent_patch.stop()
        self.entity_patch.stop()
        self.response_patch.stop()

    def test_valid_request_returns_expected_schema_and_generation_source(self):
        response = self.client.post("/api/chat", json={"message": "Plan a trip to Paris"})

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["response"], "Local fallback response.")
        self.assertEqual(payload["intent"], "plan_trip")
        self.assertEqual(payload["generation"]["mode"], "fallback")
        self.assertEqual(payload["entities"]["location"], "Paris")
        self.assertEqual(set(payload), {"response", "generation", "intent", "entities", "confidence"})
        self.assertIsInstance(payload["response"], str)
        self.assertIsInstance(payload["generation"], dict)
        self.assertIsInstance(payload["entities"], dict)
        self.assertIsInstance(payload["confidence"], float)

    def test_health_endpoint_returns_status_schema(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"status": "healthy"})

    def test_real_classifier_and_extractor_flow_with_local_generation(self):
        local_result = {
            "text": "Local fallback response.",
            "generation": {"provider": "local", "mode": "fallback", "reason": "missing_api_key"},
        }
        with patch.object(tourai_app, "get_intent", side_effect=get_intent_impl), \
             patch.object(tourai_app, "extract_entities", side_effect=extract_entities_impl), \
             patch.object(tourai_app, "generate_tour_response_result", return_value=local_result):
            response = self.client.post("/api/chat", json={"message": "Plan a 5-day trip to Paris"})

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["intent"], "plan_trip")
        self.assertEqual(payload["entities"]["location"], "Paris")
        self.assertEqual(payload["generation"], local_result["generation"])

    def test_unhandled_backend_errors_return_generic_message(self):
        with patch.object(tourai_app, "get_intent", side_effect=RuntimeError("private internal detail")):
            response = self.client.post("/api/chat", json={"message": "hello"})

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.get_json(), {"error": "TourAI could not process the request. Please try again."})
        self.assertNotIn("private internal detail", response.get_data(as_text=True))

    def test_rejects_missing_and_non_string_messages(self):
        for payload in ({}, {"message": 42}, {"message": "  "}):
            with self.subTest(payload=payload):
                response = self.client.post("/api/chat", json=payload)
                self.assertEqual(response.status_code, 400)
                self.assertIn("error", response.get_json())

    def test_rejects_non_json_and_oversized_requests(self):
        non_json = self.client.post("/api/chat", data="message=hello", content_type="text/plain")
        oversized = self.client.post("/api/chat", json={"message": "x" * 4001})

        self.assertEqual(non_json.status_code, 400)
        self.assertEqual(oversized.status_code, 400)

    def test_cors_allows_the_configured_local_vite_origin(self):
        response = self.client.options(
            "/api/chat",
            headers={"Origin": "http://127.0.0.1:5173", "Access-Control-Request-Method": "POST"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get("Access-Control-Allow-Origin"), "http://127.0.0.1:5173")


if __name__ == "__main__":
    unittest.main()
