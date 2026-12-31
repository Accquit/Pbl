"""Tourism response generation with explicit live/fallback provenance."""

import logging
import os
import re

from ai.gemini_config import configure_gemini


logger = logging.getLogger(__name__)
GENERATION_TIMEOUT_SECONDS = 30


def _local_fallback(intent, entities, reason):
    disclaimer = (
        "*Local fallback response — no live Gemini output. "
        "It does not verify current prices, availability, weather, or opening hours.*"
    )
    location = entities.get("location")
    duration = entities.get("duration")

    if intent == "plan_trip" and location and duration:
        match = re.search(r"\b(\d+)\s*(?:days?|nights?)\b", duration, re.IGNORECASE)
        day_count = min(max(int(match.group(1)), 1), 7) if match else 3
        lines = [
            disclaimer,
            "",
            f"Here is a planning outline for **{duration} in {location}**:",
        ]
        for day in range(1, day_count + 1):
            lines.extend([
                "",
                f"### Day {day}",
                "- Choose one main activity and group nearby stops to reduce travel time.",
                "- Leave a flexible break for meals and rest.",
                "- Check current local information before booking or visiting.",
            ])
        if match and int(match.group(1)) > day_count:
            lines.extend(["", "For the remaining days, repeat this flexible pattern around different areas."])
        return "\n".join(lines)

    if intent == "out_of_scope":
        return f"{disclaimer}\n\nI’m designed to help with travel planning and tourism questions."

    return (
        f"{disclaimer}\n\n"
        "I can offer general travel-planning guidance. Share a destination and any "
        "dates, budget, or preferences you want me to consider."
    )


def generate_tour_response_result(intent, entities, raw_message):
    """Return response text plus machine-readable live/fallback provenance."""
    entities = entities or {}

    if intent == "plan_trip" and not entities.get("location"):
        return {
            "text": "Where would you like to go?",
            "generation": {"provider": "local", "mode": "clarification", "reason": "missing_destination"},
        }
    if intent == "plan_trip" and not entities.get("duration"):
        return {
            "text": f"How many days are you planning to spend in {entities['location']}?",
            "generation": {"provider": "local", "mode": "clarification", "reason": "missing_duration"},
        }

    try:
        genai = configure_gemini()
        model = genai.GenerativeModel(os.getenv("GEMINI_MODEL", "gemini-flash-latest"))
    except RuntimeError:
        logger.info("Gemini is not configured; using local fallback.")
        return {
            "text": _local_fallback(intent, entities, "missing_api_key"),
            "generation": {"provider": "local", "mode": "fallback", "reason": "missing_api_key"},
        }
    except Exception as error:
        logger.warning("Gemini configuration failed (%s).", type(error).__name__)
        return {
            "text": _local_fallback(intent, entities, "configuration_error"),
            "generation": {"provider": "local", "mode": "fallback", "reason": "configuration_error"},
        }

    context_parts = []
    for key, title in (
        ("location", "Location"),
        ("duration", "Duration"),
        ("budget", "Budget"),
        ("style", "Travel style"),
    ):
        if entities.get(key):
            context_parts.append(f"{title}: {entities[key]}")
    context = "\n".join(context_parts) if context_parts else "No structured entities detected."
    prompt = f"""
You are TourAI, a travel-planning assistant. Give helpful, clear, personalized
travel guidance using Markdown and headings no higher than level 3.

Intent: {intent}
Structured details extracted from the message:
{context}

User message: {raw_message}

Do not claim current weather, prices, booking availability, or opening hours.
If you give general recommendations, make clear that the user should verify
time-sensitive details with current sources.
"""

    try:
        response = model.generate_content(
            prompt,
            # Bound the whole HTTP request to the route's timeout budget.
            # The legacy SDK's default retry policy can otherwise outlive the
            # browser request timeout during transient service failures.
            request_options={"timeout": GENERATION_TIMEOUT_SECONDS, "retry": None},
        )
        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            logger.warning("Gemini returned an empty response.")
            return {
                "text": _local_fallback(intent, entities, "empty_response"),
                "generation": {"provider": "local", "mode": "fallback", "reason": "empty_response"},
            }
        return {
            "text": text.strip(),
            "generation": {"provider": "gemini", "mode": "live", "reason": None},
        }
    except Exception as error:
        message = str(error).casefold()
        if "429" in message or "quota" in message or "exhausted" in message:
            reason = "quota_exceeded"
        elif "401" in message or "403" in message or "api key" in message or "authentication" in message:
            reason = "authentication_failed"
        elif "deadline" in message or "timeout" in message or "timed out" in message:
            reason = "provider_timeout"
        else:
            reason = "api_error"
        # Never log exception messages: provider errors can contain request details.
        logger.warning("Gemini generation failed (%s; %s).", reason, type(error).__name__)
        return {
            "text": _local_fallback(intent, entities, reason),
            "generation": {"provider": "local", "mode": "fallback", "reason": reason},
        }


def generate_tour_response(intent, entities, raw_message):
    """Backward-compatible text-only API for existing scripts."""
    return generate_tour_response_result(intent, entities, raw_message)["text"]


if __name__ == "__main__":
    sample_entities = {"location": "Rome", "duration": "3 days", "budget": "1500 USD", "style": "cultural"}
    print(generate_tour_response("plan_trip", sample_entities, "Plan a 3 day cultural trip to Rome for 1500 USD."))
