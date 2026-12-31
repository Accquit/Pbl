"""Rule-assisted extraction of tourism fields with optional spaCy location NER."""

import logging
import re

import spacy


logger = logging.getLogger(__name__)
_nlp = None
_nlp_unavailable = False

_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_AMOUNT = r"\d[\d,]*(?:\.\d+)?"
_SCALE = r"(?:k|thousand|lakh|lac)?"
_CURRENCY_BEFORE = re.compile(rf"(?P<currency>₹|INR\b|Rs\.?|USD\b|EUR\b|\$)\s*(?P<amount>{_AMOUNT})\s*(?P<scale>{_SCALE})", re.IGNORECASE)
_CURRENCY_AFTER = re.compile(rf"(?P<amount>{_AMOUNT})\s*(?P<scale>{_SCALE})\s*(?P<currency>rupees?\b|INR\b|Rs\.?|dollars?\b|USD\b|EUR\b|euros?\b|₹|\$)", re.IGNORECASE)
_BUDGET_CONTEXT = re.compile(rf"\b(?:budget|under|within|below|spend|spending|cost(?:ing)?)\b[^\d]{{0,18}}(?P<amount>{_AMOUNT})\s*(?P<scale>{_SCALE})", re.IGNORECASE)


def load_nlp():
    """Load spaCy NER when installed; never download a model during a request."""
    global _nlp, _nlp_unavailable
    if _nlp is None and not _nlp_unavailable:
        try:
            _nlp = spacy.load("en_core_web_sm")
        except OSError:
            _nlp_unavailable = True
            logger.info("spaCy en_core_web_sm is unavailable; destination NER is disabled.")
    return _nlp


def _field(raw, normalized=None, status=None):
    return {
        "raw": raw,
        "normalized": normalized,
        "status": status or ("recognized" if raw is not None else "missing"),
    }


def _parse_amount(match):
    value = float(match.group("amount").replace(",", ""))
    scale = (match.groupdict().get("scale") or "").casefold()
    if scale == "k":
        value *= 1_000
    elif scale == "thousand":
        value *= 1_000
    elif scale in {"lakh", "lac"}:
        value *= 100_000
    return int(value) if value.is_integer() else value


def _currency_code(value):
    currency = value.casefold()
    if currency in {"₹", "inr", "rs", "rs."} or "rupee" in currency:
        return "INR"
    if currency in {"$", "usd"} or "dollar" in currency:
        return "USD"
    if currency == "eur" or "euro" in currency:
        return "EUR"
    return None


def _extract_budget(text):
    match = _CURRENCY_BEFORE.search(text) or _CURRENCY_AFTER.search(text)
    if match:
        raw = match.group(0)
        currency = _currency_code(match.group("currency"))
        return raw, {"amount": _parse_amount(match), "currency": currency}, "recognized"

    match = _BUDGET_CONTEXT.search(text)
    if match:
        raw = match.group(0)
        return raw, {"amount": _parse_amount(match), "currency": None}, "uncertain"
    return None, None, "missing"


def _extract_duration(text):
    number_words = "|".join(_NUMBER_WORDS)
    match = re.search(
        rf"\b(?P<number>\d+|{number_words})[\s-]*(?P<unit>days?|nights?|weeks?|months?|din)\b",
        text,
        re.IGNORECASE,
    )
    if not match:
        return None, None
    number = match.group("number").casefold()
    value = int(number) if number.isdigit() else _NUMBER_WORDS[number]
    unit = match.group("unit").casefold()
    normalized_unit = "days" if unit == "din" else unit
    if not normalized_unit.endswith("s"):
        normalized_unit += "s"
    return match.group(0), {"value": value, "unit": normalized_unit}


def _extract_location(text, doc):
    if doc:
        locations = [ent.text for ent in doc.ents if ent.label_ in {"GPE", "LOC"}]
        if locations:
            candidate = re.sub(
                r"\s+\b(?:for|in|to|on|at|and|by|with|during|under|over|from)\b.*$",
                "",
                locations[0],
                flags=re.IGNORECASE,
            ).strip(" ,.")
            if candidate:
                return candidate

    # Explicit Hinglish travel constructions are useful when English spaCy NER
    # misses a correctly capitalized destination (for example, "Jaipur jaana").
    patterns = (
        re.compile(
            r"\b(?P<place>[A-Z][A-Za-z]+(?:[ -][A-Z][A-Za-z]+)?)\s+(?i:jaana|jana|ghoomne|ghumne)\b"
        ),
        re.compile(
            r"\b(?P<place>[A-Z][A-Za-z]+)\s+(?i:ke\s+baare|ke\s+bare)\b"
        ),
    )
    for pattern in patterns:
        match = pattern.search(text)
        if match:
            return match.group("place")

    # spaCy sometimes misses places in short chat messages (including names
    # preceded by "the"). Use a conservative proper-name fallback in a travel
    # construction instead of treating every capitalized token as a place.
    travel_place = re.search(
        r"(?i:\b(?:trip|journey|vacation|holiday|tour|travel|retreat|honeymoon)\b).{0,40}?"
        r"\b(?i:to|through|across|in)\s+(?:(?i:the)\s+)?"
        r"(?P<place>[A-Z][a-z]+(?:[ -][A-Z][a-z]+)*)\b",
        text,
    )
    if travel_place:
        candidate = travel_place.group("place")
        return candidate
    return None


def extract_entities(text):
    """Return compatible legacy fields plus explicit raw/normalized/status fields."""
    if not isinstance(text, str) or not text.strip():
        return {"structured": {}}

    nlp = load_nlp()
    doc = nlp(text) if nlp else None
    location = _extract_location(text, doc)

    duration, duration_normalized = _extract_duration(text)
    budget, budget_normalized, budget_status = _extract_budget(text)
    lowered = text.casefold()

    styles = (
        "adventure", "relaxation", "cultural", "luxury",
        "romantic", "honeymoon", "family", "backpacking", "wellness",
    )
    style = next((value for value in styles if re.search(rf"\b{re.escape(value)}\b", lowered)), None)
    if style is None and re.search(
        r"\b(?:budget[- ]friendly|low[- ]budget|budget)\s+(?:trip|travel|stay|holiday)\b|"
        r"\b(?:trip|travel|stay|holiday)\s+(?:on\s+)?a\s+budget\b",
        lowered,
    ):
        style = "budget"

    group_match = re.search(
        r"\b(?:for|with|group of)\s+(\d+)\s+(?:people|persons|travelers|travellers|adults|pax)\b",
        lowered,
    )
    group_size = int(group_match.group(1)) if group_match else None

    transport_match = re.findall(r"\b(flights?|planes?|trains?|buses|bus|cars?|taxis?|ferries|ferry)\b", lowered)
    transport = transport_match[-1] if transport_match else None
    transport = transport.rstrip("s") if transport and transport.endswith("s") and transport not in {"bus", "buses"} else transport
    if transport == "buses":
        transport = "bus"
    elif transport == "ferries":
        transport = "ferry"
    if transport == "plane":
        transport = "flight"

    accommodation_matches = re.findall(r"\b(hotels?|hostels?|resorts?|homestays?|guesthouses?)\b", lowered)
    accommodation = accommodation_matches[-1] if accommodation_matches else None
    if accommodation and accommodation.endswith("s"):
        accommodation = accommodation[:-1]

    seasons = ("spring", "summer", "monsoon", "autumn", "fall", "winter")
    season = next((value for value in seasons if re.search(rf"\b{value}\b", lowered)), None)
    if season == "fall":
        season = "autumn"

    entities = {
        "location": location,
        "duration": duration,
        "budget": budget,
        "style": style,
    }
    entities = {key: value for key, value in entities.items() if value is not None}
    entities["structured"] = {
        "destination": _field(location, location),
        "duration": _field(duration, duration_normalized),
        "budget": _field(budget, budget_normalized, budget_status),
        "travel_style": _field(style, style),
        "group_size": _field(group_match.group(0) if group_match else None, group_size),
        "transport_mode": _field(transport, transport),
        "accommodation_type": _field(accommodation, accommodation),
        "season": _field(season, season),
    }
    return entities


if __name__ == "__main__":
    for sample in (
        "Plan a luxury honeymoon trip to Bali for six days under ₹80,000.",
        "Jaipur jaana hai 3 din ke liye, budget 10k hai.",
        "Switch the bus to a train and reduce the hotel budget.",
    ):
        print(extract_entities(sample))
