# TourAI intent annotation guidelines

Use the user's primary requested outcome as the label. Do not label a message from a single travel keyword when its requested action points to another intent. Hinglish and English messages follow the same rules; translate the intent, not the wording.

## Intent definitions

| Intent | Use when the user primarily asks to… | Boundary examples |
| --- | --- | --- |
| `plan_trip` | Create or organize a trip, itinerary, or travel plan. | “Plan five days in Paris under ₹80,000” is `plan_trip`; the budget is a constraint on the plan. |
| `modify_itinerary` | Change an existing or explicitly proposed itinerary, including its stops, timing, transport, lodging, pace, or budget allocation. | “Swap the bus for a train in this plan” is `modify_itinerary`. A general question about train routes is `transport_query`. |
| `explore_places` | Find sights, activities, neighborhoods, or things to do within a named destination. | “Nature trails in Manali” is `explore_places`; asking which destination has nature trails is `destination_recommendation`. |
| `destination_recommendation` | Choose or compare destinations based on preferences, season, budget, or trip type. | “Where should I go for quiet beaches?” is `destination_recommendation`; asking for beaches in Goa is `explore_places`. |
| `hotel_query` | Ask about accommodation options, amenities, location, rates, or booking considerations. | “Hotels with airport shuttles in Dubai” is `hotel_query`; replacing a hotel in an itinerary is `modify_itinerary`. |
| `restaurant_query` | Find restaurants, local dishes, dining areas, or food experiences tied to travel. | A travel food guide is `restaurant_query`; an unrelated recipe request is `out_of_scope`. |
| `transport_query` | Ask about routes, schedules, modes, tickets, or general transport options. | “Can I take a train from Jaipur to Delhi?” is `transport_query`; changing a planned bus leg to a train is `modify_itinerary`. |
| `budget_query` | Ask only about travel costs, estimates, affordability, or a budget breakdown. | “How much does Paris cost for five days?” is `budget_query`; “Plan Paris for five days under ₹80,000” is `plan_trip`. |
| `weather_query` | Ask about weather, climate, seasonal conditions, or weather-driven packing advice. | “Should I carry warm clothes for Paris in November?” is `weather_query`. General destination facts belong to `travel_information`. |
| `travel_information` | Ask for general destination facts, history, culture, language, travel rules, or context not primarily requesting a list of places. | “Why is Hampi historically important?” is `travel_information`; “What should I visit in Hampi?” is `explore_places`. |
| `out_of_scope` | Ask for something unrelated to tourism or travel. | Anime recommendations and workout advice are `out_of_scope`. A greeting alone may be labeled `out_of_scope` under the current 11-class schema; do not invent a greeting class. |

## Tie-breaking and uncertainty

1. Label the requested action, not every topic mentioned. If a trip plan includes a budget, destination, hotel, and transport constraint, use `plan_trip` unless the user is explicitly editing an existing plan.
2. An explicit edit to an existing or proposed itinerary takes precedence over the subject being edited. “Upgrade the hotel in this itinerary” is `modify_itinerary`, while “Which hotels offer airport shuttles?” is `hotel_query`.
3. A location-specific request for attractions is `explore_places`; a request to choose a location is `destination_recommendation`; a request for facts about a location is `travel_information`.
4. Weather-based packing advice is `weather_query` when weather is the reason for the question. A general packing checklist is `travel_information` only when clearly tied to a destination or trip; otherwise record the ambiguity for review.
5. Do not infer access to a prior itinerary from a follow-up such as “change it” unless conversation context is actually present in the example. If context is absent, label from the visible request and mark the annotation uncertain for review when no clear intent remains.
6. If two outcomes are equally central, do not silently force a label. Keep the example out of training until an annotator records the primary intent and a short rationale. Preserve the original text and record any later label change with its reason.
7. Do not use destination names, currency symbols, or keywords alone as intent labels. For example, “budget trip” can still be `plan_trip`, while “budget for my Paris trip?” is `budget_query`.

## `modify_itinerary` review priorities

The five-fold out-of-fold review surfaced 43 false-negative candidates and 18 false-positive candidates among 120 training examples currently labeled `modify_itinerary`. The largest false-negative confusions were `plan_trip` (23) and `hotel_query` (10); the largest false-positive confusion was `plan_trip` (9). These are model review candidates, not evidence that any current label is wrong.

Before changing labels, have an annotator review each candidate against the intent definitions, record a rationale, and adjudicate disagreements. After adjudication, expand the dataset with balanced minimal pairs that hold trip details constant while contrasting a new plan with an explicit edit to an existing/proposed plan. Cover dates, lodging, transport, activity order, pace, and budget allocation. Add hard negatives for hotel, transport, and budget questions that use edit-like verbs without requesting an itinerary change, and hard positives phrased without only “change” or “swap.” Preserve conversation context when an edit depends on earlier turns; do not infer missing context for a single-turn example.

## Dataset change log

These guidelines document the current annotation policy. They do not change any dataset labels or samples. Future edits should record the affected sample identifiers, old and new labels, rationale, and reviewer; never tune the held-out evaluation examples after inspecting predictions.

### 2026-10-12 review status

The 69-row OOF review queue has been inspected and summarized in `MODIFY_ITINERARY_REVIEW_SUMMARY.md`. It contains 43 false-negative candidates, 18 false-positive candidates, and 8 controls; all decision and note fields remain blank. No labels or dataset rows were changed. See `FRESH_EVALUATION_PROTOCOL.md` for the planned grouped reserved evaluation after adjudication.
