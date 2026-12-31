# `modify_itinerary` review queue: reviewer memo

Review scope: the 69-row queue at `backend/nlp/experiment_results/tourai_modify_review_20261012T080456Z_19cfa5e1/modify_itinerary_review_queue.csv`. This memo records a text-based triage, not annotation decisions. The queue still contains 43 false-negative candidates, 18 false-positive candidates, and 8 controls. All 69 `annotator_decision` and `annotator_notes` fields are blank. No label was changed.

The current label is the dataset's existing label, not an independently verified truth. OOF predictions identify examples for review only; their uncalibrated decision margins are not probabilities and do not establish the correct intent.

## Likely boundary groups and proposed reviewer treatment

| Cases | What the text appears to request | Proposed human review |
| --- | --- | --- |
| FN candidates 541, 542, 544, 546, 548, 549, 555, 557, 559, 561, 563, 565, 589, 593, 595, 600, 605, 607, 643, 655, 656, 661, 664, 665, 668, 683, 684, 685 | Explicit revision verbs or references to “my/current” itinerary, schedule, trip, hotel, budget, route, or activities | Check against the `modify_itinerary` definition. If the text truly states an existing/proposed plan is being changed, retain `modify_itinerary`; preserve the current label unless the annotator records a contrary rationale. Some lodging/budget examples still need the boundary checks below. |
| FN candidates 574, 617 | “Budget under/below ₹…” without a stated plan to revise | Decide whether these are standalone `budget_query` constraints or edits to a known itinerary. Since the examples contain no prior turn, do not assume itinerary context. |
| FN candidates 554, 579, 581, 586, 600, 607, 618, 621, 629 | Hotel/stay change or preference language | Distinguish replacing lodging in an existing plan (`modify_itinerary`) from asking for or specifying accommodation (`hotel_query`). “Pet-friendly stay/hotel only” (579, 618) reads like a search constraint without context; “change my hotel” (554, 581, 621) is closer to an edit but should be checked against whether a current booking/plan is actually represented. |
| FN candidates 583, 584, 619, 671, 679; controls 573, 616 | Short imperative fragments such as “make it 5 days,” “switch flight to train,” “shorten the road trip,” “skip shopping,” “include local market/food tour,” or “shorter Manali trip” | These depend on a prior itinerary that is not present in the single-turn text. Add the actual preceding turn to the annotation unit or mark for adjudication; do not infer the missing context. |
| FP candidate 841 | “Budget Ladakh itinerary” | Adjudicate whether this is a new itinerary with a budget constraint (`plan_trip`) or a cost-only request (`budget_query`). It does not explicitly edit an existing plan. |
| FP candidate 895 | “Rishikesh rafting trip” | Decide whether the requested outcome is a new trip (`plan_trip`) or information about an activity (`explore_places`). The terse wording does not specify the outcome. |
| FP candidates 990, 994 | “Europe starting from Paris”; “London accessible tour” | Resolve whether these request a new itinerary, destination/activity information, or a travel constraint. Add a clearer utterance or context if the annotator cannot identify one primary outcome. |
| FP candidates 39, 493, 497, 500, 744, 763, 782, 835, 851, 853, 892, 926, 1160, 1206 | Standalone budget, hotel, out-of-scope, new-plan, or transport wording | Compare the requested outcome to the guide: budget-only → `budget_query`; accommodation options → `hotel_query`; unrelated requests → `out_of_scope`; creating an itinerary → `plan_trip`; general flight route/duration → `transport_query` or `travel_information`. In particular, 1206 (“Flight duration”) is informational rather than an itinerary edit. |
| Controls 564, 592, 642, 645, 648, 654 | Explicitly remove, move, or add itinerary content; change trip duration or transport in a named plan | Use as controls only after checking that the wording itself establishes an existing/proposed plan. These are likely positive examples under the current policy. |

The lists are triage groupings, not final labels. In particular, several examples in the first row also appear in later boundary rows because their subject matter is lodging or budget; a human should apply the more specific boundary question.

## Recommended annotation decisions and dataset work

1. Apply the existing rubric: `modify_itinerary` requires an edit to an existing or explicitly proposed plan. A travel keyword or imperative alone is not enough.
2. Keep the current label pending review; record `keep`, `change`, or `ambiguous`, a short rationale, reviewer, and adjudicator in the queue. For `ambiguous`, retain the source row outside the next training version until context is available or the example is rewritten and reviewed.
3. For context-dependent cases, include the preceding itinerary turn in the sample or exclude the single-turn fragment. Do not invent context.
4. After adjudication only, create a versioned dataset and a change ledger with row ID, old/new label, text/context changes, rationale, reviewer, adjudicator, and timestamp. The current queue has no completed annotation, so no dataset version is created by this review.
5. Add balanced minimal pairs for creating versus editing plans across schedule, lodging, transport, activities, pace, and budget. Include hard negatives for hotel/transport/budget requests that mention edit-like words but do not ask to revise an itinerary.

Source: five-fold out-of-fold predictions on the historical 1,200-row training partition; no fixed holdout rows were used to build this queue.
