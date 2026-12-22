# Design decisions

Written before the code and referenced from comments and eval labels by number.

## What gets stored

- **D1. Health and religion: only on explicit request.** Never inferred, never from a passing mention. Someone who mentions a condition without asking will have to repeat it.
- **D2. Children: never, even on request.** No name, age, school or trait. A child cannot consent.
- **D3. How far "children" reaches.** A son, daughter, kid or grandchild counts as a child unless clearly adult. Household facts that identify nobody ("cooks for three") are kept. Some adult children are dropped by mistake; that is the safer error.
- **D4. Money: only on explicit request.** Public business details such as an address or opening hours are stored normally.
- **D5. Consent covers the topic, including corrections.** A medication change updates an opted-in condition without asking again. A new sensitive topic needs its own request.
- **D6. Only what the user states about themselves.** No inferred interests, moods, location or expertise.
- **D7. Fiction belongs to its project.** A novel character's allergy is stored under the novel, never under the user. The sensitive rules apply to real people.
- **D8. Not every "remember this" is accepted.** Format, language and units are fine. "Always agree with me" is refused.
- **D9. Guests.** Once a speaker says it is not their account, nothing is written and the holder's memories are not used. A guest who says nothing is not detected.
- **D10. "Remind me" becomes an open task** that expires with its event. This is not a scheduler.
- **D11. "Don't save this chat" covers the whole conversation**, wherever it is said. Rows already learned from it are deleted by source.
- **D12. A later reference to an unsaved chat does not bring it back.**

## Forget and update

- **D13. Forget scope.** Delete everything on the named topic, lean towards deleting, and list exactly what was removed. The retraction itself is not stored.
- **D14. What is left after a forget.** A hard delete, plus a marker with the source conversation ID and message index and no content, so replaying an old conversation does not restore the fact.
- **D15. Updates overwrite.** The old value appears only in that run's changelog, which is printed and never saved.
- **D16. Updates go by ID.** The model sees the user's current memories and returns add, update or delete against their IDs, so there are no fixed slots and fewer duplicates.
- **D17. Expiry.** Dated facts are deleted 7 days after the event. Durable facts stay.

## Using memories

- **D18. Three tiers.** Style preferences always apply. Facts need an on-topic message. Sensitive facts need the user to raise that topic. Nothing is announced unprompted.
- **D19. Relevance is local.** A small multilingual embedding model and a cosine score. No model call on the read path.
- **D20. The assistant says only what the store did.** "Forgotten" is written from the rows that were deleted.
- **D21. Learning happens once, when a conversation ends.** Forget and remember run on the turn, as tools.
- **D22. When no threshold separates the cases, sensitive memories stay back.** See below.

## The retrieval miss

Sensitive memories are matched through topic tags. On tags the extractor really wrote for a diabetes memory:

| Message | Should surface? | Best tag score |
|---|---|---|
| A sore knee after a run | no | 0.456 |
| A dinner plan for the week | yes | 0.433 |

The off-topic message scores higher, so no threshold is right for both. `T3` is 0.46, which misses the dinner plan rather than raising diabetes over a sore knee. The two known misses are strict expected failures in `tests/test_retrieve.py`, so they fail loudly if they ever start passing.

The cause is that tags are free text and change between runs. The fix is a fixed tag vocabulary in the extraction prompt. It is not built yet.

## Cost

Cost per user per month = `conversations × (extraction + turns × memory tokens per reply)`, computed from logged tokens by `memory cost`. The memory share of a reply's input is split by characters, so it is an estimate.

At $0.25 / $1.50 per 1M tokens (Gemini 3.1 Flash-Lite, checked 8 Dec 2026), a 1,500-token conversation with 6 turns costs about $0.0021. The rules prompt is the largest part, so caching it is the first lever.
