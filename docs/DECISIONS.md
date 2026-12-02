# Decisions log

Decisions made without asking the student (working mode: "no questions, write the decision here").
Newest at the bottom. Each entry: what was decided, why, and how to undo it.

## D1. Contact de-masking lives in ingest, not in the normalizer (2026-12-02)

`radar/ingest/deobfuscate.py` runs inside `Anonymizer.anonymize()`, in memory, right before the
identifiers are replaced. **Why:** the raw text may never be stored, so a disguised contact
("@ ivan", "t . me / ivan", "восемь семь ноль…") must be recognised *before* the placeholder is made.
If the normalizer did it later, the disguised handle would already be on disk as plain text.
The normalizer (`radar/nlp/normalize.py`) only works on text that is already anonymized.

Safety rules: digit words are converted only when a run spells >= 10 digits and uses at least
one word (so "бір екі үш" in normal text is untouched); dotted numbers are converted only in the
phone/card shape (so "12.12.2026, 13.12.2026" is not a card); a plain digit run is left to the
anonymizer (so `wa.me/7701…` stays one link).
