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

## D2. Near-duplicate threshold: char 5-shingles, Jaccard >= 0.6 (2026-12-02)

Set in `radar/config.py` (`DEDUP_SHINGLE_SIZE`, `DEDUP_THRESHOLD`). Placeholders are replaced by
their kind (`<HANDLE_3f9a01bc>` -> `<handle>`) before shingling, so a copy with a new contact is
still a copy.

Measured on one invented template post (script was a throw-away, numbers are from 2026-12-02,
synthetic text only, **not** a result about real data):

| pair | Jaccard (k=5) |
|---|---|
| same text, other contact and amount | 0.74 |
| same text + one short sentence | 0.92 |
| same text + one long sentence | 0.61 |
| reworded post, same meaning (a paraphrase) | 0.28 |
| unrelated job ad | 0.03 |
| most similar pair of different posts in the 20-post demo set | 0.11 |

There is a wide empty gap between 0.28 (paraphrase, must stay separate: H1 is about paraphrases) and
0.61 (edited copy, must be merged). 0.6 sits at the lower edge of that gap. **Why lower, not
higher:** a missed duplicate leaks a test post into train and inflates the score; a wrongly merged
pair only makes a cluster a little bigger (costs nothing but a slightly less flexible split).
Clusters are single-linkage (A~B and B~C -> one cluster): same reasoning, safer for leakage.
**To re-check on real data (Dec 13):** `python -m radar.nlp.dedup --report` lists the most similar
pairs; read 20 pairs around 0.5-0.7 and move the threshold if copies are missed or different posts
are merged. Re-run `python -m radar.nlp.dedup --threshold X` to apply.

## D3. No MinHash (2026-12-02)

A test clusters 5000 invented texts (20 000-word vocabulary, 200 planted near-duplicates) in about
5 s on the laptop, using exact Jaccard plus a prefix filter (explained in `radar/nlp/dedup.py`).
The task said "MinHash only if it is slow on 5000 texts": it is not, so there is none. The first
version without the prefix filter was too slow (all 12.5 M pairs); the filter is exact, it only
skips pairs that cannot reach the threshold.

## D4. `duplicate_cluster_id` is added to an existing database automatically (2026-12-02)

`make_engine()` adds missing columns with `ALTER TABLE ... ADD COLUMN` (`radar/db.py`). Reason: the
student already has a `radar.db` from Phase 1, and `create_all()` does not add columns. No migration
tool for a one-table project.

## D5. How the split treats sources (2026-12-02)

The brief says "split by duplicate cluster and source". Gluing every source together breaks as
soon as one source is huge (one job site = most LEGITIMATE posts = one giant group = no
validation set). Decision: a source is used for grouping only if it holds <= 30% of the real
messages (`MAX_SOURCE_SHARE` in `radar/models/split.py`); duplicate clusters are ALWAYS respected.
Per-language and per-source results are reported in Phase 7 anyway.
Synthetic posts: train only; a synthetic post that is a duplicate of a real val/test post is
dropped (`excluded`) so that paraphrases of test posts never train the model.
Group assignment is per label (stratified) with a fixed seed (42).

## D6. TF-IDF / training details (2026-12-02)

* Texts are prepared like in dedup (`prepare()`): placeholders reduced to their kind. Otherwise the
  model could memorise one account's hash instead of the wording.
* Hyper-parameters (C, char n-gram range) are chosen on VALIDATION macro-F1, ties go to the simpler
  setting. Probabilities are calibrated (sigmoid, 3-fold on train). The UNCERTAIN threshold is the
  value in 0.40..0.95 with the best validation macro-F1 among those that still answer >= 80% of posts
  (`min_coverage`). The test set is used once, at the end.
* Real runs use only human-adjudicated `final_label`; the source `label` is trusted for synthetic rows only.
* Smoke test (`experiments/smoke_*.yaml`) treats the 20 invented demo posts as "real" only so that
  val/test are not empty. Its result file says `"data_kind": "synthetic_smoke_test"` and is written to
  `data/processed/smoke_results/` (git-ignored). Those numbers are not quoted anywhere.
* Results files hold aggregates and message ids only, never texts.

## D7. Rules model (A) (2026-12-02)

Six groups with weights (card handover 3.0, transfers 2.0, messenger 1.5, unrealistic pay 1.5,
no employer 1.0, urgency 1.0), SUSPICIOUS at score >= 3.0, plus one negative group (warnings about
scams, -2.5) added because a first sanity run showed "не передавайте карту" scored as recruitment.
Patterns were written from the plan (section 7) and checked on the invented demo set only (a
sanity test, not a measurement). Rules may be edited later only from TRAIN/VAL errors, never test.

## D8. Vacancy collector: NOT written (2026-12-02)

Checked 2026-12-02 (curl + search):

| Source | Finding |
|---|---|
| hh.kz API | Anonymous request to `https://api.hh.kz/vacancies` returns **403 forbidden**. HeadHunter's official API ([dev.hh.ru](https://dev.hh.ru/)) needs a registered application and token. |
| hh.kz terms | [Условия использования Сайтов](https://hh.kz/terms) exist; I could not read from them (in this session) whether collecting vacancies for a school research project is allowed, nor the API's own agreement. |
| hh.kz robots.txt | [robots.txt](https://hh.kz/robots.txt) is served; its rules for `*` were not fully read, and it does not replace the terms. |
| enbek.kz API | No official API or open-data page found. |
| enbek.kz robots.txt | [robots.txt](https://enbek.kz/robots.txt) for `*` disallows `/*/search/*` and `/*/вакансии/*` (the vacancy pages). Scraping them would break it. |

Conclusion: "explicitly allowed" is not established for either source, so **no collector is written**.
(Telegram collector: also not written, no supervisor approval.)

What the student must clarify (before Dec 13):
1. hh.kz: register an application at dev.hh.ru and read the API agreement; ask hh.kz support (or the
   supervisor does) whether non-commercial research use of vacancy texts is allowed, and whether
   texts may be stored in a dataset.
2. enbek.kz: ask the operator (Центр развития трудовых ресурсов) for open data or written
   permission; check whether the vacancies are on data.egov.kz as open data.
3. Fallback that needs no permission: copy a small number of public vacancies by hand into
   `data/raw/TEMPLATE_news.csv` (`source_type=job_site`, URL of each vacancy); the validator and the
   anonymizer already handle it. Realistically 300 by hand is a lot: decide with the supervisor.
