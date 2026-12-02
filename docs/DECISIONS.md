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

## D9. hh.kz loader: official API with an application token (2026-12-02, replaces D8 for hh.kz)

The student asked for an hh.kz loader "through the official API, if it is available". Re-checked
2026-12-02: `GET https://api.hh.ru/vacancies?host=hh.kz` without a token answers **403 forbidden**
(with no User-Agent: 400 `bad_user_agent`); dictionaries such as `GET /areas/40` still answer 200.
So the API exists, but vacancy search needs a registered application.

Decision: [radar/ingest/hh_loader.py](../radar/ingest/hh_loader.py) talks **only** to the documented
API, with `HH_APP_TOKEN` and `HH_USER_AGENT` from `.env`, and refuses to start without them. No
scraping of hh.kz pages. It has **not** been run against the real API (no token yet); it is tested
against a fake API (`tests/test_hh_loader.py`). Before the first real run the student must:
register an application at dev.hh.ru, read the API terms (is research use / storing vacancy texts
allowed?), and get supervisor approval, as for every source.

**Status (student's decision, 2026-12-02):** the code stays in the repository but has **not been run**.
It is run only after the API terms are checked and storing vacancy texts is allowed.

Details:
* Text = title + salary line + description without HTML. The salary line is kept because Telegram
  posts mention pay too; leaving it out would teach the model "no sum = legitimate" (a shortcut).
* The API's `contacts` field is never read. E-mails/phones inside the description are anonymized.
* Source = employer (pseudonym). Vacancies of one employer often share a template; as a source
  they are kept in one split (D5), so the model is not tested on a template it has seen.
* `label=LEGITIMATE_JOB` is the label *by origin*. `final_label` stays empty until two annotators
  label the post: a scam can also be published as a vacancy.
* All-or-nothing, like the CSV importer; re-running skips vacancies already in the database.
* Known risk for H1 (to report, not hide): hh.kz vacancies are long and well-formatted, recruitment
  posts are short. A model may partly learn "long, structured text = legitimate". The error
  analysis (Phase 7) must check this, e.g. F1 on legitimate posts of similar length, and
  `--text "подработка"` / `"курьер"` / `"без опыта"` searches bring vacancies closer to the topic.

enbek.kz: unchanged (D8): no API found, robots.txt forbids vacancy pages, so no loader.

## D10. Annotators do not see the source; small Phase 2 fixes (2026-12-02)

* Label Studio tasks no longer include `source_type` (and never included the origin label). The
  guide says "decide by the text, not by where it came from"; seeing `job_site` next to every hh.kz
  vacancy would push annotators towards LEGITIMATE_JOB and inflate agreement.
  `--real-only` leaves synthetic posts out of the export (nobody annotates them).
* Label Studio import: a task without answers is skipped. Before, exporting a half-done project
  reset `annotator_1/2/final_label` of those posts to empty.
* `python -m radar.train` refuses real runs with fewer than 100 real messages that have a
  `final_label` (`MIN_REAL_LABELLED`): the student asked for baselines "as soon as there are 100+".
  With 100 posts the test split has ~15, so the first numbers will have very wide confidence
  intervals; they are reported with their CI.

## D11. Project moved to Python 3.12 (2026-12-02, student's decision)

`pyproject.toml`: `requires-python = ">=3.12,<3.13"`, ruff `target-version = "py312"`. Why: on the
student's Mac only Python 3.14 was installed; Label Studio did not install on it (pip still resolving
after 20 minutes), and PyTorch (Phase 3) is safest on a version it has long supported. 3.12 was
installed with `brew install python@3.12`; `.venv` and `.venv-labelstudio` were re-created with it.
All 188 tests pass on 3.12; `pip install --dry-run torch transformers` resolves on 3.12 (nothing
installed yet). The Windows laptop needs Python 3.12 too (`py -3.12 -m venv .venv`).
To undo: change the two lines in `pyproject.toml` back and re-create `.venv`.

## D12. News quotes (2026-12-02)

**What was found.** 64 quotes of recruitment messages from Kazakhstan media and government sites
(13 sites, 23 articles), collected by hand into `data/raw/news_quotes.csv`:

| | ru | kk | total |
|---|---|---|---|
| full messages | 14 | 7 | 21 |
| fragments | 31 | 12 | 43 |

3 of the 7 Kazakh full messages are the Kazakh version of Russian АРРФР quotes on the same press
release (gov.kz, `?lang=kk`), i.e. translations, **not independent examples**. Fragments are 2-6
words long (38 of 43 have 2-4 words), i.e. phrases of the kind «доход без вложений»
(invented example; no quote from `data/raw` is copied into the public repository).

**Verification (2026-12-02, this Mac).** `python scripts/verify_quotes.py --all-urls --write`
re-downloaded every page and found 62 of 64 quotes on their primary page. The other 2 were found by
hand with `curl`, text identical: news_043 (kursiv.media sends gzip-compressed pages even when not
asked; `urllib` does not decompress them) and news_051 (fingramota.kz: Python cannot verify the
site's certificate chain, curl can). No quote text was changed, no row was deleted. Result:
64/64 `quote_verified=true`; the two hand checks are written in the `note` column.

Script fixes (approved by the student, same day): pages with `Content-Encoding: gzip` are
decompressed (news_043 is now found by the script too). fingramota.kz: the cause is the site, not
Python. Python (Homebrew 3.12) has its root certificates (`/opt/homebrew/etc/openssl@3/cert.pem`;
nur.kz verifies fine), but fingramota.kz sends an incomplete chain: its certificate is issued by
"GoGetSSL RSA DV SSL CA 2", which the server does not send (`openssl s_client`: "unable to verify
the first certificate"). Certificate checks are **not** switched off; the script reports
`fetch_status=ssl_error`. New column `verified_by` (`script` / `manual YYYY-MM-DD`): `--write`
never changes a row checked by hand, and a page that fails to load changes nothing; `false` is
written only when the page loaded and the quote is not on it. Re-run on 2026-12-02: 62 `script`,
2 `manual 2026-12-02`, 64/64 true.
The script checks that the words are on the page; it cannot tell whether they are the recruiter's
words or the journalist's (the student checks a random sample by hand).

**Dates.** Missing publication dates were taken only from the pages (`datePublished` /
`article:published_time` / the date shown on the article): 8 rows filled. news_060/061
(kaz.inform.kz, fragments) stay without a date: the site answered 403 on 2026-12-02.

**What is imported.** Only `news_quotes_full.csv` (full messages, verified, with a date): 21 posts,
`dataset_version=news-quotes-v1`, `source_type=news`, `label` and `final_label` empty (people label
them). Fragments are **not** posts: a 2-word phrase without context is not a message anyone
received. They may serve as vocabulary for the rules model (A), and only through the TRAIN split
(D7).

**What it means for the gate.** Estimate, not a measurement: open Kazakhstan media contain on the
order of tens of unique verbatim recruitment quotes, because outlets retell the same press releases
(FinGramota, Stopfake, АРРФР); in this collection 23 articles gave 21 full messages. 300 suspicious
posts cannot come from news.

**Raw CSVs are kept** in `data/raw/` (exception to "delete after import" in
`radar/ingest/csv_importer.py`): they hold only quotes already published by media and government
sites, with no personal identifiers, and with their URLs they are the provenance record for the
defense. They are still never committed (`data/raw/*` is git-ignored).

**Validator change.** One article often quotes 3-4 different messages, so `validate_collection`
no longer reports "same source_url"; a duplicate is only the pair (same URL + same normalized text).
The "same text" and "near-copy" checks are unchanged. Tests in `tests/test_validate_collection.py`.

## D13. Independent annotation: separate Label Studio projects (2026-12-02)

Label Studio Community has no setting that hides annotators' answers from each other and no
"annotations per task" setting (official comparison: https://labelstud.io/guide/label_studio_compare,
rows "Overlap configuration" and "Role-based access control": Community ❌). Decision (student):
**independence of annotation is ensured by separate projects, not by a Label Studio setting**:
"Radar v1 — A" and "Radar v1 — B" with identical tasks, one per annotator, and "Radar v1 — adj"
with only the disagreements, for the adjudicator.

Implementation (approved by the student, 2026-12-02):
* `labelstudio_import` takes several exports in one command (`A.json B.json adj.json`) and joins
  the answers by radar_id. Label Studio user ids are server-wide (checked in the installed 1.23
  schema: an annotation's `completed_by_id` points to the single `htx_user` table, not to a
  project), so annotator_1/annotator_2 are still the two smallest non-adjudicator user ids.
* The same user id in two exports (someone labelled another person's project) stops the import
  with the task's radar_id; an adjudicator export without A and B is refused.
* `labelstudio_export --only-disagreements` builds the adjudicator's tasks.
* Limitation to report: in Community every project is visible to every user, so "do not open the
  other project" is still a session rule; the import only catches answers given in the wrong project.

## D14. External LLM baseline "GPT-6.2" (2026-12-02)

The student received labels for the 21 news quotes made by an LLM (file says `GPT-6.2`).
Decision: keep them as a **fourth, external baseline**, never as annotation.

* Stored as received in `experiments/llm_baseline/` (CSV committed: ids + labels; JSON with
  anonymized texts git-ignored). Attribution kept as written; not verified.
* Never imported into `annotator_1` / `annotator_2` / `final_label`; the human annotation
  workflow (D13) is unchanged.
* `radar.train` got `model: llm`: it reads `radar_id,label` from a CSV and evaluates it on the
  same seed/split test set as rules and TF-IDF, with the same metrics. It trains nothing and writes
  nothing to the database. Missing predictions count as UNCERTAIN and are reported
  (`external_model.complete`); no PR curve and no latency (labels only). Tests in
  `tests/test_train.py`.
* No GPT metrics exist: there is no human-labelled test set (real run refuses below 100 labels).
  The prompt was not recorded, so the received run is not reproducible; a valid run needs the
  prompt written down first (method in `experiments/llm_baseline/README.md`).
* Qualitative analysis of the 4 disagreements (24, 27, 35, 41) and the source-leakage plan:
  `experiments/llm_baseline/README.md`.
* Open, needs the supervisor: sending (anonymized) posts to an external service contradicts
  "offline, no paid APIs" in the brief.


## D15. Shortcut baselines for source leakage: `model: length` and `model: source` (2026-12-02)

Our classes come from different places (suspicious: short news quotes; legitimate: long job-site
vacancies, D9/D12), so a model may learn the source instead of the meaning. Two deliberately
"stupid" models check this (`radar/models/shortcuts.py`):

* `length`: one threshold on the number of characters; each side predicts the most frequent TRAIN
  class on that side; the threshold is chosen on VALIDATION macro-F1 (ties -> smaller threshold).
* `source`: each `source_type` predicts its most frequent TRAIN class; an unseen source type gets
  the overall TRAIN majority. Ties between classes are broken alphabetically (deterministic).

Configs `experiments/length_real.yaml` and `experiments/source_real.yaml` use the same seed (42) and
split as `rules_real` / `tfidf_real`, so all models are measured on the same human-labelled test
set. Like every real run they refuse to start below 100 human labels; nothing has been measured.
Checked only on the invented demo set (smoke test; the demo set has one source type, `synthetic`,
so the source model gives one answer there by design).

How to read the result (decided now, before any data): if a shortcut model's macro-F1 is close to
TF-IDF's, i.e. their bootstrap 95% CIs overlap, the dataset is separable by source, and the TF-IDF
(and later transformer) score must be reported as possibly inflated by source, not as text
understanding. Then the cross-source test from `experiments/llm_baseline/README.md` becomes
necessary (suspicious posts from Telegram, not news, in the test set).
