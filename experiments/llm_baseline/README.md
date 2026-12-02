# External LLM baseline: "GPT-6.2" (decision D14)

**Status: provenance recorded, not evaluated.** There is no human-labelled test set yet, so there
are no GPT metrics. Nothing in this folder is a result.

## Files

| File | What it is | In git |
|---|---|---|
| `Radar_AI_labels.csv` | one label per `radar_id` (+ the model's comment), 21 rows | yes (no post texts) |
| `Radar_AI_annotations.json` | the same answers in Label Studio export format, **with the anonymized post texts** | no (`.gitignore`) |

Both files are stored exactly as received (CSV and JSON agree on all 21 labels).
They are **never** imported into `annotator_1`, `annotator_2` or `final_label`:
`labelstudio_import` must not be run on the JSON. Radar reads only the CSV, and only through
`python -m radar.train --config experiments/llm_gpt62_real.yaml`, which writes nothing to the database.

## Provenance (what is known and what is not)

| | |
|---|---|
| Received | 2026-12-02, from a friend of the student |
| Model | "GPT-6.2": this is what the file says (`annotator_type: AI`, `model_version: GPT-6.2`). Not verified. Kept as written. |
| Input | the 21 news quotes of `news-quotes-v1` (`radar_id` 21-41 in the student's local database), anonymized text + language, no source |
| Prompt | **NOT RECORDED.** Unknown which instructions, class definitions or examples the model got. |
| Settings | unknown (temperature, date of the run, interface or API) |
| Ids | `radar_id` values of the student's local database. If the database is rebuilt, the ids change and this file no longer matches. |

Until the prompt is known, the run is **not reproducible** and must be reported as such.

## How a valid GPT result will be produced (methodology)

1. Write the prompt down first, in `experiments/llm_baseline/prompt.md`: the three class
   definitions from `docs/LABELING_GUIDE.md`, the instruction "answer with one label", no examples
   from the test set. Record the model name, date, interface/API and temperature (0 if possible).
2. Run it on **the same test set** as the other models: the test split produced by
   `radar.train` with `seed: 42` and the same split fractions (rules_real / tfidf_real /
   llm_gpt62_real all use them). Zero-shot: the LLM sees no training data.
3. Save the answers as `radar_id,label` CSV and set `predictions` / `prompt_file` in
   `experiments/llm_gpt62_real.yaml`.
4. `python -m radar.train --config experiments/llm_gpt62_real.yaml`. Metrics (precision, recall,
   per-class F1, macro-F1, confusion matrix, by language, bootstrap CI) come from the same
   `radar/models/metrics.py` as for the other models. The result JSON says
   `external_model.complete`: compare GPT with the other models only when it is `true`
   (a test post without a prediction counts as UNCERTAIN, it is never filled in).
5. No PR curve and no latency for GPT: it gives labels, not probabilities, and its time is not
   measured inside Radar. The result file leaves these out instead of showing fake values.

Open question for the supervisor (before step 2 on Telegram data): sending posts to an external
service. Only anonymized text would leave the laptop, but this contradicts "offline, no paid APIs"
in the brief, so it needs an explicit decision.

## Error analysis of the 21 received answers (qualitative, not a metric)

The 21 posts are quotes that media and government sites present as recruitment, so the
**source-assigned label** of all 21 is "suspicious". GPT agreed on 17 and disagreed on 4.
This is agreement between two unverified labels, not accuracy: no human has labelled these posts.

| radar_id | GPT label | What the text alone says | Context lost |
|---|---|---|---|
| 24 | LEGITIMATE_JOB | asks to open a card in a specific bank "for salary" | the article lists it as a recruiter's excuse for getting a card opened |
| 27 | LEGITIMATE_JOB | a job title (online cashier) + daily pay | АРРФР quotes it as a typical dropper offer |
| 35 | LEGITIMATE_JOB | the Kazakh version of 27 (same press release) | same as 27 |
| 41 | OTHER | a reassurance that everything is legal; no offer at all | in the article it is a phrase recruiters add to calm people |

Observations:
* All four are **short and context-dependent**: the suspicious part is in the situation (who says
  it, to whom, what comes next), not in the words. GPT's comments say exactly this ("no duties",
  "no handover of a card mentioned").
* By the rule of `docs/LABELING_GUIDE.md` ("decide by the text, not by where it comes from"),
  41 is arguably OTHER and 24/27/35 are borderline. GPT's disagreement is a property of the
  **quotes**, not necessarily an error of the model.
* 27 and 35 (ru / kk of the same text) got the same label: on this pair the model was
  consistent across languages. One pair proves nothing more than that.

## Source leakage: source-assigned vs semantic labels

* **Source label ≠ meaning.** On this set 4 of 21 source-assigned labels are disputable when only
  the text is read. Therefore source labels must not be used as test truth; the test set is
  labelled by people only (already the rule: `load_rows` uses `final_label` for real posts).
* **Separable by source.** Every news quote is short (27-132 characters, mean 54); vacancies from
  job sites are usually much longer and formatted. A model trained on "news = suspicious,
  job site = legitimate" can learn length and style instead of meaning.
* Checks to run when job-site data exists (not run yet, no data):
  1. length-only and source-type-only baselines: if they score close to TF-IDF, the dataset is
     separable by source;
  2. cross-source test: suspicious posts from Telegram, not news, in the test set;
  3. top TF-IDF features: look for source artefacts (quotes, punctuation, words like "вакансия").

## Research dashboard

Not built yet (Phase 5, `web/` is empty). When it is: show `llm_gpt62_real.json` next to the other
results with the labels "external model", "labels only (no PR curve)", the attribution and
`prompt_file`; hide it from the comparison table while `external_model.complete` is false.
