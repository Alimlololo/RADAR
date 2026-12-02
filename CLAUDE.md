# CLAUDE.md — working rules for Radar

This file is the project brief (from `RADAR_PROMPT.md`, given by the student on 2026-12-01).
Read it before every phase.

## Working rules (short version)

1. The student must be able to explain every line at the defense → simple, readable code, no enterprise patterns.
2. Real data beats features. Never fabricate metrics, data, findings, references, partnerships.
   No dead buttons. No hardcoded results that should be computed.
3. All external integrations (eGov, АФМ, «Кибернадзор») are **mock adapters**, labelled `SIMULATED`
   in UI, API and docs. Never imply Radar is connected to or approved by any authority.
4. Privacy at ingest: anonymize before anything touches disk. Salt only in `.env`; keep a backup
   of it outside the repo (losing it breaks all hashes and graph links). No raw text stored.
   No deanonymization feature. The real dataset is never published.
5. Synthetic data: `is_synthetic=true`, train split only, never validation/test.
6. Work phase by phase (section 14). After each phase: `pytest`, `ruff check .`, verify features
   actually work, update docs (LEARNING.md entry), list done / remaining.
7. Platform: macOS, Python 3.12 (Homebrew `python@3.12`), project venv `.venv`, Label Studio in its
   own venv `.venv-labelstudio`. No `make` → every command must also work as a plain
   `python -m ...` / `npm ...` command.

## Commands

```
source .venv/bin/activate
pytest -q
ruff check .
python -m radar.ingest.csv_importer data/synthetic/demo_posts.csv
uvicorn radar.api.app:app --reload

# Label Studio (annotation), always with BOTH variables:
LABEL_STUDIO_BASE_DATA_DIR=data/labelstudio COLLECT_ANALYTICS=false .venv-labelstudio/bin/label-studio start --no-browser --port 8080
```

Warning: `label-studio --version`, and any start without these two variables, starts a server that
writes its data to `~/Library/Application Support/label-studio` (outside the project) with analytics on.

---

# Full brief

## 1. Context and role

Senior engineer + ML researcher helping a high-school student build a research project for
**Infomatrix 2027** (Computer Science / AI). Deadline **2027-01-31**. Student works alone, part-time, on a laptop.

## 2. Research question

Can a multilingual classifier identify money-mule ("дроппер") recruitment posts in Russian/Kazakh text
better than a rule-based baseline, and can graph analysis of shared references between those posts
reveal how recruitment networks are structured?

- H1: fine-tuned multilingual transformer beats keyword rules and TF-IDF on the suspicious class
  (macro-F1, suspicious-class F1), especially on paraphrased posts.
- H2: suspicious posts form a small number of connected clusters linked by shared references
  (bots, handles, links) rather than many isolated posts.

Report whatever the data shows, including rejection.

## 3. Data

Labels: `SUSPICIOUS_RECRUITMENT`, `LEGITIMATE_JOB`, `OTHER`.

| Source | Gives | How |
|---|---|---|
| Recruitment messages quoted in KZ news, МВД, АФМ, Fingramota warnings | SUSPICIOUS | manual, each with source URL and date |
| hh.kz, enbek.kz vacancies | LEGITIMATE_JOB | official API where available; respect ToS / robots.txt |
| Public Telegram channels/chats about part-time work | all classes + graph | read-only collector, **only after supervisor approves the protocol** |
| Paraphrases / synthetic | train only | `is_synthetic=true`, never in val/test |

Privacy at ingest: handles, bots, phones, cards, links, emails → salted-hash placeholders
(`<HANDLE_…>`, `<BOT_…>`, `<PHONE_…>`, `<CARD_…>`, `<LINK_…>`). Same entity → same hash.
Salt only in `.env`. No raw text stored, no private messages, no closed chats, no interaction with accounts.
Public ≠ automatically lawful. Real dataset never published; only aggregates + synthetic demo set.

Go/no-go gate **2026-12-13**: ≥300 real SUSPICIOUS and ≥300 real LEGITIMATE → full plan; otherwise the graph
becomes a secondary exploratory result and the main contribution is classifier + dataset + linguistic analysis.

Record schema: `id, text_anonymized, language (ru/kk/mixed), label, source_type (news/job_site/telegram_public/synthetic),
source_id (pseudonymous), source_url_hash, timestamp, is_synthetic, annotator_1, annotator_2, final_label, dataset_version`.
(+ `citizen_report` source type and `is_simulated` for the eGov mock.)

Annotation: Label Studio (local). Two independent annotators, third adjudicates. `docs/LABELING_GUIDE.md`
with class definitions + 3 examples each. Cohen's kappa, % agreement, class and language distribution.

## 4. Stack

Python 3.12, FastAPI, Pydantic, SQLite via SQLAlchemy (no Postgres/Redis/workers).
pandas, scikit-learn, PyTorch, Transformers (`xlm-roberta-base`), NetworkX (+Louvain), SHAP/token attribution.
Next.js + TypeScript + Tailwind, Cytoscape.js, Recharts. pytest, ruff, optional docker-compose.
Offline on a laptop (CPU / MPS). No paid APIs.

## 5. Pipeline

Public posts (collector/importer) + Citizen reports (eGov mock inbound) → Anonymizer → Normalizer →
Deduplicator → Classifier → Entity extraction → Graph builder → Analyst review → Outbound connector.
Each stage = one plain Python module, callable from CLI and tests. Frontend has no ML/graph logic.

## 5a. Deployment model: state as operator (simulated)

Citizen (eGov Mobile, simulated) forwards a suspicious private message via "Сообщить о вербовке" →
Radar classifies + links in graph → АФМ analyst console reviews (confirm/reject) →
«Кибернадзор» blocking request (simulated). Radar never blocks anything itself.
In a real deployment collector, salt, raw data, findings live on operator infrastructure. Only code is open.
Design proposal, not an existing integration.

`radar/connectors/`: abstract interface + `EgovReportInbound` (anonymizes at ingest, `source_type=citizen_report`,
`is_simulated=true`) + `CybernadzorOutbound` (JSON + human summary into local outbox folder; sends nothing).
Demo data only, tested, swappable.

## 6. Preprocessing

NFC, Kazakh letters preserved (ә ғ қ ң ө ұ ү һ і), Latin/Cyrillic look-alike normalization, emoji kept as tokens,
language ID ru/kk/mixed, exact + near-duplicate detection (MinHash or char-shingle Jaccard).
Near-duplicates never split across train/test — split by duplicate cluster and source. Tests for ru, kk, mixed.

## 7. Models

A. Rules (4–6 indicator groups: payment for "transfers", card/account handover, "only Telegram/WhatsApp",
unrealistic pay, no employer, urgency). B. TF-IDF (word + char n-grams) + LogReg, class weights, small grid,
calibrated. C. XLM-RoBERTa-base fine-tune, early stopping, fixed seeds, checkpoints.
Grouped splits (+ temporal holdout if possible). Test = real only. Threshold on validation. `UNCERTAIN` below threshold.
Metrics: P, R, per-class F1, macro-F1, confusion matrix, PR curve, FPR on legitimate jobs, latency; ru vs kk separately
(with n; small kk = indicative); bootstrap 95% CI for F1. Error analysis: 20 misclassified with reasons.
`python -m radar.train --config experiments/<name>.yaml` → results JSON. Target suspicious F1 ≥ 0.85 (target, not promise).

## 8. Graph

Nodes: post, source, handle, bot, link. Observed edges: post→handle/bot/link, post→source.
Inferred: post↔post near-duplicate (with similarity). Every edge: type, observed/inferred, weight, evidence post id, timestamp.
Metrics: components, degree, PageRank, betweenness, Louvain, density, weekly snapshots (appear/grow/migrate).
Wording: "structurally central", "cluster", "potential risk indicator". Never "criminal", "organizer", "confirmed network".

## 9. Web UI

Role switcher: Researcher / Аналитик АФМ (simulated) / Гражданин eGov (simulated); simulated roles show `SIMULATED` banner.
0 Citizen report form (shows only "Обращение принято"). 1 Detection Lab (A/B/C side by side, highlights, latency, 5 safe presets).
2 Network (Cytoscape, size=PageRank, color=community, filters, week slider, node side panel).
3 Analyst console (queue, scores, highlights, cluster; confirm/reject/uncertain + note; bundle → «Кибернадзор» preview →
"Сформировать запрос" to outbox; audit log). 4 Research (comparison, confusion, PR, F1 by language, dataset, agreement,
errors; export JSON/CSV; each chart labelled with dataset version and real/synthetic).
Design: bg `#08090B`, surface `#111316`, border `#24272D`, text `#E9EAEC`, secondary `#858992`, accent `#4DD9BE`,
amber warnings, red only for risk. Inter + JetBrains Mono. No gradients/glows/glassmorphism/emojis/fake terminals/decorative charts.
Respect reduced motion.

## 10. API

`GET /health` · `POST /classify` · `GET /messages` · `GET /graph?week=` · `GET /graph/nodes/{id}` · `GET /experiments` ·
`GET /dataset/stats` · `POST /sim/egov/reports` · `GET /review/queue` · `POST /review/{id}` · `POST /sim/cybernadzor/requests` ·
`GET /audit`. `/sim/*` tagged SIMULATED in OpenAPI. Pydantic validation, structured errors. No real auth (demo device; docs say so).

## 11. Demo mode

`make demo` (and a plain-Python equivalent) from a frozen snapshot, offline. 3-minute story: citizen report (SIMULATED) →
Detection Lab → Network → analyst confirms → outbox (SIMULATED) → Research. Reset button. `docs/DEMO.md`.

## 12. Repository

```
radar/ ingest/ nlp/ models/ graph/ connectors/ review/ api/
web/  experiments/  data/{synthetic (committed), processed (ignored)}  tests/
docs/ (RESEARCH, ETHICS, DEPLOYMENT, LABELING_GUIDE, DEMO, LEARNING) + README.md
```

## 13. Docs (only these)

README, RESEARCH (only measured numbers), ETHICS, DEPLOYMENT (all integrations simulated), LABELING_GUIDE, DEMO,
LEARNING (after each phase: plain-language explanations + 10 likely judge questions).

## 14. Plan

| Dates | Phase | Done when |
|---|---|---|
| Dec 1–7 | 1 Skeleton: repo, SQLite schema, importer, anonymizer + tests, Label Studio | CSV of 20 posts → anonymized → `GET /messages` |
| Dec 8–13 | 2 Data collection + labelling, rules + TF-IDF | Go/no-go gate, first real metrics |
| Dec 14–24 | 3 Transformer, explanations, experiment configs | 3 models on the same real test set |
| Dec 25–Jan 4 | 4 Graph build, metrics, communities, weekly snapshots | metrics from real data saved as JSON |
| Jan 5–15 | 5 Web UI: Detection Lab, Network, Research | pages work against API, no placeholders |
| Jan 16–21 | 6 Connectors + roles | citizen → classifier → graph → analyst → outbox, tested, SIMULATED |
| Jan 22–25 | 7 Error analysis + docs | every number traces to an experiment file |
| Jan 26–30 | 8 Demo mode, rehearsal | `make demo` offline from clean clone |

## 15. Definition of done

Offline from documented commands; real labelled dataset with agreement; 3 models on real test, reproducible;
graph from anonymized real relationships with weekly snapshots; working pages with real numbers;
simulated flow end to end labelled SIMULATED; connectors behind an interface; no raw identifiers on disk or in repo;
student can explain every module.
