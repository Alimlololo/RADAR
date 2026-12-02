# Radar

Research prototype for **Infomatrix 2027** (Computer Science / AI): detecting money-mule ("дроппер")
recruitment posts in Russian / Kazakh Telegram texts with machine learning, and studying how such
posts are linked through shared contacts with graph analysis.

> **Status: Phase 2 of 8 (data collection + labelling, baselines).** The tools work; the real
> dataset is still being collected and annotated. No metrics on real data exist yet, so none are
> reported.
>
> All integrations with state systems (eGov, АФМ, «Кибернадзор») described in the project plan are
> **SIMULATED** design proposals. Radar is not connected to, approved by, or used by any authority.

## What works now

```
hand-collected CSV ─┐
hh.kz API (token) ──┴→ Anonymizer (in memory) → language ID → SQLite → GET /messages
                                                                 │
             Label Studio (2 annotators + 1 adjudicator) ←── export ┘
                     └── import → annotator_1/2, final_label → Cohen's kappa, gate
                                                            → rules + TF-IDF baselines (100+ labels)
```

- **Anonymizer** — handles, bots, t.me links, URLs, emails, phones, bank cards and other long numbers
  are replaced with salted-hash placeholders (`<HANDLE_6567121f>`, `<PHONE_f9155ba2>`, …) *before*
  anything is written to disk, also when they are disguised (`@ ivan`, digits as words).
- **CSV importer + validator** — template `data/raw/TEMPLATE_news.csv`
  (`text, source_url, date, source_type, language`).
- **hh.kz loader** — official HeadHunter API only, needs an application token (see below).
- **Label Studio** — labelling config for the 3 classes, export of anonymized tasks, import of the
  answers back into SQLite.
- **Annotation statistics** — Cohen's kappa, % agreement, class and language distribution.
- **Baselines** — A: keyword rules, B: TF-IDF + logistic regression (`python -m radar.train`).
- **API** — `GET /health`, `GET /messages` (paginated, filterable), structured errors.

## Setup (Windows, macOS, Linux)

Requires **Python 3.12** (pinned in `pyproject.toml`; PyTorch for Phase 3 and Label Studio need it,
and Label Studio did not install on 3.14). Check with `python --version`.
Windows: install 3.12 from python.org, then use `py -3.12` instead of `python` in the first line.
macOS: `brew install python@3.12`, then use `python3.12`.

```bash
python -m venv .venv            # Windows: py -3.12 -m venv .venv   macOS: python3.12 -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1      macOS/Linux:  source .venv/bin/activate
pip install -e ".[dev]"

# Create .env with a secret salt (never commit it)
copy .env.example .env          # macOS/Linux: cp .env.example .env
python -c "import secrets; print(secrets.token_hex(32))"   # paste the result as RADAR_SALT in .env
```

## Run

```bash
# Demo: import the 20 synthetic posts (anonymized on the way in) and start the API
python -m radar.ingest.csv_importer data/synthetic/demo_posts.csv --dataset-version demo-v1
uvicorn radar.api.app:app --reload
#    http://127.0.0.1:8000/docs            (interactive API docs)
#    http://127.0.0.1:8000/messages?language=kk&page_size=5

# Try the anonymizer / the rules model on any text
python -m radar.ingest.anonymizer "Пиши @ivan_work, тел 8 701 123 45 67"
python -m radar.models.rules "Нужна карта для переводов, 10% твои, только Telegram"

# Tests and linter
pytest -q
ruff check .
```

## Phase 2 workflow (real data)

```bash
# 1. Hand-collected posts (news quotes, МВД/АФМ warnings, vacancies): fill a copy of
#    data/raw/TEMPLATE_news.csv, check it, import it, delete the raw CSV.
python -m radar.ingest.validate_collection data/raw/news_batch1.csv
python -m radar.ingest.csv_importer data/raw/news_batch1.csv --source-type news --dataset-version real-v1

# 2. hh.kz vacancies (official API; needs HH_APP_TOKEN and HH_USER_AGENT in .env, see below)
python -m radar.ingest.hh_loader --text "подработка" --max 300 --dataset-version real-v1

# 3. Label Studio: export → annotate → export from Label Studio → import back
python -m radar.ingest.labelstudio_export --only-unlabelled --real-only --out data/processed/labelstudio_tasks.json
python -m radar.ingest.labelstudio_import data/labelstudio/export/A.json data/labelstudio/export/B.json data/labelstudio/export/adj.json --adjudicator <id>

# 4. Agreement and the go/no-go gate (Dec 13)
python -m radar.annotation_stats       # Cohen's kappa, % agreement -> data/processed/annotation_stats.json
python -m radar.gate                   # >= 300 SUSPICIOUS and >= 300 LEGITIMATE?

# 5. Baselines (refuse to run with fewer than 100 real posts that have a final label)
python -m radar.nlp.dedup              # near-duplicate clusters (also done by radar.train)
python -m radar.train --config experiments/rules_real.yaml
python -m radar.train --config experiments/tfidf_real.yaml
python -m radar.train --config experiments/length_real.yaml    # shortcut checks (D15)
python -m radar.train --config experiments/source_real.yaml
# Model C (XLM-R) needs the [ml] extra (several GB): pip install -e ".[ml]"
python -m radar.train --config experiments/xlmr_real.yaml       # MPS on Apple Silicon, else CPU
#    -> experiments/results/*.json
#    Code check on the invented demo posts (NOT a result): experiments/smoke_*.yaml
#    Slow test that trains XLM-R for one epoch on the demo posts: pytest -m slow
```

### hh.kz API token

Anonymous vacancy search on the HeadHunter API answers 403, so the loader needs a registered
application (details and what to check first: [docs/DECISIONS.md](docs/DECISIONS.md), D9):

1. Register an application at <https://dev.hh.ru> and read the API terms.
2. Get an application token and put it in `.env` as `HH_APP_TOKEN`.
3. Set `HH_USER_AGENT=AppName/1.0 (your contact email)` in `.env` (HeadHunter requires it).

### Label Studio (annotation)

Label Studio is installed in its **own** virtual environment, because its dependencies conflict with
ours. Data stays in `data/labelstudio/` (git-ignored); analytics are switched off.
Create it with **Python 3.12** too: on Python 3.14 (macOS, 2026-12-02) `pip` was still resolving
dependencies after 20 minutes and installed nothing.

```bash
python -m venv .venv-labelstudio   # Windows: py -3.12 -m venv ...   macOS: python3.12 -m venv ...
# Windows:
.venv-labelstudio\Scripts\pip install label-studio "sentry-sdk>=2.16,<3"
$env:LABEL_STUDIO_BASE_DATA_DIR = "data/labelstudio"; $env:COLLECT_ANALYTICS = "false"
.venv-labelstudio\Scripts\label-studio start --no-browser --port 8080
# macOS / Linux:
.venv-labelstudio/bin/pip install label-studio "sentry-sdk>=2.16,<3"
LABEL_STUDIO_BASE_DATA_DIR=data/labelstudio COLLECT_ANALYTICS=false \
  .venv-labelstudio/bin/label-studio start --no-browser --port 8080
```

`sentry-sdk` must stay below 3: with sentry-sdk 3.x, Label Studio 1.23 crashes on startup
(`Unknown option 'send_default_pii'`).

Then, at <http://localhost:8080>:

the step-by-step annotation session is in [docs/LABELING_GUIDE.md](docs/LABELING_GUIDE.md)
("Как провести сессию разметки").

Limitation of the free Community Edition (checked in the official docs, 2026-12-02): it has **no**
setting that hides annotators' answers from each other, no "annotations per task" (overlap) setting
and no annotator role; these exist only in Starter Cloud / Enterprise
([comparison](https://labelstud.io/guide/label_studio_compare)). Independence of the two
annotators therefore rests on the session rules in the guide, and the report must say so.

## Repository layout

```
radar/ingest/      anonymizer, de-masking, CSV importer + validator, hh.kz loader, Label Studio export/import
radar/nlp/         normalizer, language identification (ru / kk / mixed), near-duplicate clusters
radar/models/      rules (A), TF-IDF (B), grouped split, metrics
radar/train.py     train + evaluate from experiments/*.yaml -> results JSON
radar/annotation_stats.py, radar/gate.py   kappa / agreement, go-no-go gate
radar/api/         FastAPI app and response schemas
radar/db.py        SQLite table definitions
radar/config.py    settings from .env
annotation/        Label Studio labelling interface
experiments/       experiment configs (results/ is written by radar.train)
data/synthetic/    synthetic demo posts (committed; every identifier in them is invented)
data/processed/    database and exports (git-ignored)
data/raw/          real raw CSVs (git-ignored; delete after import)
tests/             pytest
docs/              LEARNING, DECISIONS, LABELING_GUIDE (later: RESEARCH, ETHICS, DEPLOYMENT, DEMO)
```

## Data and privacy

- Raw text is never stored; only anonymized text reaches SQLite. The hh.kz loader does not read the
  API's contact fields at all.
- The salt and the hh.kz token live only in `.env`. Without the salt, placeholders cannot be reversed.
- Keep a backup copy of the salt from `.env` outside the repository (e.g. a password manager): if it
  is lost, hashes and the links between posts in the graph break and cannot be restored.
- Annotators see only the anonymized text and its language, not its source.
- The real dataset will never be published. Only aggregate statistics and the synthetic demo set are.
- The demo CSV is **synthetic**: handles such as `@demo_easy_money01`, phones `+7 700 000 00 0x`,
  the test card `4000 0000 0000 0002`, and `example.com` / `example.org` are invented placeholders.
