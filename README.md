# Radar

Research prototype for **Infomatrix 2027** (Computer Science / AI): detecting money-mule ("дроппер")
recruitment posts in Russian / Kazakh Telegram texts with machine learning, and studying how such
posts are linked through shared contacts with graph analysis.

> **Status: Phase 1 of 8 (skeleton).** Ingest, anonymization, SQLite storage and a read-only API work.
> Models, graph and web UI come in later phases. No metrics exist yet, so none are reported.
>
> All integrations with state systems (eGov, АФМ, «Кибернадзор») described in the project plan are
> **SIMULATED** design proposals. Radar is not connected to, approved by, or used by any authority.

## What works now

```
CSV of posts ─→ Anonymizer (in memory) ─→ language ID ─→ SQLite ─→ GET /messages
                                                         └─→ Label Studio tasks (JSON)
```

- **Anonymizer** — handles, bots, t.me links, URLs, emails, phones, bank cards and other long numbers
  are replaced with salted-hash placeholders (`<HANDLE_6567121f>`, `<PHONE_f9155ba2>`, …) *before*
  anything is written to disk. The same entity always gets the same placeholder, so links between
  posts survive.
- **CSV importer** — validates rows, pseudonymizes source names, skips exact duplicates,
  all-or-nothing on errors.
- **API** — `GET /health`, `GET /messages` (paginated, filterable), structured errors.
- **Label Studio** — labelling config + export of anonymized tasks.

## Setup (Windows, macOS, Linux)

Requires Python 3.11.

```bash
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1      macOS/Linux:  source .venv/bin/activate
pip install -e ".[dev]"

# Create .env with a secret salt (never commit it)
copy .env.example .env          # macOS/Linux: cp .env.example .env
python -c "import secrets; print(secrets.token_hex(32))"   # paste the result as RADAR_SALT in .env
```

## Run

```bash
# 1. Import the 20 synthetic demo posts (anonymized on the way in)
python -m radar.ingest.csv_importer data/synthetic/demo_posts.csv --dataset-version demo-v1

# 2. Start the API
uvicorn radar.api.app:app --reload
#    http://127.0.0.1:8000/health
#    http://127.0.0.1:8000/messages?language=kk&page_size=5
#    http://127.0.0.1:8000/docs            (interactive API docs)

# 3. Try the anonymizer on any text
python -m radar.ingest.anonymizer "Пиши @ivan_work, тел 8 701 123 45 67"

# 4. Tests and linter
pytest -q
ruff check .
```

### Label Studio (annotation)

Label Studio is installed in its **own** virtual environment, because its dependencies conflict with
ours.

```bash
python -m venv .venv-labelstudio
.venv-labelstudio\Scripts\pip install label-studio "sentry-sdk>=2.16,<3"

# Windows PowerShell
$env:LABEL_STUDIO_BASE_DATA_DIR = "data/labelstudio"   # annotations stay inside the project
$env:COLLECT_ANALYTICS = "false"                       # no usage analytics sent to Label Studio
.venv-labelstudio\Scripts\label-studio start --no-browser --port 8080
# open http://localhost:8080 and create a local account (stored only in data/labelstudio)
```

`sentry-sdk` must stay below 3: with sentry-sdk 3.x, Label Studio 1.23 crashes on startup
(`Unknown option 'send_default_pii'`).

Then: create a project → *Labeling Interface → Code* → paste [annotation/label_config.xml](annotation/label_config.xml)
→ *Import* the file produced by:

```bash
python -m radar.ingest.labelstudio_export --out data/processed/labelstudio_tasks.json
```

Label Studio data stays in `data/labelstudio/` (git-ignored).

## Repository layout

```
radar/ingest/      anonymizer, CSV importer, Label Studio export
radar/nlp/         language identification (ru / kk / mixed)
radar/api/         FastAPI app and response schemas
radar/db.py        SQLite table definitions
radar/config.py    settings from .env
annotation/        Label Studio labelling interface
data/synthetic/    synthetic demo posts (committed; every identifier in them is invented)
data/processed/    database and exports (git-ignored)
data/raw/          real raw CSVs, if ever needed (git-ignored; delete after import)
tests/             pytest
docs/              LEARNING.md (later: RESEARCH, ETHICS, DEPLOYMENT, LABELING_GUIDE, DEMO)
```

## Data and privacy

- Raw text is never stored; only anonymized text reaches SQLite.
- The salt lives only in `.env`. Without it, placeholders cannot be reversed.
- The real dataset will never be published. Only aggregate statistics and the synthetic demo set are.
- The demo CSV is **synthetic**: handles such as `@demo_easy_money01`, phones `+7 700 000 00 0x`,
  the test card `4000 0000 0000 0002`, and `example.com` / `example.org` are invented placeholders.
