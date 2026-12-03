# Python Coding Practice Workspace

A local-first Python coding practice workspace built with **Streamlit**, **Monaco Editor**, **Jedi**, **SQLite**, and **uv**, extended with configurable **OpenAI & Groq** LLM support for on-demand problem specifications, hidden test cases, automated local judging, and static complexity analysis.

## Major Capabilities

- **Question Groups & Paginated Sidebar**: Organize coding questions into custom groups with dynamic 1-based numbering and independent per-group pagination (`5 / 10 / 15 / 20 / All`).
- **Bulk Coding Question Importer**: Import multiple questions locally from **Pasted Text**, text-based **PDF** (`pypdf`), or **DOCX** (`python-docx`, preserving Word numbered lists), with paginated preview/editing and atomic SQLite import (**zero LLM calls during import**).
- **On-Demand AI Problem Details & Hidden Test Cases**: Opening an ungenerated question triggers **exactly one** structured LLM request to generate the problem description, input/output format, examples, constraints, execution format (`function` or `stdin_stdout`), entry point, and hidden test cases. Reopening loads from SQLite with zero extra API calls.
- **Multiple Independent Code Cells & Focus Mode**: Practice multiple approaches per question (e.g., brute-force vs. optimized), each with its own content-sized Monaco Editor, Jedi-powered Python autocomplete/signature help/hover, normal **Run / Stop** execution, and **Maximize** focus view.
- **Submission Cell & Automated Local Judge**: Designate one cell per question as the **Submission** cell and run hidden test cases via **Submit / Run Tests** (while keeping normal **Run** available on every cell for print-debugging). Hidden inputs and expected outputs are never shown in the UI or judge history.
- **On-Demand Time & Space Complexity Analysis**: Click **Analyze Complexity** on **any** code cell (experimental or submission) to compare approaches. Results are cached by `(question_id, cell_id, code_hash, provider, model, prompt_version)`, automatically marked outdated when code or model changes, and preserve historical analyses.
- **Contextual AI Prompt Generator**: Generate copy-ready Markdown prompts (`Debug`, `Optimize`, `Understand`) from any cell's live code and latest execution output without making an LLM API call.
- **Configurable LLM Providers & Models**: Switch between **OpenAI** (`gpt-6-luna`, `gpt-4o-mini`, `gpt-4o`, `gpt-4.1-mini`, `gpt-4.1`) and **Groq** (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `llama-3.3-70b-versatile`), use live `/models` discovery, or enter custom provider-validated model IDs directly in the sidebar.

---

## Project Structure

```text
├── app.py                                   # Streamlit entry point & workspace controller
├── components/
│   ├── code_editor.py                       # Custom Monaco Editor wrapper & Jedi server bootstrap
│   ├── monaco_frontend/index.html           # Monaco 0.52.2 iframe frontend with Jedi IntelliSense
│   ├── llm_settings.py                      # Sidebar LLM provider/model settings UI
│   ├── problem_panel.py                     # Structured problem details & generation lifecycle UI
│   ├── judge_panel.py                       # Automated judge results & submission history UI
│   ├── complexity_panel.py                  # On-demand complexity analysis & cache/stale UI
│   ├── import_workspace.py                  # 4-step local Bulk Question Importer UI
│   └── prompt_dialog.py                     # Local AI Prompt Generator modal
├── services/
│   ├── llm/
│   │   ├── base_provider.py                 # Provider abstraction, schema validation, secret redaction
│   │   ├── model_registry.py                # Configurable OpenAI/Groq model registry & validation
│   │   ├── openai_provider.py               # OpenAI Chat Completions Structured Outputs adapter
│   │   ├── groq_provider.py                 # Groq adapter (json_schema + json_object fallback)
│   │   └── provider_factory.py              # Provider factory & optional /models discovery
│   ├── question_service.py                  # Groups, questions, cells, app_state & pagination
│   ├── execution_service.py                 # Normal local Python subprocess runner
│   ├── completion_service.py                # Local authenticated Jedi HTTP sidecar
│   ├── test_case_service.py                 # Separated storage for visible details, hidden tests & submission cells
│   ├── problem_generation_service.py        # On-demand structured problem generation & validation
│   ├── judge_service.py                     # Isolated per-case automated judge engine
│   ├── complexity_analysis_service.py       # On-demand static complexity analysis & caching
│   ├── prompt_service.py                    # Local prompt template assembly
│   ├── document_extraction_service.py       # Local PDF, DOCX, and text extraction
│   ├── question_parser_service.py           # Deterministic multi-pass question parser
│   └── question_import_service.py           # Atomic bulk import & preview pagination
├── database/
│   ├── db.py                                # SQLite session manager & PRAGMA user_version migrations (v0 → v4)
│   └── schema.sql                           # Full schema definition
├── templates/                               # debug.txt, optimize.txt, understand.txt
├── tests/                                   # Unit & integration test suite (mocked LLM calls)
├── pyproject.toml
└── README.md
```

---

## Installation & Environment Setup

Make sure [uv](https://docs.astral.sh/uv/) and **Python 3.12+** are installed.

1. **Install dependencies:**
   ```bash
   uv sync
   ```

2. **Configure API keys locally** (via shell environment variables or a gitignored local `.env` file in the project root):
   ```env
   OPENAI_API_KEY=sk-...
   GROQ_API_KEY=gsk_...

   # Optional defaults (can also be changed anytime in the sidebar LLM Settings UI)
   LLM_PROVIDER=groq
   LLM_MODEL=openai/gpt-oss-20b
   ```
   - API keys are **never** stored in SQLite, **never** displayed in the UI, and **never** logged in error messages.
   - Optional environment overrides: `CODING_TRACKER_DB_PATH` (custom SQLite path), `LLM_OPENAI_MODELS` / `LLM_GROQ_MODELS` (comma-separated extra model IDs).

3. **Run the application:**
   ```bash
   uv run streamlit run app.py
   ```

---

## Typical Workflow

1. **Configure Provider & Model**: Open **LLM Settings** in the sidebar to choose **OpenAI** or **Groq**, pick a supported model (or click **Refresh Models** / enter a custom model ID), and verify that your API key is detected. Selections persist across restarts in SQLite `app_state`.
2. **Import or Add Questions**: Use **Import Questions** (Paste Text / PDF / DOCX) or **Add Question**. Bulk importing makes **zero** LLM API calls.
3. **On-Demand Problem Generation**: Opening a question that has not been generated yet triggers **one** background LLM request (`NOT_GENERATED → GENERATING → GENERATED` or `FAILED`). Generated details and hidden test cases are validated locally and saved atomically; reopening loads from SQLite with zero API calls. Original imported descriptions are always preserved.
4. **Practice with Multiple Code Cells**: Add cells (`+ Add Code Cell`) for different approaches. Click **Run** on any cell for normal Python execution and print-debugging.
5. **Designate Submission Cell & Judge**: Click **Set Submission** on your final-solution cell (in normal or maximized view), then click **Submit / Run Tests** to evaluate it against persisted hidden test cases (zero LLM calls).
6. **Analyze Complexity**: Click **Analyze Complexity** on any cell (experimental or submission) to get an AI-assisted static Big-O time and space complexity breakdown. Editing code or switching models automatically flags old analyses as outdated; click **Analyze Again** to force a fresh analysis while preserving prior history.

---

## Database & Migrations

- All workspace data is stored locally in SQLite (`data/coding_practice.db`) with `PRAGMA foreign_keys = ON` and WAL journal mode.
- Schema upgrades are handled automatically and idempotently via `PRAGMA user_version` in [database/db.py](file:///d:/coding-tracker/database/db.py) (currently **v4**):
  - `v0 → v1`: `problem_details` and `problem_test_cases` (hidden cases stored separately from visible details)
  - `v1 → v2`: `question_submission_cells` (one submission cell per question, `ON DELETE CASCADE`)
  - `v2 → v3`: `judge_executions` (safe submission summaries & per-case metadata, never hidden I/O)
  - `v3 → v4`: `complexity_analyses` (cached & historical static complexity analyses)
- Existing databases upgrade safely on startup without dropping or modifying existing tables or records.

---

## Running Tests

All automated tests use mocked LLM providers and temporary SQLite databases—**no real API calls are made and no API credits are consumed**.

```bash
# Run the complete unit & integration test suite
uv run python -m unittest discover -s tests

# Run the end-to-end integration test specifically
uv run python -m unittest tests/test_end_to_end_integration.py -v
```

---

## Known Limitations & Security Considerations

- **Not a Full OS Security Sandbox**: Both normal execution and the automated judge run user Python code in local subprocesses (`subprocess.Popen`) with per-case process isolation, configurable timeouts (`1–300s`), process-tree termination (`taskkill /F /T` on Windows, `os.killpg` on POSIX), 1 MB output caps, and stripped API-key environment variables. However, **this is not an OS-level filesystem or network sandbox**—executed Python code still runs with the local OS user's permissions. Do not expose this application to untrusted users without container/VM sandboxing.
- **Local Hidden Test Storage**: Hidden test inputs and expected outputs are strictly excluded from the UI, error messages, logs, and judge history, but because SQLite is stored locally on disk (`data/coding_practice.db`), hidden test cases are **not** cryptographically protected against direct local database inspection.
- **Complexity Analysis Accuracy**: Time and space complexity analysis is an **AI-assisted static estimate** with explicit assumptions and caveats—it is **not** a formal mathematical proof and does not run empirical runtime benchmarks.
- **Monaco Editor CDN**: The custom Monaco Editor frontend loads Monaco `0.52.2` from `cdn.jsdelivr.net`, so browser internet access is required to load the editor assets.
- **Single-User Local Architecture**: Workspace navigation state (`app_state`) and the in-memory `ExecutionManager` are designed for single-user local usage.
