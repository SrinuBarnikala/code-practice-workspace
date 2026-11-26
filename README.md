# Python Coding Practice Workspace

A minimal, local-first coding practice workspace built with **Streamlit**, **Monaco Editor**, **SQLite**, and **uv**.

## Features

- **Question Groups**: Organize Python coding questions into custom groups in the sidebar.
- **Question Management**: Add, edit, and delete questions with titles and descriptions.
- **Multiple Independent Code Cells**: Practice multiple approaches per question, each with its own Monaco Editor, Run button, output panel, and error panel.
- **Local Python Execution**: Runs Python code in an isolated local subprocess with stdout/stderr capture and a 10-second timeout.
- **Automatic Persistence**: Automatically saves groups, questions, code cells, code drafts, execution outputs/errors, last opened question, and last selected cell to SQLite (`data/coding_practice.db`).

## Project Structure

```text
├── app.py
├── database/
│   ├── db.py
│   └── schema.sql
├── components/
│   └── code_editor.py
├── services/
│   ├── question_service.py
│   └── execution_service.py
├── .gitignore
├── pyproject.toml
└── README.md
```

## Getting Started

Make sure [uv](https://docs.astral.sh/uv/) is installed.

1. **Install dependencies:**
   ```bash
   uv sync
   ```

2. **Run the application:**
   ```bash
   uv run streamlit run app.py
   ```

## Security Note

Code execution runs locally via Python's `subprocess` module for personal practice. Do not expose this application publicly without additional sandboxing.
