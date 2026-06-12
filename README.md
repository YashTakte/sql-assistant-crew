# SQL Assistant Crew

Ask questions about your data in plain English, and a small team of AI agents
writes the SQL for you. They generate the query, optimize it, and run a safety
and compliance check, but nothing touches your database until you approve it.

Runs completely free on your own machine with [Ollama](https://ollama.com), or
switch one line in a config file to use the OpenAI API. Built with CrewAI,
Streamlit, and SQLite.

![Main interface](docs/screenshot_home.png)

---

## What it does

You type a question like "show me the top 5 products by revenue." A small crew
of AI agents turns it into SQL, optimizes it, and checks it for safety and
privacy. You review and approve the query before it runs, so you are always in
control, and the whole thing can run locally for free.

## Main features

- **Plain English to SQL.** Ask in everyday language, get a working query.
- **You stay in control.** A human checkpoint lets you approve, retry, or cancel
  before anything runs.
- **Optimized queries.** The reviewer agent improves queries using CTEs
  (`WITH ...`) and window functions (`ROW_NUMBER`, `RANK`, running totals) where
  they make the query clearer or faster.
- **Free and local, or paid API.** Defaults to Ollama (no cost, no API key).
  Switch to OpenAI by editing one setting.
- **Smart schema retrieval (RAG).** Only the tables relevant to your question
  are sent to the model, so it works even on large databases.
- **Automatic join resolution.** The app reads the database's foreign keys and
  works out the exact path to connect tables, then hands that to the model. It
  doesn't rely on the model to guess how tables relate.
- **Query validation with auto-correction.** Each generated query is dry-run
  checked against the database first. If it has an error, the exact message is
  fed back to the model for one correction pass before you ever see it.
- **Safety guard.** A non-AI check blocks anything that isn't a read-only query,
  so your data can never be changed or deleted.
- **Privacy and compliance check.** An agent flags queries that expose personal
  information before they run.
- **Cost and token tracking.** Shows tokens used (and dollars, on paid models).
- **Query caching.** Asking the same question again reuses the earlier answer
  instantly, with no repeat model call.
- **Audit log.** Every attempt is recorded to a file for traceability.
- **Bring your own data.** Load a CSV or Excel file and query it right away.

---

## How it works

Your question flows through a pipeline. Each step has one job, and the human
checkpoint sits in the middle so you approve the query before it ever runs.

```
Your question
     |
     v
Schema retrieval (RAG)      finds the relevant tables
     |
     v
Join resolution             works out how to connect them (from foreign keys)
     |
     v
Generator agent             writes the SQL using the given tables and joins
     |
     v
Validation                  dry-run check; one auto-correction if it errors
     |
     v
You review it               continue, try again, or cancel
     |
     v
Reviewer agent              optimizes with CTEs and window functions
     |
     v
Compliance agent            checks for private data and policy issues
     |
     v
Safety guard                read-only check, blocks anything risky
     |
     v
Runs on the database        read-only, returns your rows
     |
     v
Results, cost, and audit log
```

The schema retrieval and join resolution steps are deterministic: they read the
database's real structure and foreign keys, so the model is told which tables to
use and exactly how to join them rather than having to figure it out. The
validation step dry-runs the query and, if it fails, feeds the database's error
back for a single correction pass. The three agents are kept as separate steps
on purpose, so the app can pause at the checkpoint and wait for your go-ahead.

![Generated SQL](docs/generated_sql.png)

---

## Meet the agents

The "crew" is three AI agents, each with one clear job. They are defined in
`config/agents.yaml` (their role and personality) and `config/tasks.yaml` (the
exact instructions they follow). Keeping them separate is what makes the system
reliable: each agent does one thing well, and you can read or tweak its
instructions without touching the others.

**1. The Generator (a Senior Data Analyst).**
Turns your plain-English question into a first SQL query. It is asked to reason
before writing: first work out which tables and columns are relevant and whether
the answer is stored directly or has to be computed (for example, a money total
that is a sum of one column times another), then write the query. It is given
the relevant tables and the exact join links, so it connects tables correctly
instead of guessing.

**2. The Reviewer (a SQL Code Reviewer).**
Takes the generated query and improves it for correctness, performance, and
readability. This is the agent that reaches for CTEs (`WITH ...`) and window
functions (`ROW_NUMBER`, `RANK`, running totals) when they make the query
cleaner or faster, and trims unnecessary parts. If the query is already good, it
leaves it alone.

**3. The Compliance Officer (a Data Privacy and Governance role).**
Checks the reviewed query for privacy and policy problems, such as exposing
personal information like names or emails. It returns a clear yes/no verdict plus
a short report. If it flags an issue, the query is not run.

Around these three agents sit deterministic (non-AI) safeguards: schema
retrieval and join resolution prepare clean input for the Generator, query
validation catches mistakes, and a final safety guard makes sure only read-only
queries ever reach your database. The agents do the thinking; the deterministic
parts make it dependable.

---

## Project structure

```
sql-assistant-crew/
├── app.py                  Web app (main entry point)
├── main.py                 Command-line version
├── init_db.py              Creates the small built-in sample database
├── sample_dataset.py       Creates a larger sample database to explore
├── load_my_data.py         Loads your own CSV or Excel into the database
├── build_index.py          Builds the schema search index for RAG
├── crew_setup.py           Sets up the AI model, agents, and tasks
├── config/
│   ├── settings.py         Reads configuration from the .env file
│   ├── agents.yaml         The three agents: their roles and goals
│   └── tasks.yaml          What each agent is asked to do
├── utils/
│   ├── db_simulator.py     Database setup, schema reading, safe execution
│   ├── schema_rag.py       Schema retrieval (RAG) using ChromaDB
│   ├── schema_graph.py     Works out join paths from foreign keys
│   ├── sql_validator.py    Dry-run checks a query before it runs
│   ├── sql_extractor.py    Pulls clean SQL out of the model's reasoning
│   ├── query_cache.py      Reuses answers for repeated questions
│   ├── sql_guard.py        Blocks any query that isn't read-only
│   ├── helper.py           Token counting and cost calculation
│   └── audit.py            Writes the audit log
├── data/                   Database and index live here (created locally)
├── logs/                   Audit log lives here (created locally)
├── .env.example            Configuration template
└── requirements.txt        Python dependencies
```

---

## Getting started

### 1. Install the dependencies

```bash
python -m venv .venv
# Windows:        .venv\Scripts\Activate.ps1
# macOS / Linux:  source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Set up your configuration

```bash
# Windows:        copy .env.example .env
# macOS / Linux:  cp .env.example .env
```

The defaults are ready for free local mode, so you don't need to change
anything to begin.

### 3. Pull the local models (free mode)

```bash
ollama pull qwen2.5-coder:14b     # writes the SQL (use :7b if low on memory)
ollama pull nomic-embed-text      # powers schema retrieval
```

### 4. Create the database and run

```bash
python init_db.py            # creates the small sample database
python build_index.py        # builds the schema search index
streamlit run app.py         # opens the app in your browser
```

Your browser opens at `http://localhost:8501`. Try: "show me the top 5 products
by total revenue."

<!-- SCREENSHOT: the results table after a query runs -->
<!-- SCREENSHOT: the compliance check and final results view -->

---

## Choosing your AI model

Everything is controlled by the `.env` file.

### Local and free (default)

Uses Ollama on your own machine. No API key, no cost.

```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen2.5-coder:14b
OLLAMA_BASE_URL=http://localhost:11434
```

> Note on cost: "free" means no API bill. The model runs on your own computer,
> so you are using your own memory, processor, and electricity. Responses are
> slower than a paid API, especially without a GPU, but it costs nothing.

### OpenAI (paid API)

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-your-key-here
OPENAI_MODEL=gpt-4o-mini
```

If you go this route, set a spending limit on your OpenAI account first, and
never share your `.env` file publicly.

---

## Using your own data

The built-in database is just for trying things out. To use your own data, load
a CSV or Excel file:

```bash
# Tip: set DB_PATH=data/my_data.sqlite in your .env so you don't
# overwrite the sample database.

python load_my_data.py path/to/your_file.csv
python build_index.py
streamlit run app.py
```

A CSV becomes one table; an Excel file becomes one table per sheet. The column
names come from your file's header row. That is all the app needs. The schema
(the list of tables and columns) is read automatically, so you never write it by
hand.

---

## Try the larger sample dataset

Want something richer than the basic sample to explore? There's a bigger
online-store dataset with ten tables and a few hundred rows, which is great for
trying out optimized queries.

```bash
# point at the demo store database
# (set DB_PATH=data/store_demo.sqlite in your .env first)

python sample_dataset.py     # builds the larger store database
python build_index.py
streamlit run app.py
```

Questions worth trying on it:

- Top 5 products by total revenue
- Rank customers by how much they have spent
- Monthly revenue running total for 2024
- Which category brings in the most revenue
- Average order value by country

These are the kinds of questions where the reviewer agent reaches for CTEs and
window functions to produce a cleaner, faster query.

---

## A note on query quality

This project can run entirely on local models, which are free but less powerful
than the big paid ones. The app is designed to get good results from them
without hardcoding anything about your specific data:

- The generator is asked to reason first (work out which columns are relevant
  and whether a value is stored or must be computed) and then write the SQL.
  Thinking before writing stops the model from giving up on questions whose
  answer has to be computed, like a total that is a sum of one column times
  another.
- It reads the database's real foreign keys and works out join paths itself, so
  the model is told how to connect tables rather than guessing.
- It dry-runs each query and automatically retries once with the error message
  if something is wrong, so small mistakes get fixed before you see them.

None of this is tied to a particular dataset. Drop in any database and the same
logic applies. The larger `qwen2.5-coder:14b` model is still recommended over
the `:7b` for multi-step questions.

If you change a question's wording but want a fresh answer to an old question,
use the "Clear query cache" button in the sidebar.

---

## Tips and troubleshooting

- **"command not found"** usually means your virtual environment isn't active.
  Re-run the activate command from step 1.
- **Ollama connection errors** mean the Ollama service isn't running. It usually
  starts automatically; if not, run `ollama serve` in a separate terminal.
- **Slow responses** are normal on machines without a GPU. Try the `:7b` model.
- **Want a clean slate?** Delete the files in `data/` (the `.sqlite` database,
  the `chroma` folder, and `query_cache.json`) and redo the setup steps.
