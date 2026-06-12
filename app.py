"""
Streamlit UI for the SQL Assistant Crew.

Flow:
  1. User types a request in natural language.
  2. Generator agent produces a SQL query  -> shown to the user.
  3. HUMAN CHECKPOINT: user picks Confirm / Try Again / Abort.
  4. On Confirm: reviewer optimizes, compliance agent judges.
  5. If compliant AND the SQL passes the SELECT-only guard, it runs.
  6. Results, token usage / cost, and an audit entry are recorded.
"""

import pandas as pd
import sqlparse
import streamlit as st

from config.settings import settings
from crew_setup import (
    sql_generator_crew,
    sql_reviewer_crew,
    sql_compliance_crew,
)
from utils.db_simulator import get_structured_schema, run_query
from utils.schema_rag import SchemaRetriever
from utils.sql_guard import is_safe_select
from utils.sql_validator import validate_sql
from utils.sql_extractor import extract_sql
from utils.helper import Usage, usage_from_crew_output
from utils.audit import log_event
from utils.query_cache import get_cached_sql, set_cached_sql, clear_cache

DB_PATH = settings.db_path


# --------------------------------------------------------------
# Schema loading (cached so we don't hit the DB on every rerun)
# --------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_schema() -> str:
    return get_structured_schema(DB_PATH)


@st.cache_resource(show_spinner=False)
def get_retriever() -> SchemaRetriever:
    """One retriever per session; builds the index on first use if needed."""
    retriever = SchemaRetriever(DB_PATH)
    if settings.rag_enabled:
        retriever.build_index()  # no-op if already current
    return retriever


def schema_for(question: str) -> str:
    """
    Return the schema context for a request: retrieved subset when RAG is on,
    otherwise the full schema.
    """
    if settings.rag_enabled:
        return get_retriever().retrieve_schema(question)
    return load_schema()


def cost_caption(usage: Usage) -> str:
    """Format a usage line. Local models show tokens; APIs show dollars too."""
    if settings.is_local:
        return (f"Used {usage.total_tokens:,} tokens so far "
                f"(running locally, so it's free)")
    return (f"Used {usage.total_tokens:,} tokens so far, "
            f"costing about ${usage.cost_usd:.6f}")


# --------------------------------------------------------------
# Session state initialization
# --------------------------------------------------------------
_DEFAULTS = {
    "generated_sql": None,
    "awaiting_confirmation": False,
    "reviewed_sql": None,
    "compliance_report": None,
    "is_compliant": False,
    "query_result": None,       # holds a DataFrame
    "regenerate_sql": False,
    "usage": Usage(),           # running token/cost total
    "last_prompt": "",
    "used_schema": "",          # schema context used for the current query
    "cache_hit": False,         # whether the last generation came from cache
    "validation_error": "",     # dry-run error if the SQL didn't validate
}
for _key, _val in _DEFAULTS.items():
    if _key not in st.session_state:
        st.session_state[_key] = _val


# --------------------------------------------------------------
# Header
# --------------------------------------------------------------
st.title("SQL Assistant Crew")

st.markdown(
    """
Ask questions about your data in plain English, and a small team of AI agents
will write the SQL for you. They generate the query, review it, and run a
safety and compliance check, but nothing touches your database until you give
the go-ahead. You stay in control the whole way through.
    """
)

# Show which backend is active so it's never a mystery.
if settings.is_local:
    st.caption(f"Backend: Ollama, model `{settings.ollama_model}` (free and local)")
else:
    st.caption(f"Backend: OpenAI, model `{settings.openai_model}`")


# Sidebar: cache controls. The cache reuses SQL for repeated questions so the
# LLM isn't called twice for the same request.
with st.sidebar:
    st.header("Settings")
    st.caption(
        "Asking the same question twice reuses the SQL from the first time, "
        "so the model isn't called again for a request it has already answered."
    )
    if st.button("Clear query cache"):
        removed = clear_cache()
        st.success(f"Done. Cleared {removed} saved queries.")


# Schema viewer + refresh
if st.button("Refresh schema"):
    load_schema.clear()
    get_retriever.clear()
    st.success("Schema refreshed from the database.")

with st.expander("Show full database schema"):
    st.code(load_schema())
    if settings.rag_enabled:
        st.caption(
            f"Schema retrieval is on, so only the {settings.rag_top_k} most "
            "relevant tables are sent to the model for each question. The full "
            "schema is shown here just for your reference."
        )


# --------------------------------------------------------------
# Helper: run the generator crew and store its output
# --------------------------------------------------------------
def _kickoff_generator(user_prompt: str, db_schema: str, fix_hint: str = "") -> str:
    """Run the generator crew once and return the raw SQL.

    fix_hint, when provided, appends the database's error from a failed attempt
    so the model can correct it on a second pass.
    """
    prompt = user_prompt
    if fix_hint:
        prompt = (
            f"{user_prompt}\n\n"
            f"Your previous SQL failed to run with this database error:\n"
            f"{fix_hint}\n"
            f"Fix the query so it is valid against the schema."
        )
    gen_output = sql_generator_crew.kickoff(
        inputs={"user_input": prompt, "db_schema": db_schema}
    )
    st.session_state["usage"].add(
        usage_from_crew_output(gen_output, settings.active_model)
    )
    # The model may reason before the SQL; pull out just the query.
    return extract_sql(gen_output.pydantic.sqlquery)


def generate_sql(user_prompt: str, use_cache: bool = True) -> None:
    """Generate SQL for a question, validating it and retrying once on error.

    Flow: check cache -> generate -> dry-run validate -> if invalid, feed the
    error back for one correction pass. Only valid SQL is cached. 'Try Again'
    bypasses the cache by passing use_cache=False.
    """
    # Retrieve the relevant tables plus their join paths (or the full schema).
    db_schema = schema_for(user_prompt)
    model = settings.active_model

    # 1. Try the cache first (unless explicitly bypassed).
    cached = get_cached_sql(user_prompt, db_schema, model) if use_cache else None
    if cached is not None:
        raw_sql = cached
        st.session_state["cache_hit"] = True
    else:
        st.session_state["cache_hit"] = False

        # First attempt.
        raw_sql = _kickoff_generator(user_prompt, db_schema)

        # 2. Validate with a dry run. If it fails, retry once with the error.
        valid, error = validate_sql(raw_sql, DB_PATH)
        if not valid and not raw_sql.strip().startswith("--"):
            raw_sql = _kickoff_generator(user_prompt, db_schema, fix_hint=error)
            valid, error = validate_sql(raw_sql, DB_PATH)

        # 3. Only cache SQL that actually validates, so we never serve a known
        #    broken query back on a repeat question.
        if valid:
            set_cached_sql(user_prompt, db_schema, model, raw_sql)
        st.session_state["validation_error"] = "" if valid else error

    st.session_state["generated_sql"] = raw_sql
    st.session_state["awaiting_confirmation"] = True
    st.session_state["reviewed_sql"] = None
    st.session_state["compliance_report"] = None
    st.session_state["query_result"] = None
    st.session_state["last_prompt"] = user_prompt
    # Remember the schema used, so the reviewer sees the same context.
    st.session_state["used_schema"] = db_schema


# --------------------------------------------------------------
# Input + generation
# --------------------------------------------------------------
user_prompt = st.text_input(
    "What would you like to know?",
    placeholder="For example: show me the top 5 products by total revenue",
)

# Auto-regenerate when "Try again" was clicked on the previous run.
# 'Try again' means the user wasn't happy, so bypass the cache and force a
# fresh LLM generation rather than handing back the same cached SQL.
if st.session_state.get("regenerate_sql"):
    st.session_state["regenerate_sql"] = False
    if user_prompt.strip():
        try:
            generate_sql(user_prompt, use_cache=False)
        except Exception as e:
            st.error(f"Something went wrong while writing the SQL: {e}")
    else:
        st.warning("Please type a question first.")

if st.button("Generate SQL", type="primary"):
    if user_prompt.strip():
        try:
            generate_sql(user_prompt)
        except Exception as e:
            st.error(f"Something went wrong while writing the SQL: {e}")
    else:
        st.warning("Please type a question first.")


# --------------------------------------------------------------
# Stage 1 result + HUMAN CHECKPOINT
# --------------------------------------------------------------
if st.session_state["awaiting_confirmation"] and st.session_state["generated_sql"]:
    st.subheader("Here's the SQL I wrote")
    formatted = sqlparse.format(
        st.session_state["generated_sql"], reindent=True, keyword_case="upper"
    )
    st.code(formatted, language="sql")
    if st.session_state.get("cache_hit"):
        st.success("Reused from an earlier answer, so this step was instant and free.")
    if st.session_state.get("validation_error"):
        st.warning(
            "Heads up: this query didn't pass a quick validity check "
            f"({st.session_state['validation_error']}). You can try again for a "
            "fresh attempt, or review it carefully before continuing."
        )
    st.info(cost_caption(st.session_state["usage"]))

    col1, col2, col3 = st.columns(3)

    # --- Confirm: run review -> compliance -> (maybe) execute ----------
    with col1:
        if st.button("Looks good, continue"):
            try:
                # Stage 2: review
                review_output = sql_reviewer_crew.kickoff(
                    inputs={
                        "sql_query": st.session_state["generated_sql"],
                        "db_schema": st.session_state.get("used_schema", load_schema()),
                    }
                )
                reviewed_sql = review_output.pydantic.reviewed_sqlquery
                st.session_state["reviewed_sql"] = reviewed_sql
                st.session_state["usage"].add(
                    usage_from_crew_output(review_output, settings.active_model)
                )

                # Stage 3: compliance (returns a real boolean verdict)
                compliance_output = sql_compliance_crew.kickoff(
                    inputs={"reviewed_sqlquery": reviewed_sql}
                )
                report = compliance_output.pydantic.report
                is_compliant = compliance_output.pydantic.is_compliant
                st.session_state["compliance_report"] = report
                st.session_state["is_compliant"] = is_compliant
                st.session_state["usage"].add(
                    usage_from_crew_output(compliance_output, settings.active_model)
                )

                # Final gate: must be compliant AND pass the deterministic
                # SELECT-only guard before we touch the database.
                safe, guard_reason = is_safe_select(reviewed_sql)
                executed = False
                error_msg = None

                if is_compliant and safe:
                    try:
                        df = run_query(reviewed_sql, DB_PATH)
                        st.session_state["query_result"] = df
                        executed = True
                    except Exception as exec_err:
                        error_msg = str(exec_err)
                        st.session_state["query_result"] = None
                else:
                    st.session_state["query_result"] = None
                    if not is_compliant:
                        error_msg = "Blocked by the compliance check."
                    elif not safe:
                        error_msg = f"Blocked by the safety guard: {guard_reason}"

                # Write the audit trail entry for this attempt.
                log_event({
                    "prompt": st.session_state["last_prompt"],
                    "generated_sql": st.session_state["generated_sql"],
                    "reviewed_sql": reviewed_sql,
                    "is_compliant": is_compliant,
                    "passed_safety_guard": safe,
                    "executed": executed,
                    "error": error_msg,
                    "model": settings.active_model,
                    "total_tokens": st.session_state["usage"].total_tokens,
                    "cost_usd": round(st.session_state["usage"].cost_usd, 6),
                })

                st.session_state["awaiting_confirmation"] = False
                st.rerun()
            except Exception as e:
                st.error(f"Something went wrong during the review: {e}")

    # --- Try again: discard and regenerate -----------------------------
    with col2:
        if st.button("Try again"):
            st.session_state["generated_sql"] = None
            st.session_state["awaiting_confirmation"] = False
            st.session_state["regenerate_sql"] = True
            st.rerun()

    # --- Cancel: reset everything --------------------------------------
    with col3:
        if st.button("Cancel"):
            st.session_state.clear()
            st.rerun()


# --------------------------------------------------------------
# Final results view (after the checkpoint)
# --------------------------------------------------------------
elif st.session_state["reviewed_sql"]:
    st.subheader("The reviewed and optimized SQL")
    formatted = sqlparse.format(
        st.session_state["reviewed_sql"], reindent=True, keyword_case="upper"
    )
    st.code(formatted, language="sql")

    st.subheader("Safety and compliance check")
    if st.session_state["is_compliant"]:
        st.success("All clear. This query is safe to run.")
    else:
        st.error("This query was flagged, so it was not run.")
    st.markdown(st.session_state["compliance_report"])

    result = st.session_state["query_result"]
    if isinstance(result, pd.DataFrame):
        st.subheader("Your results")
        if result.empty:
            st.info("The query ran fine, but didn't match any rows.")
        else:
            st.dataframe(result, use_container_width=True)

    st.info(cost_caption(st.session_state["usage"]))

    if st.button("Ask another question"):
        st.session_state.clear()
        st.rerun()
