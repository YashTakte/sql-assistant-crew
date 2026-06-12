"""
Command-line entry point.

A lightweight way to exercise the crew without the Streamlit UI - handy for
quick testing or running in environments without a browser. Includes the same
safety gate and compliance verdict as the app.

Usage:
    python main.py "Show me the top 5 products by total revenue"
"""

import sys

import sqlparse

from config.settings import settings
from crew_setup import sql_generator_crew, sql_reviewer_crew, sql_compliance_crew
from utils.db_simulator import get_structured_schema, run_query
from utils.schema_rag import SchemaRetriever
from utils.sql_guard import is_safe_select
from utils.sql_validator import validate_sql
from utils.sql_extractor import extract_sql
from utils.helper import Usage, usage_from_crew_output
from utils.audit import log_event
from utils.query_cache import get_cached_sql, set_cached_sql


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python main.py "your natural language request"')
        sys.exit(1)

    user_prompt = sys.argv[1]

    # Retrieve only relevant tables (RAG) or fall back to the full schema.
    if settings.rag_enabled:
        retriever = SchemaRetriever(settings.db_path)
        retriever.build_index()  # no-op if already current
        db_schema = retriever.retrieve_schema(user_prompt)
    else:
        db_schema = get_structured_schema(settings.db_path)

    usage = Usage()

    print(f"\nBackend: {settings.llm_provider} - model {settings.active_model}\n")

    # Stage 1: generate (cache first, then LLM on a miss), with one retry if
    # the SQL fails a dry-run validation.
    cached = get_cached_sql(user_prompt, db_schema, settings.active_model)
    if cached is not None:
        generated_sql = cached
        print("-- Generated SQL (reused from cache, no LLM call) --")
    else:
        gen = sql_generator_crew.kickoff(
            inputs={"user_input": user_prompt, "db_schema": db_schema}
        )
        generated_sql = extract_sql(gen.pydantic.sqlquery)
        usage.add(usage_from_crew_output(gen, settings.active_model))

        # Validate; if invalid, retry once with the error fed back.
        valid, error = validate_sql(generated_sql, settings.db_path)
        if not valid and not generated_sql.strip().startswith("--"):
            print(f"(first attempt failed validation: {error}; retrying)")
            retry_prompt = (
                f"{user_prompt}\n\nYour previous SQL failed with this error:\n"
                f"{error}\nFix the query so it is valid against the schema."
            )
            gen = sql_generator_crew.kickoff(
                inputs={"user_input": retry_prompt, "db_schema": db_schema}
            )
            generated_sql = extract_sql(gen.pydantic.sqlquery)
            usage.add(usage_from_crew_output(gen, settings.active_model))
            valid, error = validate_sql(generated_sql, settings.db_path)

        if valid:
            set_cached_sql(user_prompt, db_schema, settings.active_model, generated_sql)
        print("-- Generated SQL --")
    print(sqlparse.format(generated_sql, reindent=True, keyword_case="upper"), "\n")

    # Stage 2: review
    review = sql_reviewer_crew.kickoff(
        inputs={"sql_query": generated_sql, "db_schema": db_schema}
    )
    reviewed_sql = review.pydantic.reviewed_sqlquery
    usage.add(usage_from_crew_output(review, settings.active_model))
    print("-- Reviewed SQL --")
    print(sqlparse.format(reviewed_sql, reindent=True, keyword_case="upper"), "\n")

    # Stage 3: compliance
    comp = sql_compliance_crew.kickoff(inputs={"reviewed_sqlquery": reviewed_sql})
    usage.add(usage_from_crew_output(comp, settings.active_model))
    print("-- Compliance --")
    print(f"Verdict: {'Compliant' if comp.pydantic.is_compliant else 'Issues found'}")
    print(comp.pydantic.report, "\n")

    # Final gate + execution
    safe, reason = is_safe_select(reviewed_sql)
    executed = False
    error_msg = None

    if comp.pydantic.is_compliant and safe:
        try:
            df = run_query(reviewed_sql, settings.db_path)
            executed = True
            print("-- Result --")
            print(df.to_string(index=False) if not df.empty else "(no rows)")
        except Exception as e:
            error_msg = str(e)
            print(f"Execution failed: {e}")
    else:
        error_msg = "Blocked by compliance." if not comp.pydantic.is_compliant \
            else f"Blocked by safety guard: {reason}"
        print(error_msg)

    # Cost / usage summary
    if settings.is_local:
        print(f"\n{usage.total_tokens:,} tokens used (local - $0.00)")
    else:
        print(f"\n{usage.total_tokens:,} tokens · ${usage.cost_usd:.6f}")

    log_event({
        "prompt": user_prompt,
        "generated_sql": generated_sql,
        "reviewed_sql": reviewed_sql,
        "is_compliant": comp.pydantic.is_compliant,
        "passed_safety_guard": safe,
        "executed": executed,
        "error": error_msg,
        "model": settings.active_model,
        "total_tokens": usage.total_tokens,
        "cost_usd": round(usage.cost_usd, 6),
    })


if __name__ == "__main__":
    main()
