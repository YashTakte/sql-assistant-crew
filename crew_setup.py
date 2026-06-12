"""
CrewAI wiring.

Builds the LLM (local Ollama or OpenAI, chosen via .env), loads agent and task
definitions from YAML, attaches structured Pydantic outputs, and assembles
three single-agent crews: generate -> review -> compliance. Splitting into
three crews (rather than one sequential crew) lets the UI insert a
human-in-the-loop checkpoint between generation and review.
"""

import yaml
from crewai import Agent, Task, Crew, LLM
from pydantic import BaseModel, Field

from config.settings import settings


# --------------------------------------------------------------
# 1. LLM factory - the dual-mode switch
# --------------------------------------------------------------
def build_llm() -> LLM:
    """
    Construct a CrewAI LLM for the configured provider.

    CrewAI uses LiteLLM under the hood, so both providers share one interface;
    only the model string and connection differ. Ollama needs a base_url and an
    'ollama/' model prefix; OpenAI needs an api_key.
    """
    if settings.is_local:
        return LLM(
            model=f"ollama/{settings.ollama_model}",
            base_url=settings.ollama_base_url,
            temperature=settings.llm_temperature,
        )
    return LLM(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        temperature=settings.llm_temperature,
    )


# A single shared LLM instance used by all agents.
llm = build_llm()


# --------------------------------------------------------------
# 2. Load YAML configuration
# --------------------------------------------------------------
_CONFIG_FILES = {
    "agents": "config/agents.yaml",
    "tasks": "config/tasks.yaml",
}

_configs = {}
for _name, _path in _CONFIG_FILES.items():
    with open(_path, "r", encoding="utf-8") as _f:
        _configs[_name] = yaml.safe_load(_f)

agents_config = _configs["agents"]
tasks_config = _configs["tasks"]


# --------------------------------------------------------------
# 3. Structured outputs (Pydantic) - what each agent must return
# --------------------------------------------------------------
class SQLQuery(BaseModel):
    sqlquery: str = Field(..., description="The raw SQL query for the user input.")


class ReviewedSQLQuery(BaseModel):
    reviewed_sqlquery: str = Field(
        ..., description="The reviewed/optimized SQL query."
    )


class ComplianceReport(BaseModel):
    # Explicit boolean verdict - this is what makes the compliance gate reliable,
    # instead of substring-matching the word "compliant" in free text.
    is_compliant: bool = Field(
        ..., description="True only if the query is safe and policy-compliant."
    )
    report: str = Field(
        ..., description="Markdown report listing any issues, or stating it is compliant."
    )


# --------------------------------------------------------------
# 4. Agents - each gets the shared LLM injected
# --------------------------------------------------------------
query_generator_agent = Agent(config=agents_config["query_generator_agent"], llm=llm)
query_reviewer_agent = Agent(config=agents_config["query_reviewer_agent"], llm=llm)
compliance_checker_agent = Agent(config=agents_config["compliance_checker_agent"], llm=llm)


# --------------------------------------------------------------
# 5. Tasks - bound to agents and structured outputs
# --------------------------------------------------------------
query_task = Task(
    config=tasks_config["query_task"],
    agent=query_generator_agent,
    output_pydantic=SQLQuery,
)

review_task = Task(
    config=tasks_config["review_task"],
    agent=query_reviewer_agent,
    output_pydantic=ReviewedSQLQuery,
)

compliance_task = Task(
    config=tasks_config["compliance_task"],
    agent=compliance_checker_agent,
    context=[review_task],
    output_pydantic=ComplianceReport,
)


# --------------------------------------------------------------
# 6. Crews - one per stage so the UI can pause between them
# --------------------------------------------------------------
sql_generator_crew = Crew(
    agents=[query_generator_agent], tasks=[query_task], verbose=True
)
sql_reviewer_crew = Crew(
    agents=[query_reviewer_agent], tasks=[review_task], verbose=True
)
sql_compliance_crew = Crew(
    agents=[compliance_checker_agent], tasks=[compliance_task], verbose=True
)
