import os

import pytest

os.environ["LLM_OFFLINE"] = "1"

from finagent.graph import ResearchService  # noqa: E402
from finagent.llm import LLMClient  # noqa: E402


@pytest.fixture(scope="session")
def service() -> ResearchService:
    return ResearchService(llm=LLMClient(offline=True))
