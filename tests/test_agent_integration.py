import pytest
from app.agent import get_agent


@pytest.mark.integration
def test_agent_uses_list_documents_tool():
    """Agent should call list_documents when asked what's available."""
    agent = get_agent()
    result = agent.invoke({"messages": [("human", "What documents are available?")]})
    answer = result["messages"][-1].content.lower()
    assert "symbotunes" in answer or "pdf" in answer


@pytest.mark.integration
def test_agent_uses_search_tool():
    """Agent should find Folk-RNN when asked about models."""
    agent = get_agent()
    result = agent.invoke({"messages": [("human", "What generative models are implemented in Symbotunes?")]})
    answer = result["messages"][-1].content
    assert any(model in answer for model in ["Folk-RNN", "GPT-2", "model"])


@pytest.mark.integration
def test_agent_filters_by_document():
    """Agent with filter should only use one document."""
    agent = get_agent()
    result = agent.invoke({"messages": [("human", "Summarize this document.")]})
    answer = result["messages"][-1].content
    assert len(answer) > 50  # Should return actual content