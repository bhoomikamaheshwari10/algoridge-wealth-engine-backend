
import pytest

from app.modules.module5_ai_explanations.agent.graph import (
    AgentWorkflowError,
    build_agent_graph,
    run_agent,
)
from app.modules.module5_ai_explanations.agent.tool_registry import (
    ToolRegistry,
)


class FakeLLM:
    def __init__(self):
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return "This explanation is grounded in the supplied data."


class FakeKnowledgeStore:
    def search(self, query, limit):
        return [
            {
                "text": "Diversification spreads exposure across assets.",
                "source": "finance_guide.pdf",
                "page": 4,
                "file_type": "pdf",
                "chunk_index": 0,
                "score": 0.92,
            }
        ]


@pytest.fixture
def dependencies():
    llm = FakeLLM()
    store = FakeKnowledgeStore()
    registry = ToolRegistry()

    return llm, store, registry


def test_graph_generates_explanation(dependencies):
    llm, store, registry = dependencies

    graph = build_agent_graph(
        llm_service=llm,
        knowledge_store=store,
        registry=registry,
    )

    result = graph.invoke({
        "question": "Explain diversification",
        "portfolio_context": None,
        "tool_requests": [],
    })

    assert result["answer"] == (
        "This explanation is grounded in the supplied data."
    )
    assert len(llm.calls) == 1


def test_graph_passes_retrieved_documents_to_llm(dependencies):
    llm, store, registry = dependencies

    graph = build_agent_graph(
        llm_service=llm,
        knowledge_store=store,
        registry=registry,
    )

    graph.invoke({
        "question": "Explain diversification",
        "portfolio_context": None,
        "tool_requests": [],
    })

    prompt = llm.calls[0]["user_prompt"]

    assert "finance_guide.pdf" in prompt
    assert "Diversification spreads exposure" in prompt


def test_graph_passes_portfolio_context_to_llm(dependencies):
    llm, store, registry = dependencies

    context = {
        "portfolio": {"portfolio_name": "Test Portfolio"},
        "latest_snapshot": {"total_return_pct": 12.5},
    }

    graph = build_agent_graph(
        llm_service=llm,
        knowledge_store=store,
        registry=registry,
    )

    graph.invoke({
        "question": "Explain my portfolio",
        "portfolio_context": context,
        "tool_requests": [],
    })

    prompt = llm.calls[0]["user_prompt"]

    assert "Test Portfolio" in prompt
    assert "12.5" in prompt


def test_authorized_tool_is_executed(dependencies):
    llm, store, registry = dependencies

    registry.register(
        name="portfolio_summary",
        description="Returns portfolio summary",
        handler=lambda portfolio_id: {
            "portfolio_id": portfolio_id,
            "risk": "moderate",
        },
        module="module4",
    )

    graph = build_agent_graph(
        llm_service=llm,
        knowledge_store=store,
        registry=registry,
    )

    result = graph.invoke({
        "question": "Explain my portfolio risk",
        "portfolio_context": None,
        "tool_requests": [
            {
                "name": "portfolio_summary",
                "arguments": {"portfolio_id": "portfolio-123"},
            }
        ],
    })

    assert result["tool_results"][0]["result"]["risk"] == "moderate"
    assert "portfolio_summary" in llm.calls[0]["user_prompt"]


def test_unknown_tool_is_rejected(dependencies):
    llm, store, registry = dependencies

    graph = build_agent_graph(
        llm_service=llm,
        knowledge_store=store,
        registry=registry,
    )

    with pytest.raises(AgentWorkflowError):
        graph.invoke({
            "question": "Explain my portfolio",
            "portfolio_context": None,
            "tool_requests": [
                {
                    "name": "unknown_tool",
                    "arguments": {},
                }
            ],
        })


def test_tool_request_limit_is_enforced(dependencies):
    llm, store, registry = dependencies

    graph = build_agent_graph(
        llm_service=llm,
        knowledge_store=store,
        registry=registry,
    )

    requests = [
        {"name": "test", "arguments": {}}
        for _ in range(6)
    ]

    with pytest.raises(AgentWorkflowError):
        graph.invoke({
            "question": "Test",
            "portfolio_context": None,
            "tool_requests": requests,
        })


def test_invalid_tool_request_shape_is_rejected(dependencies):
    llm, store, registry = dependencies

    graph = build_agent_graph(
        llm_service=llm,
        knowledge_store=store,
        registry=registry,
    )

    with pytest.raises(AgentWorkflowError):
        graph.invoke({
            "question": "Test",
            "portfolio_context": None,
            "tool_requests": [{"name": "test"}],
        })


def test_llm_failure_is_wrapped(dependencies):
    _, store, registry = dependencies

    class BrokenLLM:
        def generate(self, **kwargs):
            raise RuntimeError("Provider unavailable")

    graph = build_agent_graph(
        llm_service=BrokenLLM(),
        knowledge_store=store,
        registry=registry,
    )

    with pytest.raises(AgentWorkflowError):
        graph.invoke({
            "question": "Explain risk",
            "portfolio_context": None,
            "tool_requests": [],
        })


@pytest.mark.parametrize("question", ["", "   ", None])
def test_run_agent_rejects_invalid_question(question):
    with pytest.raises(ValueError):
        run_agent(question)
