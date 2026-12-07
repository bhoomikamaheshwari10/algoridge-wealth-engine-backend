
import pytest

from app.modules.module5_ai_explanations.agent.tool_registry import (
    ToolRegistry,
    ToolRegistryError,
)


@pytest.fixture
def registry():
    return ToolRegistry()


def test_register_and_get_tool(registry):
    handler = lambda value: value * 2

    registry.register(
        name="calculate",
        description="Calculate a value.",
        handler=handler,
        module="module1",
    )

    tool = registry.get("calculate")

    assert tool is not None
    assert tool.name == "calculate"
    assert tool.module == "module1"
    assert tool.handler is handler


def test_duplicate_registration_is_rejected(registry):
    handler = lambda: "first"

    registry.register(
        "test_tool", "Test tool", handler, "module1"
    )

    with pytest.raises(ToolRegistryError):
        registry.register(
            "test_tool", "Another tool", handler, "module2"
        )


def test_replace_existing_tool(registry):
    registry.register(
        "test_tool", "First version", lambda: 1, "module1"
    )

    registry.register(
        "test_tool",
        "Second version",
        lambda: 2,
        "module2",
        replace=True,
    )

    assert registry.execute("test_tool") == 2
    assert registry.get("test_tool").module == "module2"


def test_unregister_tool(registry):
    registry.register(
        "test_tool", "Test tool", lambda: None, "module1"
    )

    assert registry.unregister("test_tool") is True
    assert registry.get("test_tool") is None
    assert registry.unregister("test_tool") is False


def test_list_tools_does_not_expose_handlers(registry):
    registry.register(
        "portfolio_summary",
        "Returns portfolio summary.",
        lambda: {},
        "module4",
    )

    tools = registry.list_tools()

    assert len(tools) == 1
    assert tools[0] == {
        "name": "portfolio_summary",
        "description": "Returns portfolio summary.",
        "module": "module4",
    }
    assert "handler" not in tools[0]


def test_execute_tool(registry):
    registry.register(
        "multiply",
        "Multiply two values.",
        lambda a, b: a * b,
        "module1",
    )

    assert registry.execute("multiply", a=5, b=4) == 20


def test_unknown_tool_execution_is_rejected(registry):
    with pytest.raises(ToolRegistryError):
        registry.execute("unknown_tool")


def test_handler_failure_is_wrapped(registry):
    def broken_handler():
        raise RuntimeError("Internal error")

    registry.register(
        "broken",
        "A failing tool.",
        broken_handler,
        "module1",
    )

    with pytest.raises(ToolRegistryError):
        registry.execute("broken")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "", "description": "Valid", "handler": lambda: None, "module": "module1"},
        {"name": "valid", "description": "", "handler": lambda: None, "module": "module1"},
        {"name": "valid", "description": "Valid", "handler": None, "module": "module1"},
        {"name": "valid", "description": "Valid", "handler": lambda: None, "module": ""},
    ],
)
def test_invalid_tool_registration_is_rejected(registry, kwargs):
    with pytest.raises(ValueError):
        registry.register(**kwargs)


def test_clear_registry(registry):
    registry.register(
        "tool1", "First tool", lambda: 1, "module1"
    )
    registry.register(
        "tool2", "Second tool", lambda: 2, "module2"
    )

    registry.clear()

    assert registry.list_tools() == []
