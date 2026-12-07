
import pytest

from app.modules.module5_ai_explanations.agent.tool_registry import ToolRegistry
from app.modules.module6_adaptive_stress_lab.agent.tool_registration import (
    STRESS_TOOL_NAME,
    register_stress_lab_tools,
)
from app.modules.module6_adaptive_stress_lab.services.tool_service import (
    run_stress_lab_tool,
)


def test_stress_tool_is_registered():
    registry = ToolRegistry()

    register_stress_lab_tools(registry)

    tool = registry.get(STRESS_TOOL_NAME)

    assert tool is not None
    assert tool.handler is run_stress_lab_tool
    assert tool.module == "module6_adaptive_stress_lab"


def test_registration_is_idempotent():
    registry = ToolRegistry()

    register_stress_lab_tools(registry)
    register_stress_lab_tools(registry)

    assert registry.get(STRESS_TOOL_NAME) is not None
    assert len(registry.list_tools()) == 1


def test_registration_does_not_replace_existing_tool():
    registry = ToolRegistry()

    def existing_handler():
        return "existing"

    registry.register(
        name=STRESS_TOOL_NAME,
        description="Existing tool",
        handler=existing_handler,
        module="another_module",
    )

    with pytest.raises(ValueError, match="already registered"):
        register_stress_lab_tools(registry)

    assert registry.get(STRESS_TOOL_NAME).handler is existing_handler


def test_registered_tool_executes_hypothetical_scenario():
    registry = ToolRegistry()
    register_stress_lab_tools(registry)

    result = registry.execute(
        STRESS_TOOL_NAME,
        scenario_id="equity_decline_20",
        baseline_weights=[
            {
                "id": "stock:TEST1",
                "name": "Test Equity",
                "asset_class": "equity",
                "weight_pct": 60,
            },
            {
                "id": "bond:TEST2",
                "name": "Test Debt",
                "asset_class": "debt",
                "weight_pct": 20,
            },
            {
                "id": "gold:TEST3",
                "name": "Test Gold",
                "asset_class": "gold",
                "weight_pct": 20,
            },
        ],
    )

    assert result["scenario"]["scenario_id"] == "equity_decline_20"
    assert result["baseline_result"]["portfolio_return_pct"] == pytest.approx(-12)
    assert result["baseline_result"]["stressed_portfolio_value"] == pytest.approx(88_000)
    assert result["cvar_95"] is None
    assert result["cvar_99"] is None
    assert result["comparison"] is None
