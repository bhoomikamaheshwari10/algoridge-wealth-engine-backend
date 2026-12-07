
"""Register Module 6 tools with the shared Module 5 AI tool registry."""

from app.modules.module5_ai_explanations.agent.tool_registry import (
    ToolRegistry,
    tool_registry,
)
from app.modules.module6_adaptive_stress_lab.services.tool_service import (
    run_stress_lab_tool,
)


STRESS_TOOL_NAME = "run_portfolio_stress_analysis"


def register_stress_lab_tools(
    registry: ToolRegistry = tool_registry,
) -> None:
    """Register Module 6 stress analysis for trusted agent workflows."""

    existing_tool = registry.get(STRESS_TOOL_NAME)

    if existing_tool is not None:
        if (
            existing_tool.module == "module6_adaptive_stress_lab"
            and existing_tool.handler is run_stress_lab_tool
        ):
            return

        raise ValueError(
            f"Tool '{STRESS_TOOL_NAME}' is already registered."
        )

    registry.register(
        name=STRESS_TOOL_NAME,
        description=(
            "Run historical or hypothetical portfolio stress analysis. "
            "Returns simulated portfolio impact, downside risk metrics "
            "when available, and optional alternative portfolio comparison."
        ),
        handler=run_stress_lab_tool,
        module="module6_adaptive_stress_lab",
    )
