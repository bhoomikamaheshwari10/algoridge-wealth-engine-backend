
from dataclasses import dataclass
from threading import RLock
from typing import Any, Callable


class ToolRegistryError(Exception):
    """Raised when a tool cannot be registered or executed."""


@dataclass(frozen=True)
class AgentTool:
    name: str
    description: str
    handler: Callable[..., Any]
    module: str


class ToolRegistry:
    """
    Dynamic registry for tools exposed to the AI explanation agent.

    Modules can register tools independently without requiring changes
    to the LangGraph workflow.
    """

    def __init__(self):
        self._tools: dict[str, AgentTool] = {}
        self._lock = RLock()

    def register(
        self,
        name: str,
        description: str,
        handler: Callable[..., Any],
        module: str,
        replace: bool = False,
    ) -> None:
        """Register a tool provided by a backend module."""

        if not name or not name.strip():
            raise ValueError("Tool name cannot be empty.")

        if not description or not description.strip():
            raise ValueError("Tool description cannot be empty.")

        if not callable(handler):
            raise ValueError("Tool handler must be callable.")

        if not module or not module.strip():
            raise ValueError("Module name cannot be empty.")

        tool_name = name.strip()

        with self._lock:
            if tool_name in self._tools and not replace:
                raise ToolRegistryError(
                    f"Tool '{tool_name}' is already registered."
                )

            self._tools[tool_name] = AgentTool(
                name=tool_name,
                description=description.strip(),
                handler=handler,
                module=module.strip(),
            )

    def unregister(self, name: str) -> bool:
        """Remove a registered tool."""

        with self._lock:
            return self._tools.pop(name, None) is not None

    def get(self, name: str) -> AgentTool | None:
        """Return a registered tool by name."""

        with self._lock:
            return self._tools.get(name)

    def list_tools(self) -> list[dict[str, str]]:
        """Return tool metadata without exposing handler internals."""

        with self._lock:
            return [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "module": tool.module,
                }
                for tool in self._tools.values()
            ]

    def execute(self, name: str, **kwargs: Any) -> Any:
        """Execute a registered backend tool."""

        tool = self.get(name)

        if tool is None:
            raise ToolRegistryError(
                f"Tool '{name}' is not registered."
            )

        try:
            return tool.handler(**kwargs)
        except Exception as exc:
            raise ToolRegistryError(
                f"Tool '{name}' execution failed."
            ) from exc

    def clear(self) -> None:
        """Remove all registered tools."""

        with self._lock:
            self._tools.clear()


# Shared registry used by the agent and backend modules.
tool_registry = ToolRegistry()
