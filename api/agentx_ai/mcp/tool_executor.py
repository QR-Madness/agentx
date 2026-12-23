"""
Tool Executor: Execute tools on connected MCP servers.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from anyio import BrokenResourceError, ClosedResourceError
from mcp import ClientSession
from mcp.types import Tool

from ..content_blocks import block_from_mcp

logger = logging.getLogger(__name__)

@dataclass
class ToolInfo:
    """Information about an available MCP tool."""
    
    name: str
    description: str
    input_schema: dict[str, Any]
    server_name: str
    
    @classmethod
    def from_mcp_tool(cls, tool: Tool, server_name: str) -> ToolInfo:
        """Create ToolInfo from MCP Tool object."""
        return cls(
            name=tool.name,
            description=tool.description or "",
            # mcp 2 renamed the attribute (the wire keeps `inputSchema`). The old
            # hasattr guard would have silently sent every tool with no schema.
            input_schema=tool.input_schema or {},
            server_name=server_name,
        )
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
            "server_name": self.server_name,
        }


@dataclass
class ToolResult:
    """Result of executing an MCP tool.

    ``latency_ms`` is set by ``ToolExecutor.execute`` when the call completed an
    exchange with the server, and stays None for a result made without a
    completed exchange with the server (server not connected, reconnect failed,
    sign-in needed, the connection died again after reconnecting, an internal
    tool). The agent
    that made the call records its usage from this result
    (``Agent._execute_tool_calls``); the executor records nothing.
    """
    
    success: bool
    content: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    is_error: bool = False
    latency_ms: int | None = None
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "success": self.success,
            "content": self.content,
            "error": self.error,
            "is_error": self.is_error,
        }
    
    @property
    def text(self) -> str:
        """Get concatenated text content."""
        parts = []
        for item in self.content:
            if item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "\n".join(parts)


class ToolExecutor:
    """Executes tools on MCP server sessions.

    Shared process-wide (one per ``MCPClientManager``), so it holds no reference
    to any agent: it measures each call and returns the measurement on the
    ``ToolResult``; recording usage is the calling agent's job.
    """
    
    def __init__(self):
        self._tool_cache: dict[str, list[ToolInfo]] = {}  # server_name -> tools
        # server_name -> last discovery error message. Lets callers tell
        # "discovery failed" apart from "server genuinely has no tools" (both
        # otherwise surface as an empty list).
        self._discovery_errors: dict[str, str] = {}

    def get_discovery_error(self, server_name: str) -> str | None:
        """Return the last tool-discovery error for a server, or None if the
        most recent discovery succeeded (an empty tool list is a success)."""
        return self._discovery_errors.get(server_name)
    
    async def discover_tools(self, session: ClientSession, server_name: str) -> list[ToolInfo]:
        """
        Discover available tools from an MCP server.
        
        Args:
            session: Active MCP client session
            server_name: Name of the server for tracking
            
        Returns:
            List of available tools
        """
        try:
            result = await session.list_tools()
            tools = [
                ToolInfo.from_mcp_tool(tool, server_name)
                for tool in result.tools
            ]
            
            # Cache the tools; clear any prior discovery error for this server.
            self._tool_cache[server_name] = tools
            self._discovery_errors.pop(server_name, None)

            logger.info(f"Discovered {len(tools)} tools from server '{server_name}'")
            for tool in tools:
                logger.debug(f"  - {tool.name}: {tool.description[:50]}...")

            return tools
        except Exception as e:
            # Record the failure so callers can distinguish it from a server
            # that legitimately exposes zero tools.
            self._discovery_errors[server_name] = str(e)
            logger.error(f"Failed to discover tools from '{server_name}': {e}")
            return []
    
    async def execute(
        self,
        session: ClientSession,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> ToolResult:
        """
        Execute a tool on an MCP server.
        
        Args:
            session: Active MCP client session
            tool_name: Name of the tool to execute
            arguments: Tool arguments
            
        Returns:
            ToolResult with execution results; ``latency_ms`` is the time the
            call took, success or failure.
        """
        start_time = time.time()
        
        try:
            logger.info(f"Executing tool '{tool_name}' with args: {arguments}")
            
            result = await session.call_tool(tool_name, arguments)
            
            # Convert content to the MCP/ACP content-block wire shape (see
            # `content_blocks`). Text/image keep their historical dicts; audio and
            # resource_link now survive instead of degrading to "unknown".
            content = []
            for item in result.content:
                block = block_from_mcp(item)
                if block is not None:
                    content.append(block.to_wire())
                else:
                    content.append({"type": "unknown", "data": str(item)})
            
            # A typed read, not getattr by name: mcp 2 renamed `isError` to
            # `is_error`, and the old lookup fell back to False, so a tool the
            # server reported as failed would have been returned as a success.
            is_error = bool(result.is_error)
            latency_ms = int((time.time() - start_time) * 1000)

            return ToolResult(
                success=not is_error,
                content=content,
                is_error=is_error,
                latency_ms=latency_ms,
            )
        except (ClosedResourceError, BrokenResourceError):
            # The transport under this session is dead — propagate so the
            # client manager can evict the corpse and revive the connection.
            # Boxing it into a ToolResult here would leave every later call
            # failing the same way. (Sole caller: MCPClientManager.call_tool.)
            raise
        except Exception as e:
            latency_ms = int((time.time() - start_time) * 1000)
            logger.error(f"Tool execution failed: {e}")

            return ToolResult(
                success=False,
                error=(str(e) or type(e).__name__),
                is_error=True,
                latency_ms=latency_ms,
            )
    
    def get_cached_tools(self, server_name: str | None = None) -> list[ToolInfo]:
        """
        Get cached tools.
        
        Args:
            server_name: If provided, get tools from specific server only.
                        If None, get tools from all servers.
        """
        if server_name:
            return self._tool_cache.get(server_name, [])
        
        all_tools = []
        for tools in self._tool_cache.values():
            all_tools.extend(tools)
        return all_tools
    
    def clear_cache(self, server_name: str | None = None) -> None:
        """Clear tool cache."""
        if server_name:
            self._tool_cache.pop(server_name, None)
        else:
            self._tool_cache.clear()
    
    def find_tool(self, tool_name: str) -> ToolInfo | None:
        """Find a tool by name across all cached servers and internal tools."""
        # Check internal tools first
        from .internal_tools import find_internal_tool
        internal = find_internal_tool(tool_name)
        if internal:
            return internal

        # Check external server tools
        for tools in self._tool_cache.values():
            for tool in tools:
                if tool.name == tool_name:
                    return tool
        return None
