# -*- coding: utf-8 -*-
"""复盘 Agent 通过受控工具访问对局和知识库，运行时负责限制、确认、校验与跟踪。"""

from .confirm import AutoApprove, AutoReject, CliConfirm, GuiConfirm
from .harness import AgentConfig, AgentHarness, AgentResult, SYSTEM_PROMPT
from .protocol import ParamSpec, ToolError, ToolRegistry, ToolSpec
from .tools import build_registry, describe_tools
from .trace import Trace

__all__ = [
    "AgentConfig", "AgentHarness", "AgentResult", "SYSTEM_PROMPT",
    "ParamSpec", "ToolError", "ToolRegistry", "ToolSpec",
    "build_registry", "describe_tools",
    "Trace", "AutoApprove", "AutoReject", "CliConfirm", "GuiConfirm",
]
