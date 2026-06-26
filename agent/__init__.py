"""tool-agent: a ReAct-style tool-using LLM agent with a safe tool registry."""

from .config import Settings, get_settings
from .loop import Agent

__all__ = ["Agent", "Settings", "get_settings"]
