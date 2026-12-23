"""
Thinking Patterns for AgentX.

Reasoning compiled into the streaming chat turn:
- ``chat_patterns``: resolves the per-turn ``ThinkingPlan`` (directives,
  step_back pre-call, output floor); the multi-pass patterns execute in
  ``streaming/thinking_exec.py``.
- ``selection``: the auto brain that picks a pattern for a message.
"""
