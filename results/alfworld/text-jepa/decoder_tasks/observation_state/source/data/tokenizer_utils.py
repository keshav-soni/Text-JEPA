"""Utilities for formatting and tokenizing interaction histories in Text-JEPA.

Ensures:
1. Histories strictly contain observations and actions (no agentic thoughts or CoT).
2. Goal-Preserving Sliding Window: When histories exceed the encoder's token budget,
   the initial task objective/observation is preserved, while older intermediate steps
   are truncated in favor of the most recent steps.
"""

from typing import Any, Dict, List, Optional
from transformers import PreTrainedTokenizerBase


def format_step(obs: str, action: Optional[str] = None) -> str:
    """Formats a single interaction step."""
    clean_obs = obs.strip()
    if action is not None and action.strip():
        clean_act = action.strip()
        return f"Observation: {clean_obs}\nAction: {clean_act}"
    return f"Observation: {clean_obs}"


def build_history_string(
    task_desc: str,
    history_steps: List[Dict[str, Optional[str]]],
    max_tokens: int = 510,
    tokenizer: Optional[PreTrainedTokenizerBase] = None,
) -> str:
    """Builds a formatted history string H_t up to the current step.

    Applies the Goal-Preserving Sliding Window if the token count exceeds max_tokens:
    - Retains: Task description + initial observation.
    - Retains: Most recent (action, observation) turns.
    - Drops: Intermediate steps when necessary.

    Args:
        task_desc: High-level goal string (e.g., 'Task: put a clean mug on desk 1').
        history_steps: List of dicts, each with 'obs' and optional 'action'.
        max_tokens: Max token threshold (default 510 to leave room for two special tokens).
        tokenizer: Optional tokenizer instance for exact token counting.

    Returns:
        Formatted interaction history string H_t.
    """
    clean_goal = f"Goal: {task_desc.strip()}" if task_desc else ""

    if not history_steps:
        return clean_goal

    # Build full steps list
    formatted_steps = []
    for step in history_steps:
        formatted_steps.append(format_step(step.get("obs", ""), step.get("action")))

    # Fast path: if no tokenizer provided or only 1-2 steps, combine directly
    if tokenizer is None or len(formatted_steps) <= 2:
        parts = [clean_goal] + formatted_steps if clean_goal else formatted_steps
        return "\n".join(parts)

    # Check full text token count
    candidate_text = (clean_goal + "\n" if clean_goal else "") + "\n".join(formatted_steps)
    tokens = tokenizer.encode(candidate_text, add_special_tokens=False)

    if len(tokens) <= max_tokens:
        return candidate_text

    # Goal-Preserving Sliding Window:
    # Pin head: Goal + Step 0 (initial room/environment observation)
    head_steps = [formatted_steps[0]]
    head_text = (clean_goal + "\n" if clean_goal else "") + head_steps[0]
    head_len = len(tokenizer.encode(head_text, add_special_tokens=False))

    # Available budget for recent tail steps (leaving 10 tokens for truncation marker)
    budget = max_tokens - head_len - 10
    if budget <= 0:
        # Fallback: truncate head directly if goal itself is unusually large
        return candidate_text[:max_tokens * 4]

    # Collect tail steps from newest to oldest
    tail_steps = []
    current_tail_len = 0

    for step_str in reversed(formatted_steps[1:]):
        step_len = len(tokenizer.encode("\n" + step_str, add_special_tokens=False))
        if current_tail_len + step_len > budget:
            break
        tail_steps.append(step_str)
        current_tail_len += step_len

    tail_steps.reverse()

    if len(head_steps) + len(tail_steps) < len(formatted_steps):
        sep = "\n... [intermediate history omitted] ...\n"
    else:
        sep = "\n"

    final_text = head_text + sep + "\n".join(tail_steps)
    return final_text
