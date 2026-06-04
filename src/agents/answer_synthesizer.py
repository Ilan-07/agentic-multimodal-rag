"""AnswerSynthesizer node — composes the grounded answer BODY only.

It reasons over the fused context and either answers (in the per-question-type
shape) or emits the canonical refusal. Sources / Source Type / Confidence are
appended deterministically downstream (src.synthesis) so they can't be faked.
"""

from __future__ import annotations

import config
from src.prompts import FORMAT_RULES, QA_SYSTEM_PROMPT


def synthesize_answer_body(question: str, context_block: str,
                           question_class: str) -> str:
    """Return just the answer body (or the canonical refusal)."""
    if not context_block.strip():
        return config.REFUSAL_STRING

    format_rules = FORMAT_RULES.get(question_class, FORMAT_RULES["DEFAULT"])
    system = QA_SYSTEM_PROMPT.format(format_rules=format_rules, context=context_block)

    try:
        from src.agents.llm import llm_complete

        prompt = (
            f"QUESTION: {question}\n\n"
            "Write only the answer text (no 'Answer:' label, no Sources/Confidence lines)."
        )
        body = llm_complete(prompt, system=system)
        return body.strip() or config.REFUSAL_STRING
    except Exception:
        return config.REFUSAL_STRING
