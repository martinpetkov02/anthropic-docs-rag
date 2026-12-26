from __future__ import annotations

from langchain_core.outputs import Generation, LLMResult

from app.portable_judge import JsonSafeJudge, strip_markdown_json_fence


def test_strip_markdown_json_fence():
    fenced = '```json\n{"statements": ["Claude\'s API"]}\n```'
    stripped, changed = strip_markdown_json_fence(fenced)
    assert changed is True
    assert stripped == '{"statements": ["Claude\'s API"]}'

    plain = '{"statements": ["ok"]}'
    assert strip_markdown_json_fence(plain) == (plain, False)


def test_json_safe_judge_repairs_fence_and_invalid_apostrophe():
    class DummyLLM:
        pass

    judge = JsonSafeJudge(DummyLLM(), allow_fence_strip=True, bypass_n=True)
    raw = '```json\n{"reason": "It\\\'s grounded in S1."}\n```'
    res = LLMResult(generations=[[Generation(text=raw)]])
    norm = judge._normalize(res)
    assert norm.generations[0][0].text == '{"reason": "It\'s grounded in S1."}'
    assert norm.generations[0][0].generation_info["json_syntax_repair"] == "fence_and_apostrophe"
    assert norm.llm_output["json_syntax_repairs"] == 1
