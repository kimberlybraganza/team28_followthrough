"""Grounding check: every number in the coach's answer should appear in a tool result."""
import json
import re


def check(answer_text, tool_results):
    blob = json.dumps(tool_results)
    nums = set(re.findall(r"\d+(?:\.\d+)?", answer_text))
    unsupported = [n for n in nums if n not in blob and len(n) > 1]
    return {"grounded": not unsupported, "unsupported_numbers": unsupported}
