"""Grounding check: every number in the coach's answer should match a number in a tool result."""
import re

NUM = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])\d+(?:\.\d+)?")


def _tool_numbers(x, out):
    if isinstance(x, bool):
        return out
    if isinstance(x, (int, float)):
        out.append(float(x))
    elif isinstance(x, dict):
        for v in x.values():
            _tool_numbers(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _tool_numbers(v, out)
    elif isinstance(x, str):
        for m in NUM.findall(x):
            out.append(float(m.replace(",", "")))
    return out


def _supported(text_num, values):
    decimals = len(text_num.split(".")[1]) if "." in text_num else 0
    n = float(text_num.replace(",", ""))
    for v in values:
        for candidate in (v, v * 100, abs(v), abs(v) * 100):
            if abs(round(candidate, decimals) - n) < 1e-9:
                return True
    return False


def check(answer_text, tool_results):
    values = _tool_numbers(tool_results, [])
    found = [m for m in NUM.findall(answer_text) if float(m.replace(",", "")) >= 10 or "." in m]
    unsupported = sorted({m for m in found if not _supported(m, values)})
    return {
        "grounded": not unsupported,
        "numbers_checked": len(found),
        "unsupported_numbers": unsupported,
    }
