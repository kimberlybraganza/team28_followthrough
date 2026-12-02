"""LLM coach: tool-calling loop + retrieved notes + grounding check."""
import os

from . import tools, rag, grounding

PROMPT = open(os.path.join(os.path.dirname(__file__), "prompt.md")).read()
MODEL = os.environ.get("LLM_MODEL", "claude-sonnet-5-5")


def ask(question, session_id=None, device_id="racket-01", max_turns=5):
    try:
        import anthropic
    except ImportError:
        return {"answer": "LLM library not installed", "grounded": False}
    client = anthropic.Anthropic(api_key=os.environ.get("LLM_API_KEY"))

    notes = rag.retrieve(question)
    context = "\n\n".join("[%s] %s" % (n["source"], n["text"]) for n in notes)
    user = "Session id: %s\nQuestion: %s\n\nCoaching notes:\n%s" % (session_id, question, context)
    messages = [{"role": "user", "content": user}]
    results = []

    for _ in range(max_turns):
        resp = client.messages.create(model=MODEL, max_tokens=600, system=PROMPT,
                                      tools=tools.TOOL_SPECS, messages=messages)
        if resp.stop_reason != "tool_use":
            text = "".join(b.text for b in resp.content if b.type == "text")
            g = grounding.check(text, results + [n["text"] for n in notes])
            return {"answer": text, "sources": [n["source"] for n in notes], **g}
        messages.append({"role": "assistant", "content": resp.content})
        outputs = []
        for b in resp.content:
            if b.type == "tool_use":
                out = tools.run(b.name, b.input, device_id)
                results.append(out)
                outputs.append({"type": "tool_result", "tool_use_id": b.id, "content": str(out)})
        messages.append({"role": "user", "content": outputs})
    return {"answer": "Sorry, I couldn't finish that.", "grounded": False}
