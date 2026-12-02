"""Tools the LLM coach can call. Each returns plain JSON from the database."""
import os

import db
import analytics
from .pro_styles import compare_to_pros

DEFAULT_GENDER = os.environ.get("PRO_GENDER", "men")

TOOL_SPECS = [
    {"name": "get_session_summary",
     "description": "Shot counts, sweet-spot rate, swing speed and consistency for one session.",
     "input_schema": {"type": "object", "properties": {"session_id": {"type": "integer"}},
                      "required": ["session_id"]}},
    {"name": "get_stroke_stats",
     "description": "Averages for one stroke type (forehand, backhand, serve, volley) in a session.",
     "input_schema": {"type": "object", "properties": {
         "session_id": {"type": "integer"}, "stroke": {"type": "string"}},
         "required": ["session_id", "stroke"]}},
    {"name": "get_fatigue_curve",
     "description": "Swing speed and sweet-spot rate per 10-minute block.",
     "input_schema": {"type": "object", "properties": {"session_id": {"type": "integer"}},
                      "required": ["session_id"]}},
    {"name": "get_history",
     "description": "List of past sessions with shot counts.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "compare_to_pros",
     "description": ("Compare the player's shot mix (forehand/backhand/volley/serve shares) in a "
                     "session with professional players from the Match Charting Project. Returns "
                     "the closest pro playing style, style_confidence, the 3 nearest pros, and the "
                     "stroke that differs most from that style. Use only for free-play or "
                     "match-play sessions; if the result has a warning, do not present the style "
                     "as the player's style."),
     "input_schema": {"type": "object", "properties": {
         "session_id": {"type": "integer"},
         "session_type": {"type": "string", "enum": ["free_play", "drill"]},
         "gender": {"type": "string", "enum": ["men", "women"]},
         "hand": {"type": "string", "enum": ["R", "L"]}},
         "required": ["session_id"]}},
]


def run(name, args, device_id="racket-01"):
    if name == "get_history":
        return db.sessions()
    shots = db.shots_for(args["session_id"], device_id)
    if name == "get_session_summary":
        return analytics.summary(shots)
    if name == "get_stroke_stats":
        return analytics.summary([s for s in shots if s["stroke"] == args["stroke"]])
    if name == "get_fatigue_curve":
        return analytics.fatigue_curve(shots)
    if name == "compare_to_pros":
        return compare_to_pros(shots,
                               gender=args.get("gender", DEFAULT_GENDER),
                               hand=args.get("hand"),
                               session_type=args.get("session_type", "free_play"))
    return {"error": "unknown tool " + name}
