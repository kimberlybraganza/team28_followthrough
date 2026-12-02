"""Tools the LLM coach can call. Each returns plain JSON from the database."""
import db
import analytics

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
    # TODO(AI/data): compare_to_pros using Match Charting Project shot-mix stats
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
    return {"error": "unknown tool " + name}
