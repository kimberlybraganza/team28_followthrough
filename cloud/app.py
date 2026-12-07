"""Flask API + phone website. Run: python app.py"""
import os
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

load_dotenv()
import db
import analytics
from coach import coach
from coach.pro_styles import compare_to_pros
from coach.tools import DEFAULT_GENDER

app = Flask(__name__)
db.init()


@app.post("/api/shots")
def post_shots():
    data = request.get_json(force=True)
    shots = data if isinstance(data, list) else [data]
    for s in shots:
        for k in ("session_id", "device_id", "t_ms", "stroke", "contact"):
            if k not in s:
                return jsonify(error="missing field: " + k), 400
    db.insert_shots(shots)
    return jsonify(ok=True, received=len(shots))


@app.get("/api/sessions")
def get_sessions():
    return jsonify(db.sessions())


@app.get("/api/sessions/<int:sid>")
def get_session(sid):
    device = request.args.get("device", "racket-01")
    shots = db.shots_for(sid, device)
    try:
        pros = compare_to_pros(shots, gender=DEFAULT_GENDER)
    except Exception as e:                      # never break the page over the comparison
        pros = {"ok": False, "reason": str(e)}
    return jsonify(summary=analytics.summary(shots),
                   fatigue=analytics.fatigue_curve(shots),
                   pros=pros,
                   shots=shots)


@app.post("/api/coach")
def post_coach():
    body = request.get_json(force=True)
    answer = coach.ask(body.get("question", "How did I do?"),
                       body.get("session_id"), body.get("device_id", "racket-01"))
    return jsonify(answer)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/session/<int:sid>")
def session_page(sid):
    return render_template("session.html", sid=sid)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), debug=True)
