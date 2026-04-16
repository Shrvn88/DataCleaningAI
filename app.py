"""
app.py — Flask Web Application for the AI Data Cleaning Agent

Routes:
  GET  /                    → Upload page
  POST /clean               → Run agent, return JSON with report + session_id
  GET  /download/<session>  → Download the cleaned file
"""

import io
import uuid
import os
import pandas as pd
from flask import Flask, request, render_template, send_file, jsonify
from dotenv import load_dotenv

load_dotenv()  # Load ANTHROPIC_API_KEY from .env file

from agent.cleaner_agent import agent

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit

# In-memory store: session_id → { data, filename, ext }
# (Fine for a project/demo; use Redis or disk for production)
results_store: dict = {}

ALLOWED_EXTENSIONS = {"csv", "xlsx", "xls"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/clean", methods=["POST"])
def clean():
    # ── Validate uploaded file ──────────────────────────
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported format. Please upload CSV or Excel."}), 400

    filename = file.filename
    ext = filename.rsplit(".", 1)[1].lower()

    # ── Read into DataFrame ─────────────────────────────
    try:
        if ext == "csv":
            df = pd.read_csv(file)
        else:
            df = pd.read_excel(file)
    except Exception as e:
        return jsonify({"error": f"Could not read file: {str(e)}"}), 400

    if df.empty:
        return jsonify({"error": "Uploaded file is empty."}), 400

    original_shape = list(df.shape)

    # ── Run the LangGraph Agent ─────────────────────────
    try:
        initial_state = {
            "df_json": df.to_json(orient="records"),
            "file_name": filename,
            "analysis": "",
            "plan": [],
            "cleaning_log": [],
            "iterations": 0,
            "report": "",
            "done": False,
        }

        result = agent.invoke(initial_state)

    except Exception as e:
        return jsonify({"error": f"Agent error: {str(e)}"}), 500

    # ── Extract results ─────────────────────────────────
    cleaned_df = pd.read_json(result["df_json"], orient="records")
    cleaned_shape = list(cleaned_df.shape)

    # ── Serialize cleaned file ──────────────────────────
    output = io.BytesIO()
    if ext == "csv":
        cleaned_df.to_csv(output, index=False)
        mime = "text/csv"
    else:
        cleaned_df.to_excel(output, index=False, engine="openpyxl")
        mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

    session_id = str(uuid.uuid4())
    results_store[session_id] = {
        "data": output.getvalue(),
        "filename": f"cleaned_{filename}",
        "mime": mime,
    }

    return jsonify({
        "session_id": session_id,
        "report": result.get("report", ""),
        "cleaning_log": result.get("cleaning_log", []),
        "original_shape": original_shape,
        "cleaned_shape": cleaned_shape,
        "rows_removed": original_shape[0] - cleaned_shape[0],
        "cols_removed": original_shape[1] - cleaned_shape[1],
    })


@app.route("/download/<session_id>")
def download(session_id):
    if session_id not in results_store:
        return "Session expired or not found.", 404

    r = results_store[session_id]
    return send_file(
        io.BytesIO(r["data"]),
        mimetype=r["mime"],
        as_attachment=True,
        download_name=r["filename"],
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
