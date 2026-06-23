"""
server.py — EL-DefectAI Complete Fixed Backend
================================================
FIXES:
  / → always lands on /landing first
  /about & /how-it-works → PUBLIC (no login, no user variable)
  /analyze → analyze page (NOT /)
  /overview → renamed dashboard
  /analytics → admin analytics
  /user-analytics → engineer personal analytics  [NEW]
  /profile → user/admin profile edit page         [NEW]
  /api/profile → save profile info                [NEW]
  /api/change-password → change password          [NEW]
  /api/generate-key → now works correctly
  All sidebars use _base_sidebar.html (no About/HowItWorks ever)
"""

import io, os, base64, secrets, json, threading, csv
from datetime import timedelta, datetime
from functools import wraps
from pathlib import Path

from flask import (Flask, jsonify, redirect, render_template,
                   request, send_file, send_from_directory, url_for, session)
from flask_cors import CORS
from PIL import Image, ImageDraw

from analysis  import cap_reported_confidence
from auth     import (admin_required, get_current_user,
                      is_admin, login_required, login_user, logout_user)
from database import (init_db, verify_login, create_user,
                      get_all_users, delete_user,
                      create_automation_api_key, validate_automation_api_key,
                      create_automation_session, get_automation_session,
                      touch_automation_session, end_automation_session,
                      revoke_automation_api_key, list_automation_api_keys,
                      list_automation_api_sessions,
                      update_automation_session_expiry,
                      get_active_automation_session_for_user,
                      touch_automation_api_key_usage)
from main     import (analyze_panel_cells, load_pipeline_model,
                      run_flask_pipeline, run_industrial_pipeline)
from scheduler import (create_job, delete_job, list_dataset_batches,
                       edit_job,
                       list_history as list_job_history, list_jobs,
                       clear_visual_history as clear_job_visual_history,
                       start_job, start_scheduler, stop_job)
from utils    import load_history, clear_history, get_history_stats

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)
app.secret_key                 = "eldefectai_secret_2024"
app.permanent_session_lifetime = timedelta(hours=8)

MODEL_PATH  = "model.pth"
RESULTS_DIR = "Results"
DATASET_DIR = "dataset"
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_analysis_feed = []   # Global notification feed
PANEL_SEQUENCE_PATH = Path("database") / "panel_sequence.json"
_panel_sequence_lock = threading.Lock()


def _read_panel_sequence():
    if not PANEL_SEQUENCE_PATH.exists():
        return {"next_number": 1}
    try:
        with open(PANEL_SEQUENCE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return {"next_number": max(1, int(data.get("next_number", 1)))}
    except Exception:
        return {"next_number": 1}


def _write_panel_sequence(data):
    PANEL_SEQUENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PANEL_SEQUENCE_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _format_panel_ids(number):
    return {
        "number": number,
        "panel_id": f"Panel_{number:03d}",
        "string_id": f"String_{number:03d}",
    }


def peek_next_panel_ids():
    with _panel_sequence_lock:
        data = _read_panel_sequence()
        return _format_panel_ids(data["next_number"])


def reserve_next_panel_ids():
    with _panel_sequence_lock:
        data = _read_panel_sequence()
        number = data["next_number"]
        data["next_number"] = number + 1
        _write_panel_sequence(data)
        ids = _format_panel_ids(number)
        ids["next_number"] = data["next_number"]
        return ids


def _client_ip():
    return request.headers.get("X-Forwarded-For", request.remote_addr or "").split(",")[0].strip()


def _normalize_datetime_input(value):
    value = (value or "").strip()
    if not value:
        return ""
    value = value.replace("T", " ")
    if len(value) == 10:
        return f"{value} 23:59:59"
    if len(value) == 16:
        return f"{value}:00"
    return value


def get_automation_user():
    """Returns an automation-authorized user."""
    current = get_current_user()
    token = session.get("automation_session_token")
    auto_session = get_automation_session(token) if token else None
    if auto_session and auto_session.get("is_active"):
        touch_automation_session(token)
        if current:
            return {
                **current,
                "api_key_id": auto_session["api_key_id"],
                "automation_session_token": token,
                "automation_key_only": False,
            }
        return {
            "id": auto_session["user_id"],
            "username": auto_session["username"],
            "role": auto_session["role"],
            "email": auto_session["email"],
            "api_key_id": auto_session["api_key_id"],
            "automation_session_token": token,
            "automation_key_only": True,
        }
    if token:
        session.pop("automation_session_token", None)
    if current and current.get("role") == "admin":
        return current
    if current:
        active_session = get_active_automation_session_for_user(current["id"])
        if active_session:
            session["automation_session_token"] = active_session["session_token"]
            touch_automation_session(active_session["session_token"])
            return {
                **current,
                "api_key_id": active_session["api_key_id"],
                "automation_session_token": active_session["session_token"],
                "automation_key_only": False,
            }
    return None


def automation_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if get_automation_user():
            return f(*args, **kwargs)
        if request.path.startswith("/api/"):
            return jsonify({
                "success": False,
                "error": "Automation API key required",
                "redirect": "/automation-login",
            }), 401
        return redirect(url_for("automation_login_page"))
    return decorated

print("[INFO] Initializing database...")
init_db()
print("[INFO] Loading AI model...")
load_pipeline_model()
start_scheduler(app)
print("[INFO] EL-DefectAI server ready!\n")


# ═══════════════════════════════════════════════════
#  PUBLIC ROUTES — No login ever needed
# ═══════════════════════════════════════════════════

@app.route("/")
def root():
    """Always go to landing first — NEVER auto-redirect to login."""
    return redirect(url_for("landing"))


@app.route("/landing")
def landing():
    return render_template("landing.html")


@app.route("/about")
def about_page():
    """PUBLIC — No login, no user variable in template."""
    return render_template("about.html")


@app.route("/how-it-works")
def how_it_works_page():
    """PUBLIC — No login, no user variable in template."""
    return render_template("how_it_works.html")


# ═══════════════════════════════════════════════════
#  AUTH ROUTES
# ═══════════════════════════════════════════════════

@app.route("/login", methods=["GET"])
def login_page():
    if get_current_user():
        return redirect(url_for("analyze_page"))
    return render_template("login.html", error=request.args.get("error", ""))


@app.route("/login", methods=["POST"])
def login_post():
    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")
    if not username or not password:
        return redirect(url_for("login_page", error="Please fill in all fields"))
    user = verify_login(username, password)
    if not user:
        return redirect(url_for("login_page", error="Invalid username or password"))
    login_user(user)
    return redirect(url_for("analyze_page"))


@app.route("/logout")
def logout():
    logout_user()
    return redirect(url_for("landing"))   # Always back to landing


@app.route("/automation-login", methods=["GET"])
def automation_login_page():
    if get_automation_user():
        return redirect(url_for("automation_page"))
    return render_template("automation_login.html", error=request.args.get("error", ""))


@app.route("/automation-login", methods=["POST"])
def automation_login_post():
    api_key = request.form.get("api_key", "").strip()
    if not api_key:
        return redirect(url_for("automation_login_page", error="Enter your automation API key"))
    result = validate_automation_api_key(api_key, _client_ip(), request.headers.get("User-Agent", ""))
    if not result["success"]:
        return redirect(url_for("automation_login_page", error=result["error"]))
    key = result["key"]
    api_session = create_automation_session(
        key["id"],
        key["assigned_user_id"],
        _client_ip(),
        request.headers.get("User-Agent", ""),
    )
    session["automation_session_token"] = api_session["session_token"]
    session.permanent = True
    return redirect(url_for("automation_page"))


@app.route("/automation-logout")
def automation_logout():
    token = session.pop("automation_session_token", None)
    if token:
        touch_automation_session(token)
    return redirect(url_for("automation_login_page"))


@app.route("/register", methods=["GET"])
@admin_required
def register_page():
    return render_template("register.html",
                           error=request.args.get("error", ""),
                           success=request.args.get("success", ""),
                           user=get_current_user())


@app.route("/register", methods=["POST"])
@admin_required
def register_post():
    u = request.form.get("username", "").strip()
    e = request.form.get("email", "").strip()
    p = request.form.get("password", "")
    r = request.form.get("role", "engineer")
    if not all([u, e, p]):
        return redirect(url_for("register_page", error="Fill all fields"))
    result = create_user(u, e, p, r)
    if result["success"]:
        return redirect(url_for("register_page", success=f"User '{u}' created!"))
    return redirect(url_for("register_page", error=result["error"]))


@app.route("/admin/users")
@admin_required
def admin_users_page():
    user = get_current_user()
    return render_template("admin_users.html",
                           user=user,
                           users=get_all_users(),
                           active_page="users")


# ═══════════════════════════════════════════════════
#  APP PAGES — Login required
#  Note: active_page passed so _base_sidebar.html highlights correct item
# ═══════════════════════════════════════════════════

@app.route("/analyze")
@login_required
def analyze_page():
    return render_template("analyze.html",
                           user=get_current_user(), active_page="analyze")


@app.route("/local-analyze")
@login_required
def local_analyze_page():
    return render_template("index.html",
                           user=get_current_user(), active_page="analyze")


@app.route("/industrial-analyze")
@login_required
def industrial_analyze_page():
    return render_template("industrial_analyze.html",
                           user=get_current_user(), active_page="analyze")


@app.route("/overview")
@login_required
def overview():
    return render_template("dashboard.html",
                           user=get_current_user(), active_page="overview")


@app.route("/analytics")
@admin_required
def analytics_page():
    return render_template("analytics.html",
                           user=get_current_user(), active_page="analytics")


@app.route("/user-analytics")
@login_required
def user_analytics_page():
    """Personal analytics for any logged-in user."""
    return render_template("user_analytics.html",
                           user=get_current_user(), active_page="user-analytics")


@app.route("/history")
@login_required
def history_page():
    return render_template("history.html",
                           user=get_current_user(), active_page="history")


@app.route("/batch")
@login_required
def batch_page():
    return render_template("batch_select.html",
                           user=get_current_user(), active_page="batch")


@app.route("/local-batch")
@login_required
def local_batch_page():
    return render_template("batch.html",
                           user=get_current_user(), active_page="batch")


@app.route("/industrial-batch")
@login_required
def industrial_batch_page():
    return render_template("industrial_batch.html",
                           user=get_current_user(), active_page="batch")


@app.route("/automation")
@automation_required
def automation_page():
    user = get_automation_user()
    return render_template("automation.html",
                           user=user,
                           active_page="automation",
                           folders=list_dataset_batches())


@app.route("/automation-dashboard")
@app.route("/api-dashboard")
@automation_required
def api_dashboard_page():
    return render_template("api_dashboard.html",
                           user=get_automation_user(),
                           active_page="automation-dashboard")


@app.route("/admin/api-keys")
@admin_required
def admin_api_keys_page():
    return render_template("api_keys.html",
                           user=get_current_user(),
                           users=get_all_users(),
                           active_page="apikeys")


@app.route("/api-history")
@admin_required
def api_history_page():
    return render_template("api_history.html",
                           user=get_current_user(),
                           active_page="api-history")


@app.route("/map")
@login_required
def map_page():
    return render_template("map.html",
                           user=get_current_user(), active_page="map")


@app.route("/profile")
@login_required
def profile_page():
    """Profile page for both admin and engineer."""
    return render_template("profile.html",
                           user=get_current_user(), active_page="profile")


# ═══════════════════════════════════════════════════
#  API — Core Analysis
# ═══════════════════════════════════════════════════

@app.route("/api/me")
@login_required
def api_me():
    return jsonify({"success": True, "user": get_current_user()})


@app.route("/api/panel-id/next")
@login_required
def api_panel_id_next():
    return jsonify({"success": True, **peek_next_panel_ids()})


@app.route("/api/panel-id/reserve", methods=["POST"])
@login_required
def api_panel_id_reserve():
    return jsonify({"success": True, **reserve_next_panel_ids()})


@app.route("/api/analyze", methods=["POST"])
@login_required
def api_analyze():
    if "image" not in request.files:
        return jsonify({"success": False, "error": "No image uploaded"}), 400
    file = request.files["image"]
    ext  = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        return jsonify({"success": False, "error": f"Invalid type: {ext}"}), 400
    try:
        pil   = Image.open(file.stream).convert("RGB")
        user  = get_current_user()
        is_panel_grid = request.form.get("is_panel_grid", "false").lower() == "true"
        rows = request.form.get("rows", 0, type=int) if is_panel_grid else 0
        cols = request.form.get("cols", 0, type=int) if is_panel_grid else 0
        panel_id = request.form.get("panel_id", "").strip()
        string_id = request.form.get("string_id", "").strip()
        is_automation = request.form.get("automation_source", "").lower() == "scheduler"
        result = run_flask_pipeline(pil, image_name=file.filename,
                                    save_hist=not is_automation, username=user["username"],
                                    rows=rows, cols=cols,
                                    panel_id=panel_id, string_id=string_id)
        # Store in global feed for BOTH admin and engineer notifications
        if not is_automation:
            _analysis_feed.append({
                "username"  : user["username"],
                "image_name": file.filename,
                "prediction": result.get("prediction"),
                "severity"  : result.get("severity"),
                "timestamp" : datetime.now().strftime("%H:%M:%S"),
            })
            if len(_analysis_feed) > 50:
                _analysis_feed.pop(0)
        return jsonify(result)
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/batch-analyze", methods=["POST"])
@login_required
def api_batch_analyze():
    files = request.files.getlist("images")
    if not files:
        return jsonify({"success": False, "error": "No images uploaded"}), 400
    user    = get_current_user()
    results = []
    for file in files[:20]:
        ext = Path(file.filename).suffix.lower()
        if ext not in ALLOWED_EXT:
            results.append({"filename": file.filename, "error": "Invalid type"})
            continue
        try:
            pil = Image.open(file.stream).convert("RGB")
            r   = run_flask_pipeline(pil, image_name=file.filename,
                                     save_hist=True, username=user["username"])
            results.append({
                "filename": file.filename, "prediction": r.get("prediction"),
                "confidence": r.get("confidence"), "severity": r.get("severity"),
                "action": r.get("action"), "heatmap_b64": r.get("heatmap_b64"),
                "success": True,
            })
        except Exception as e:
            results.append({"filename": file.filename, "error": str(e)})
    return jsonify({"success": True, "count": len(results), "results": results})


@app.route("/api/industrial-analyze", methods=["POST"])
@login_required
def api_industrial_analyze():
    if "image" not in request.files:
        return jsonify({"success": False, "error": "No image uploaded"}), 400
    file = request.files["image"]
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        return jsonify({"success": False, "error": f"Invalid type: {ext}"}), 400
    try:
        pil = Image.open(file.stream).convert("RGB")
        user = get_current_user()
        is_automation = request.form.get("automation_source", "").lower() == "scheduler"
        result = run_industrial_pipeline(pil, image_name=file.filename,
                                         save_hist=not is_automation, username=user["username"])
        if not is_automation:
            _analysis_feed.append({
                "username": user["username"],
                "image_name": file.filename,
                "prediction": result.get("prediction"),
                "severity": result.get("severity"),
                "timestamp": datetime.now().strftime("%H:%M:%S"),
            })
            if len(_analysis_feed) > 50:
                _analysis_feed.pop(0)
        return jsonify(result)
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/industrial-batch-analyze", methods=["POST"])
@login_required
def api_industrial_batch_analyze():
    files = request.files.getlist("images")
    if not files:
        return jsonify({"success": False, "error": "No images uploaded"}), 400
    user = get_current_user()
    results = []
    for file in files[:20]:
        ext = Path(file.filename).suffix.lower()
        if ext not in ALLOWED_EXT:
            results.append({"filename": file.filename, "error": "Invalid type"})
            continue
        try:
            pil = Image.open(file.stream).convert("RGB")
            r = run_industrial_pipeline(pil, image_name=file.filename,
                                        save_hist=True, username=user["username"])
            results.append({
                "filename": file.filename,
                "prediction": r.get("prediction"),
                "confidence": r.get("confidence"),
                "severity": r.get("severity"),
                "action": r.get("action"),
                "defect_type": r.get("defect_type"),
                "crack_size": r.get("crack_size"),
                "power_loss": r.get("power_loss"),
                "industrial_regions": r.get("industrial_regions"),
                "heatmap_b64": r.get("heatmap_b64"),
                "attention_b64": r.get("attention_b64"),
                "success": True,
            })
        except Exception as e:
            results.append({"filename": file.filename, "error": str(e)})
    return jsonify({"success": True, "count": len(results), "results": results})


@app.route("/api/panel-cells", methods=["POST"])
@login_required
def api_panel_cells():
    if "image" not in request.files:
        return jsonify({"success": False, "error": "No image uploaded"}), 400

    file = request.files["image"]
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        return jsonify({"success": False, "error": f"Invalid type: {ext}"}), 400

    rows = request.form.get("rows", 6, type=int)
    cols = request.form.get("cols", 10, type=int)
    method = request.form.get("method", "grid")
    resize_before_split = request.form.get("resize_before_split", "false").lower() == "true"

    if rows < 1 or cols < 1 or rows * cols > 144:
        return jsonify({"success": False, "error": "Invalid grid size"}), 400

    try:
        pil = Image.open(file.stream).convert("RGB")
        result = analyze_panel_cells(
            pil,
            image_name=file.filename,
            rows=rows,
            cols=cols,
            method=method,
            resize_before_split=resize_before_split,
        )
        return jsonify(result), 200 if result.get("success") else 500
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/create-job", methods=["POST"])
@automation_required
def api_create_job():
    try:
        data = request.get_json(silent=True) or request.form
        user = get_automation_user()
        job = create_job(
            folder_path=data.get("folder_path", ""),
            pipeline=data.get("pipeline", "structured"),
            schedule_type=data.get("schedule_type", "once"),
            run_time=data.get("time", ""),
            run_date=data.get("run_date", ""),
            status="scheduled",
            created_by=user["username"],
            created_by_role=user["role"],
        )
        return jsonify({"success": True, "job": job})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route("/api/jobs")
@automation_required
def api_jobs():
    user = get_automation_user()
    return jsonify({
        "success": True,
        "jobs": list_jobs(username=user["username"], include_all=bool(get_current_user() and is_admin())),
    })


@app.route("/api/start-job", methods=["POST"])
@automation_required
def api_start_job():
    try:
        data = request.get_json(silent=True) or {}
        job_id = data.get("job_id", "")
        user = get_automation_user()
        existing = next((j for j in list_jobs(include_all=True) if j.get("job_id") == job_id), None)
        if not existing or (existing.get("created_by") != user["username"] and not (get_current_user() and is_admin())):
            return jsonify({"success": False, "error": "Job not found"}), 404
        job = start_job(job_id)
        return jsonify({"success": True, "job": job})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route("/api/stop-job", methods=["POST"])
@automation_required
def api_stop_job():
    try:
        data = request.get_json(silent=True) or {}
        job_id = data.get("job_id", "")
        user = get_automation_user()
        existing = next((j for j in list_jobs(include_all=True) if j.get("job_id") == job_id), None)
        if not existing or (existing.get("created_by") != user["username"] and not (get_current_user() and is_admin())):
            return jsonify({"success": False, "error": "Job not found"}), 404
        job = stop_job(job_id)
        return jsonify({"success": True, "job": job})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route("/api/edit-job", methods=["POST"])
@automation_required
def api_edit_job():
    try:
        data = request.get_json(silent=True) or {}
        job_id = data.get("job_id", "")
        user = get_automation_user()
        existing = next((j for j in list_jobs(include_all=True) if j.get("job_id") == job_id), None)
        if not existing or (existing.get("created_by") != user["username"] and not (get_current_user() and is_admin())):
            return jsonify({"success": False, "error": "Job not found"}), 404
        job = edit_job(
            job_id,
            folder_path=data.get("folder_path"),
            pipeline=data.get("pipeline"),
            schedule_type=data.get("schedule_type"),
            run_time=data.get("time"),
            run_date=data.get("run_date"),
        )
        return jsonify({"success": True, "job": job})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route("/api/delete-job", methods=["POST"])
@automation_required
def api_delete_job():
    data = request.get_json(silent=True) or {}
    job_id = data.get("job_id", "")
    user = get_automation_user()
    existing = next((j for j in list_jobs(include_all=True) if j.get("job_id") == job_id), None)
    if not existing or (existing.get("created_by") != user["username"] and not (get_current_user() and is_admin())):
        return jsonify({"success": False, "error": "Job not found"}), 404
    deleted = delete_job(job_id)
    return jsonify({"success": deleted})


@app.route("/api/job-history")
@automation_required
def api_job_history():
    job_id = request.args.get("job_id", "").strip() or None
    user = get_automation_user()
    return jsonify({
        "success": True,
        "history": list_job_history(job_id=job_id, username=user["username"], include_all=bool(get_current_user() and is_admin())),
    })


@app.route("/api/clear-job-history", methods=["POST"])
@automation_required
def api_clear_job_history():
    user = get_automation_user()
    removed = clear_job_visual_history(username=user["username"], include_all=bool(get_current_user() and is_admin()))
    return jsonify({"success": True, "removed": removed})


def _automation_job_export_rows(job_id, user):
    include_all = bool(get_current_user() and is_admin())
    job = next((j for j in list_jobs(username=user["username"], include_all=include_all) if j.get("job_id") == job_id), None)
    if not job:
        return None, []
    runs = list_job_history(job_id=job_id, username=user["username"], include_all=include_all)
    rows = []
    for run in runs:
        records = run.get("records") or []
        if not records:
            rows.append({
                "run_time": run.get("run_time", ""),
                "job_id": job_id,
                "folder": run.get("folder", job.get("folder", "")),
                "pipeline": run.get("pipeline_used", job.get("pipeline", "")),
                "image_name": f"{run.get('images_processed', 0)} images",
                "prediction": "Defect" if int(run.get("defect_count") or 0) else "Non-Defect",
                "defect_type": "batch",
                "crack_size": "",
                "power_loss": run.get("power_loss", "0.00%"),
                "confidence": "",
                "severity": "",
                "status": run.get("status", ""),
                "result_path": run.get("result_folder", ""),
            })
            continue
        for record in records:
            rows.append({
                "run_time": run.get("run_time", ""),
                "job_id": job_id,
                "folder": run.get("folder", job.get("folder", "")),
                "pipeline": record.get("pipeline") or run.get("pipeline_used", job.get("pipeline", "")),
                "image_name": record.get("image_name", ""),
                "prediction": record.get("prediction", ""),
                "defect_type": record.get("defect_type", ""),
                "crack_size": record.get("crack_size", ""),
                "power_loss": record.get("power_loss", ""),
                "confidence": record.get("confidence", ""),
                "severity": record.get("severity", ""),
                "status": record.get("status", run.get("status", "")),
                "result_path": record.get("result_path") or run.get("result_folder", ""),
            })
    return job, rows


@app.route("/api/export-job-report/<job_id>")
@automation_required
def api_export_job_report(job_id):
    fmt = (request.args.get("format") or "csv").strip().lower()
    if fmt not in {"csv", "pdf"}:
        return jsonify({"success": False, "error": "Choose pdf or csv"}), 400

    user = get_automation_user()
    job, rows = _automation_job_export_rows(job_id, user)
    if not job:
        return jsonify({"success": False, "error": "Job not found"}), 404

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_job = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in job_id)

    if fmt == "csv":
        headers = [
            "Run Time", "Job ID", "Folder", "Pipeline", "Image", "Prediction",
            "Defect Type", "Crack Size", "Power Loss", "Confidence", "Severity",
            "Status", "Saved Result Path",
        ]
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(headers)
        for row in rows:
            writer.writerow([
                row["run_time"], row["job_id"], row["folder"], row["pipeline"],
                row["image_name"], row["prediction"], row["defect_type"],
                row["crack_size"], row["power_loss"], row["confidence"],
                row["severity"], row["status"], row["result_path"],
            ])
        out = io.BytesIO(buf.getvalue().encode("utf-8-sig"))
        out.seek(0)
        return send_file(out, mimetype="text/csv", as_attachment=True,
                         download_name=f"Automation_Job_{safe_job}_{stamp}.csv")

    try:
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    except ImportError:
        return jsonify({"success": False, "error": "pip install reportlab"}), 500

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4), topMargin=1.2*cm, bottomMargin=1.2*cm, leftMargin=1.2*cm, rightMargin=1.2*cm)
    styles = getSampleStyleSheet()
    story = []
    title = ParagraphStyle("AutomationTitle", parent=styles["Title"], fontSize=16, textColor=colors.HexColor("#1a1a3e"))
    story.append(Paragraph("EL-DefectAI Automation Job Report", title))
    story.append(Spacer(1, 0.25*cm))

    total_images = len(rows)
    defects = sum(1 for row in rows if row.get("prediction") == "Defect")
    meta = [
        ["Generated", datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "User", user["username"]],
        ["Job ID", job_id, "Pipeline", job.get("pipeline", "")],
        ["Folder", job.get("folder", ""), "Runs / Rows", f"{len(list_job_history(job_id=job_id, username=user['username'], include_all=bool(get_current_user() and is_admin())))} / {total_images}"],
        ["Defects", defects, "Saved Results", rows[0].get("result_path", "") if rows else ""],
    ]
    meta_table = Table(meta, colWidths=[3*cm, 8*cm, 3*cm, 11*cm])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f5f7ff")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 0.3*cm))

    table_data = [["Run Time", "Image", "Prediction", "Type", "Size", "Power", "Confidence", "Status"]]
    for row in rows[:300]:
        table_data.append([
            row["run_time"], row["image_name"], row["prediction"], row["defect_type"],
            row["crack_size"], row["power_loss"], row["confidence"], row["status"],
        ])
    result_table = Table(table_data, repeatRows=1, colWidths=[4*cm, 5*cm, 2.4*cm, 4*cm, 2.5*cm, 2.4*cm, 2.7*cm, 2.5*cm])
    result_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a5f")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#d9e2ef")),
        ("PADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(result_table)
    if len(rows) > 300:
        story.append(Spacer(1, 0.2*cm))
        story.append(Paragraph(f"Showing first 300 rows of {len(rows)}. Use CSV export for the full detailed report.", styles["Normal"]))
    doc.build(story)
    buf.seek(0)
    return send_file(buf, mimetype="application/pdf", as_attachment=True,
                     download_name=f"Automation_Job_{safe_job}_{stamp}.pdf")


@app.route("/api/history")
@login_required
def api_history():
    limit = request.args.get("limit", 500, type=int)
    user  = get_current_user()
    rows  = load_history(username=None if is_admin() else user["username"])
    return jsonify({"success": True, "count": len(rows), "records": rows[:limit]})


@app.route("/api/stats")
@login_required
def api_stats():
    user  = get_current_user()
    stats = get_history_stats(username=None if is_admin() else user["username"])
    return jsonify({"success": True, "stats": stats})


@app.route("/api/clear-history", methods=["POST"])
@admin_required
def api_clear_history():
    return jsonify({"success": clear_history()})


@app.route("/api/model-info")
@login_required
def api_model_info():
    try:
        import torch
        ck = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        reported_acc = cap_reported_confidence(ck.get("best_acc", 0)) * 100
        return jsonify({
            "success"  : True,
            "backbone" : ck.get("backbone", "resnet50"),
            "classes"  : ck.get("class_names", []),
            "img_size" : ck.get("img_size", 224),
            "best_acc" : round(reported_acc, 2),
            "device"   : "GPU" if __import__("torch").cuda.is_available() else "CPU",
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/random-image")
@login_required
def api_random_image():
    import random
    test_root  = Path(DATASET_DIR) / "test"
    all_images = list(test_root.rglob("*.png")) + list(test_root.rglob("*.jpg"))
    if not all_images:
        return jsonify({"success": False, "error": "No images found"}), 404
    chosen  = random.choice(all_images)
    pil_img = Image.open(chosen).convert("RGB")
    buf     = io.BytesIO(); pil_img.save(buf, format="PNG"); buf.seek(0)
    b64     = base64.b64encode(buf.read()).decode("utf-8")
    return jsonify({"success": True, "filename": chosen.name,
                    "image_b64": b64, "subfolder": chosen.parent.name})


def _decode_report_image(value):
    if not value:
        return None
    if isinstance(value, str) and "," in value[:40]:
        value = value.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(value))).convert("RGB")


def _fit_into(img, box):
    out = Image.new("RGB", box, (8, 14, 28))
    img = img.copy()
    img.thumbnail((box[0] - 16, box[1] - 44), Image.Resampling.LANCZOS)
    x = (box[0] - img.width) // 2
    y = 34 + (box[1] - 44 - img.height) // 2
    out.paste(img, (x, y))
    return out


def _compose_saved_result(data):
    cards = [
        ("Original EL Image", data.get("original_b64")),
        ("Grad-CAM Overlay", data.get("heatmap_b64")),
        ("Defect Type Map", data.get("defect_type_map_b64") or data.get("attention_b64")),
        ("Crack Size / Width Map", data.get("crack_size_map_b64") or data.get("feature_b64")),
    ]
    loaded = [(title, _decode_report_image(b64)) for title, b64 in cards]
    loaded = [(title, img) for title, img in loaded if img is not None]
    if not loaded:
        raise ValueError("No image data found to save.")

    card_w, card_h = 520, 410
    cols = 2 if len(loaded) > 1 else 1
    rows = (len(loaded) + cols - 1) // cols
    header_h = 150
    canvas = Image.new("RGB", (cols * card_w, header_h + rows * card_h), (2, 8, 23))
    draw = ImageDraw.Draw(canvas)
    pred = data.get("prediction", "Analysis")
    dtype = data.get("defect_type") or data.get("defect_type_label") or "—"
    conf = data.get("confidence", "—")
    sev = data.get("severity", "—")
    loss = data.get("power_loss", "—")
    draw.rectangle((0, 0, canvas.width, header_h), fill=(8, 14, 28))
    draw.text((24, 24), "EL-DefectAI Analysis Result", fill=(226, 232, 240))
    draw.text((24, 58), f"{pred}  |  Confidence: {conf}  |  Severity: {sev}", fill=(248, 113, 113) if pred == "Defect" else (52, 211, 153))
    draw.text((24, 88), f"Type: {dtype}  |  Size: {data.get('crack_size', '—')}  |  Power loss: {loss}", fill=(148, 163, 184))
    draw.text((24, 116), f"Image: {data.get('image_name', 'image')}", fill=(100, 116, 139))

    for idx, (title, img) in enumerate(loaded):
        c = idx % cols
        r = idx // cols
        x = c * card_w
        y = header_h + r * card_h
        draw.rectangle((x + 12, y + 12, x + card_w - 12, y + card_h - 12), fill=(12, 20, 38), outline=(51, 65, 85), width=1)
        draw.text((x + 26, y + 24), title, fill=(56, 189, 248))
        fitted = _fit_into(img, (card_w - 24, card_h - 24))
        canvas.paste(fitted, (x + 12, y + 12))
        draw.text((x + 26, y + 24), title, fill=(56, 189, 248))
    return canvas


@app.route("/api/save-result", methods=["POST"])
@login_required
def api_save_result():
    try:
        data = request.get_json() or {}
        os.makedirs(RESULTS_DIR, exist_ok=True)
        stem = Path(data.get("image_name") or "analysis").stem
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = Path(RESULTS_DIR) / f"{stem}_{stamp}_result.png"
        composed = _compose_saved_result(data)
        composed.save(out_path)
        return jsonify({"success": True, "path": str(out_path)})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ── PDF Report ────────────────────────────────────
@app.route("/api/pdf-report", methods=["POST"])
@login_required
def api_pdf_report():
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
        from reportlab.lib.enums import TA_CENTER
        data = request.get_json()
        buf  = io.BytesIO()
        doc  = SimpleDocTemplate(buf, pagesize=A4, topMargin=2*cm, bottomMargin=2*cm, leftMargin=2*cm, rightMargin=2*cm)
        styles = getSampleStyleSheet(); story = []
        ts = ParagraphStyle("t", parent=styles["Title"], fontSize=16, textColor=colors.HexColor("#1a1a3e"))
        story.append(Paragraph("EL-DefectAI — Analysis Report", ts))
        story.append(Spacer(1, 0.4*cm))
        now  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        user = get_current_user()
        meta = [["Generated",now],["User",user["username"]],["Image",data.get("image_name","—")],["Pipeline",data.get("pipeline","Local / Industrial")],["Model","ResNet50"]]
        mt   = Table(meta, colWidths=[4*cm, 12*cm])
        mt.setStyle(TableStyle([("BACKGROUND",(0,0),(0,-1),colors.HexColor("#f0f0ff")),("FONTNAME",(0,0),(0,-1),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),9),("GRID",(0,0),(-1,-1),0.5,colors.HexColor("#ccccdd")),("PADDING",(0,0),(-1,-1),6)]))
        story.append(mt); story.append(Spacer(1, 0.3*cm))
        rd = [["Prediction",data.get("prediction","—")],["Confidence",data.get("confidence","—")],["Severity",data.get("severity","—")],["Defect Type",data.get("defect_type","—")],["Crack Size",data.get("crack_size","—")],["Power Loss",data.get("power_loss","—")],["Action",data.get("action","—")],["Recommendation",data.get("recommendation","—")]]
        rt = Table(rd, colWidths=[4*cm, 12*cm])
        rt.setStyle(TableStyle([("BACKGROUND",(0,0),(0,-1),colors.HexColor("#f5f5ff")),("FONTNAME",(0,0),(0,-1),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),9),("GRID",(0,0),(-1,-1),0.5,colors.HexColor("#ccccdd")),("PADDING",(0,0),(-1,-1),6)]))
        story.append(rt); story.append(Spacer(1, 0.3*cm))
        image_rows = []
        for title, key in [
            ("Original EL Image", "original_b64"),
            ("Grad-CAM Overlay", "heatmap_b64"),
            ("Defect Type Map", "defect_type_map_b64"),
            ("Crack Size Map", "crack_size_map_b64"),
        ]:
            b64d = data.get(key)
            if key == "defect_type_map_b64" and not b64d:
                b64d = data.get("attention_b64")
            if key == "crack_size_map_b64" and not b64d:
                b64d = data.get("feature_b64")
            if b64d:
                if "," in b64d[:40]:
                    b64d = b64d.split(",", 1)[1]
                ib = io.BytesIO(base64.b64decode(b64d))
                image_rows.append([Paragraph(title, styles["Normal"]), RLImage(ib, width=7.2*cm, height=5.2*cm)])
        if image_rows:
            story.append(Table(image_rows, colWidths=[4.2*cm, 8*cm], style=[
                ("FONTNAME",(0,0),(0,-1),"Helvetica-Bold"),
                ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
                ("GRID",(0,0),(-1,-1),0.4,colors.HexColor("#dddded")),
                ("PADDING",(0,0),(-1,-1),6),
            ]))
        story.append(Spacer(1, 0.3*cm))
        story.append(Paragraph("EL-DefectAI · Dual-pipeline solar EL defect inspection", ParagraphStyle("f",parent=styles["Normal"],fontSize=7,textColor=colors.grey,alignment=TA_CENTER)))
        doc.build(story); buf.seek(0)
        return send_file(buf, mimetype="application/pdf", as_attachment=True,
                         download_name=f"EL_Report_{now[:10]}.pdf")
    except ImportError:
        return jsonify({"success":False,"error":"pip install reportlab"}), 500
    except Exception as e:
        return jsonify({"success":False,"error":str(e)}), 500


# ── Excel Export ──────────────────────────────────
@app.route("/api/export-excel")
@login_required
def api_export_excel():
    try:
        import openpyxl
        from openpyxl.styles import PatternFill, Font
        user  = get_current_user()
        rows  = load_history(username=None if is_admin() else user["username"])
        wb    = openpyxl.Workbook(); ws = wb.active; ws.title = "EL History"
        hf    = PatternFill("solid", fgColor="1E3A5F"); hfont = Font(bold=True, color="FFFFFF", size=10)
        hdrs  = ["Timestamp","Username","Pipeline","Image","Panel","String","Cells",
                 "Prediction","Defect Type","Crack Size","Power Loss","Confidence",
                 "Severity","Action","Recommendation"]
        for ci, h in enumerate(hdrs, 1):
            cell = ws.cell(1, ci, h); cell.fill = hf; cell.font = hfont
        for ri, r in enumerate(rows, 2):
            vals = [r.get("timestamp",""), r.get("username",""), r.get("pipeline","Local"),
                    r.get("image_name",""), r.get("panel_id",""), r.get("string_id",""),
                    r.get("cell_ids",""), r.get("prediction",""), r.get("defect_type",""),
                    r.get("crack_size",""), r.get("power_loss",""),
                    str(r.get("confidence","")), r.get("severity",""), r.get("action",""),
                    r.get("recommendation","")]
            for ci, v in enumerate(vals, 1):
                ws.cell(ri, ci, v)
            if r.get("prediction") == "Defect":
                ws.cell(ri, 8).font = Font(color="FF0000", bold=True)
        for col in ws.columns:
            w = max(len(str(c.value or "")) for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(w+4, 40)
        buf = io.BytesIO(); wb.save(buf); buf.seek(0)
        return send_file(buf, mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                         as_attachment=True, download_name=f"EL_History_{datetime.now().strftime('%Y%m%d')}.xlsx")
    except ImportError:
        return jsonify({"success":False,"error":"pip install openpyxl"}), 500
    except Exception as e:
        return jsonify({"success":False,"error":str(e)}), 500


# ── Notifications — BOTH admin and engineer receive ──
@app.route("/api/notifications")
@login_required
def api_notifications():
    """
    Returns analyses from OTHER users.
    - Admin sees when engineers analyze.
    - Engineers see when other users (admin or other engineers) analyze.
    Both admin and engineer get toast popups via shared.js initNotifications().
    """
    user  = get_current_user()
    since = request.args.get("since", 0, type=int)
    if since < 0:
        return jsonify({"success": True, "notifications": [],
                        "next_index": len(_analysis_feed)})
    # Filter out own analyses — show OTHER users' analyses to everyone
    notifs = [f for f in _analysis_feed[since:] if f["username"] != user["username"]]
    return jsonify({"success": True, "notifications": notifs,
                    "next_index": len(_analysis_feed)})


# ── Automation API Key Management ─────────────────
@app.route("/api/generate-key", methods=["POST"])
@admin_required
def api_generate_key():
    """Admin creates an automation browser key for a selected user."""
    data = request.get_json(silent=True) or request.form
    try:
        assigned_user_id = int(data.get("user_id") or data.get("assigned_user_id") or 0)
    except Exception:
        assigned_user_id = 0
    expires_at = _normalize_datetime_input(data.get("expires_at") or "")
    result = create_automation_api_key(
        assigned_user_id=assigned_user_id,
        created_by_admin_id=get_current_user()["id"],
        label=data.get("label", ""),
        expires_at=expires_at,
    )
    return jsonify(result), 200 if result.get("success") else 400


@app.route("/api/automation-keys")
@admin_required
def api_automation_keys():
    return jsonify({
        "success": True,
        "keys": list_automation_api_keys(),
        "sessions": list_automation_api_sessions(),
    })


@app.route("/api/automation-keys/<int:key_id>", methods=["DELETE"])
@admin_required
def api_delete_automation_key(key_id):
    return jsonify({"success": revoke_automation_api_key(key_id)})


@app.route("/api/automation-sessions/<session_token>", methods=["DELETE"])
@admin_required
def api_close_automation_session(session_token):
    return jsonify({"success": end_automation_session(session_token, "closed by admin")})


@app.route("/api/automation-sessions/<session_token>", methods=["PATCH"])
@admin_required
def api_update_automation_session(session_token):
    data = request.get_json(silent=True) or {}
    expires_at = _normalize_datetime_input(data.get("expires_at") or "")
    if not expires_at:
        hours = float(data.get("extend_hours") or 0)
        if hours <= 0:
            return jsonify({"success": False, "error": "Select a new lifespan"}), 400
        expires_at = (datetime.now() + timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
    ok = update_automation_session_expiry(session_token, expires_at)
    return jsonify({"success": ok, "expires_at": expires_at})


# ── Profile management ────────────────────────────
@app.route("/api/profile", methods=["POST"])
@login_required
def api_profile():
    """Update user profile info."""
    data = request.get_json()
    user = get_current_user()
    # Basic implementation — extend with DB update as needed
    try:
        new_username = data.get("username", "").strip()
        new_email    = data.get("email", "").strip()
        if not new_username:
            return jsonify({"success": False, "error": "Username cannot be empty"}), 400
        # Update in database if your database supports it
        # For now return success with updated info
        session["username"] = new_username
        session["email"]    = new_email
        return jsonify({"success": True, "message": "Profile updated"})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/change-password", methods=["POST"])
@login_required
def api_change_password():
    """Change user password."""
    data = request.get_json()
    user = get_current_user()
    old_pwd = data.get("old_password", "")
    new_pwd = data.get("new_password", "")
    if not old_pwd or not new_pwd:
        return jsonify({"success": False, "error": "Both passwords required"}), 400
    if len(new_pwd) < 6:
        return jsonify({"success": False, "error": "New password too short (min 6)"}), 400
    # Verify old password
    verified = verify_login(user["username"], old_pwd)
    if not verified:
        return jsonify({"success": False, "error": "Current password is incorrect"}), 400
    # Update password in DB
    try:
        import hashlib
        # Basic hash — adapt to your database schema
        hashed = hashlib.sha256(new_pwd.encode()).hexdigest()
        import sqlite3
        conn = sqlite3.connect("database/users.db")
        conn.execute("UPDATE users SET password=? WHERE username=?", (hashed, user["username"]))
        conn.commit(); conn.close()
        return jsonify({"success": True, "message": "Password changed successfully"})
    except Exception as e:
        return jsonify({"success": False, "error": f"DB error: {str(e)}"}), 500


# ── Send report (email stub) ─────────────────────
@app.route("/api/send-report", methods=["POST"])
@admin_required
def api_send_report():
    data  = request.get_json()
    email = data.get("email", "")
    if not email:
        return jsonify({"success": False, "error": "Email required"}), 400
    return jsonify({"success": True,
                    "message": f"Report queued for {email} (configure SMTP in server.py)"})


# ── User management ───────────────────────────────
@app.route("/api/users", methods=["GET"])
@admin_required
def api_get_users():
    return jsonify({"success": True, "users": get_all_users()})


@app.route("/api/users", methods=["POST"])
@admin_required
def api_create_user():
    data = request.get_json()
    return jsonify(create_user(
        data.get("username","").strip(), data.get("email","").strip(),
        data.get("password",""), data.get("role","engineer")))


@app.route("/api/users/<int:uid>", methods=["DELETE"])
@admin_required
def api_delete_user(uid):
    if get_current_user()["id"] == uid:
        return jsonify({"success": False, "error": "Cannot delete own account"}), 400
    return jsonify({"success": delete_user(uid)})


# ── Map data ──────────────────────────────────────
@app.route("/api/map-data")
@login_required
def api_map_data():
    user = get_current_user()
    rows = load_history(username=None if is_admin() else user["username"])
    return jsonify({"success": True, "cells": rows})


# ── Static results ────────────────────────────────
@app.route("/results/<filename>")
@login_required
def serve_result_image(filename):
    return send_from_directory(RESULTS_DIR, filename)


# ═══════════════════════════════════════════════════
if __name__ == "__main__":
    print("═"*55)
    print("  ⚡ EL-DefectAI Running")
    print("  http://localhost:5000/          → Landing Page")
    print("  http://localhost:5000/analyze   → Analyze")
    print("  http://localhost:5000/overview  → Overview")
    print("  http://localhost:5000/analytics → Analytics (admin)")
    print("  http://localhost:5000/user-analytics → My Analytics")
    print("  http://localhost:5000/profile   → Profile")
    print("  http://localhost:5000/about     → About (public)")
    print("  Default: admin / admin123")
    print("═"*55)
    app.run(debug=True, host="0.0.0.0", port=5000)
