import io
import json
import base64
import re
import threading
import time as time_module
import uuid
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image, ImageDraw
from werkzeug.datastructures import FileStorage

try:
    import schedule
except ImportError:  # Keeps the app importable until requirements are installed.
    schedule = None


DATA_FILE = Path("database") / "jobs.json"
GRID_ROOT = Path("dataset") / "Grid Images"
AUTOMATION_RESULTS_ROOT = Path("Results") / "automation"
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VISUAL_RUN_LIMIT = 3

_lock = threading.RLock()
_thread = None
_started = False
_flask_app = None


def _empty_store():
    return {"jobs": [], "history": []}


def _load_store():
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_FILE.exists():
        return _empty_store()
    try:
        with DATA_FILE.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return {
            "jobs": data.get("jobs", []),
            "history": data.get("history", []),
        }
    except Exception:
        return _empty_store()


def _save_store(data):
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    for idx, row in enumerate(data.get("history", [])):
        visuals = row.get("visualizations") or []
        if idx >= VISUAL_RUN_LIMIT:
            row["visualizations"] = []
            continue
        row["visualizations"] = [v for v in visuals if v.get("prediction") == "Defect" or v.get("is_defect")]
    tmp = DATA_FILE.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    tmp.replace(DATA_FILE)


def _normalize_pipeline(value):
    pipeline = (value or "").strip().lower()
    if pipeline in {"structured", "local", "grid"}:
        return "structured"
    if pipeline == "industrial":
        return "industrial"
    raise ValueError("Pipeline must be structured or industrial")


def _validate_folder(folder_path):
    root = GRID_ROOT.resolve()
    folder = Path(folder_path)
    if not folder.is_absolute():
        folder = Path(folder_path)
    folder = folder.resolve()
    if not folder.exists() or not folder.is_dir():
        raise ValueError("Selected folder does not exist")
    if root not in folder.parents and folder != root:
        raise ValueError("Folder must be inside dataset/Grid Images")
    return str(folder)


def list_dataset_batches():
    if not GRID_ROOT.exists():
        return []
    batches = []
    for folder in sorted(p for p in GRID_ROOT.iterdir() if p.is_dir()):
        image_count = sum(1 for p in folder.iterdir() if p.suffix.lower() in ALLOWED_EXT)
        batches.append({
            "name": folder.name,
            "path": str(folder),
            "image_count": image_count,
        })
    return batches


def list_jobs(username=None, include_all=False):
    with _lock:
        jobs = list(_load_store()["jobs"])
    if username and not include_all:
        jobs = [job for job in jobs if job.get("created_by", "automation") == username]
    return jobs


def list_history(job_id=None, username=None, include_all=False):
    with _lock:
        history = list(_load_store()["history"])
    if job_id:
        history = [row for row in history if row.get("job_id") == job_id]
    if username and not include_all:
        history = [row for row in history if row.get("created_by", "automation") == username]
    return history


def clear_visual_history(username=None, include_all=False):
    with _lock:
        data = _load_store()
        removed = 0
        for row in data["history"]:
            if username and not include_all and row.get("created_by", "automation") != username:
                continue
            removed += len(row.get("visualizations") or [])
            row["visualizations"] = []
        _save_store(data)
    return removed


def _find_job(data, job_id):
    for job in data["jobs"]:
        if job.get("job_id") == job_id:
            return job
    return None


def _normalize_run_date(schedule_type, run_date):
    run_date = str(run_date or "").strip()
    if schedule_type != "once":
        return ""
    if not run_date:
        raise ValueError("Date is required for once schedules")
    try:
        datetime.strptime(run_date, "%Y-%m-%d")
    except Exception:
        raise ValueError("Date must use YYYY-MM-DD format")
    return run_date


def _validate_future_once(schedule_type, run_date, run_time):
    if schedule_type != "once":
        return run_time, run_date
    try:
        scheduled_at = datetime.strptime(f"{run_date} {run_time}", "%Y-%m-%d %H:%M")
    except Exception:
        raise ValueError("Select a valid date and time")
    now = datetime.now()
    if scheduled_at <= now:
        if run_date == now.strftime("%Y-%m-%d") and (now - scheduled_at).total_seconds() <= 60:
            scheduled_at = now + timedelta(minutes=1)
            return scheduled_at.strftime("%H:%M"), scheduled_at.strftime("%Y-%m-%d")
        raise ValueError("Once schedules must be in the future")
    return run_time, run_date


def create_job(folder_path, pipeline, schedule_type, run_time, run_date="", status="scheduled",
               created_by="automation", created_by_role="engineer"):
    pipeline = _normalize_pipeline(pipeline)
    folder_path = _validate_folder(folder_path)
    schedule_type = (schedule_type or "once").strip().lower().replace("_", "-")
    if schedule_type not in {"once", "daily", "every-hours"}:
        raise ValueError("Schedule type must be once, daily, or every-hours")

    run_time = str(run_time or "").strip()
    if schedule_type in {"once", "daily"} and not run_time:
        raise ValueError("Time is required for once and daily schedules")
    if schedule_type == "every-hours":
        hours = int(float(run_time or "0"))
        if hours < 1:
            raise ValueError("Every X hours must be at least 1")
        run_time = str(hours)
    run_date = _normalize_run_date(schedule_type, run_date)
    run_time, run_date = _validate_future_once(schedule_type, run_date, run_time)

    job = {
        "job_id": uuid.uuid4().hex[:10],
        "folder_path": folder_path,
        "folder": Path(folder_path).name,
        "pipeline": pipeline,
        "schedule_type": schedule_type,
        "time": run_time,
        "date": run_date,
        "status": status,
        "last_run": "",
        "power_loss": "0.00%",
        "progress": {
            "processed": 0,
            "total": 0,
            "percent": 0,
            "current_image": "",
            "eta_seconds": None,
            "started_at": "",
            "finished_at": "",
        },
        "created_by": created_by or "automation",
        "created_by_role": created_by_role or "engineer",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    with _lock:
        data = _load_store()
        data["jobs"].append(job)
        _save_store(data)
    if status in {"scheduled", "running"}:
        schedule_job(job)
    return job


def update_job_status(job_id, status):
    with _lock:
        data = _load_store()
        job = _find_job(data, job_id)
        if not job:
            raise ValueError("Job not found")
        job["status"] = status
        _save_store(data)
    return job


def start_job(job_id):
    job = update_job_status(job_id, "scheduled")
    schedule_job(job)
    return job


def edit_job(job_id, folder_path=None, pipeline=None, schedule_type=None, run_time=None, run_date=None):
    with _lock:
        data = _load_store()
        job = _find_job(data, job_id)
        if not job:
            raise ValueError("Job not found")
        if job.get("status") == "running":
            raise ValueError("Running jobs cannot be edited. Stop the job first.")

        if folder_path:
            job["folder_path"] = _validate_folder(folder_path)
            job["folder"] = Path(job["folder_path"]).name
        if pipeline:
            job["pipeline"] = _normalize_pipeline(pipeline)
        if schedule_type:
            normalized = schedule_type.strip().lower().replace("_", "-")
            if normalized not in {"once", "daily", "every-hours"}:
                raise ValueError("Schedule type must be once, daily, or every-hours")
            job["schedule_type"] = normalized
        if run_time is not None:
            value = str(run_time or "").strip()
            if job["schedule_type"] in {"once", "daily"} and not value:
                raise ValueError("Time is required for once and daily schedules")
            if job["schedule_type"] == "every-hours":
                hours = int(float(value or "0"))
                if hours < 1:
                    raise ValueError("Every X hours must be at least 1")
                value = str(hours)
            job["time"] = value
        if run_date is not None:
            job["date"] = _normalize_run_date(job["schedule_type"], run_date)
        elif job["schedule_type"] == "once":
            job["date"] = _normalize_run_date(job["schedule_type"], job.get("date"))
        else:
            job["date"] = ""
        job["time"], job["date"] = _validate_future_once(
            job["schedule_type"], job.get("date", ""), job.get("time", "")
        )
        job["status"] = "scheduled"
        _save_store(data)
    schedule_job(job)
    return job


def stop_job(job_id):
    if schedule:
        schedule.clear(job_id)
    return update_job_status(job_id, "stopped")


def delete_job(job_id):
    if schedule:
        schedule.clear(job_id)
    with _lock:
        data = _load_store()
        before = len(data["jobs"])
        data["jobs"] = [job for job in data["jobs"] if job.get("job_id") != job_id]
        _save_store(data)
    return len(data["jobs"]) < before


def _is_defect_result(result):
    return bool(result.get("is_defect")) or result.get("prediction") == "Defect"


def _parse_percent(value):
    try:
        return float(str(value or "0").replace("%", "").strip())
    except Exception:
        return 0.0


def _safe_path_part(value, fallback="item"):
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "").strip()).strip("._-")
    return value[:80] or fallback


def _run_results_dir(job, run_id, started_at):
    username = _safe_path_part(job.get("created_by"), "automation")
    job_part = _safe_path_part(f"{job.get('job_id', 'job')}_{job.get('folder', 'folder')}", "job")
    stamp = started_at.strftime("%Y%m%d_%H%M%S")
    out_dir = AUTOMATION_RESULTS_ROOT / username / job_part / f"{stamp}_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _decode_result_image(value):
    if not value:
        return None
    try:
        if isinstance(value, str) and "," in value[:60]:
            value = value.split(",", 1)[1]
        return Image.open(io.BytesIO(base64.b64decode(value))).convert("RGB")
    except Exception:
        return None


def _fit_result_image(img, box):
    out = Image.new("RGB", box, (8, 14, 28))
    img = img.copy()
    img.thumbnail((box[0] - 16, box[1] - 44), Image.Resampling.LANCZOS)
    x = (box[0] - img.width) // 2
    y = 34 + (box[1] - 44 - img.height) // 2
    out.paste(img, (x, y))
    return out


def _compose_automation_result(result):
    cards = [
        ("Original EL Image", result.get("original_b64")),
        ("Grad-CAM Overlay", result.get("heatmap_b64")),
        ("Defect Type Map", result.get("defect_type_map_b64") or result.get("attention_b64")),
        ("Crack Size / Width Map", result.get("crack_size_map_b64") or result.get("feature_b64")),
    ]
    loaded = [(title, _decode_result_image(b64)) for title, b64 in cards]
    loaded = [(title, img) for title, img in loaded if img is not None]
    if not loaded:
        return None

    card_w, card_h = 420, 330
    cols = 2 if len(loaded) > 1 else 1
    rows = (len(loaded) + cols - 1) // cols
    header_h = 150
    canvas = Image.new("RGB", (cols * card_w, header_h + rows * card_h), (2, 8, 23))
    draw = ImageDraw.Draw(canvas)
    pred = result.get("prediction", "Analysis")
    accent = (248, 113, 113) if pred == "Defect" else (52, 211, 153)
    draw.rectangle((0, 0, canvas.width, header_h), fill=(8, 14, 28))
    draw.text((24, 24), "EL-DefectAI Automation Result", fill=(226, 232, 240))
    draw.text((24, 58), f"{pred}  |  Confidence: {result.get('confidence', '-')}  |  Severity: {result.get('severity', '-')}", fill=accent)
    draw.text((24, 88), f"Type: {result.get('defect_type') or '-'}  |  Size: {result.get('crack_size', '-')}  |  Power loss: {result.get('power_loss', '-')}", fill=(148, 163, 184))
    draw.text((24, 116), f"Image: {result.get('image_name', 'image')}", fill=(100, 116, 139))

    for idx, (title, img) in enumerate(loaded):
        c = idx % cols
        r = idx // cols
        x = c * card_w
        y = header_h + r * card_h
        draw.rectangle((x + 12, y + 12, x + card_w - 12, y + card_h - 12), fill=(12, 20, 38), outline=(51, 65, 85), width=1)
        fitted = _fit_result_image(img, (card_w - 24, card_h - 24))
        canvas.paste(fitted, (x + 12, y + 12))
        draw.text((x + 26, y + 24), title, fill=(56, 189, 248))
    return canvas


def _save_automation_result_image(result, image_path, run_dir, sequence):
    composed = _compose_automation_result(result)
    if composed is None:
        return ""
    stem = _safe_path_part(Path(result.get("image_name") or image_path.name).stem, f"image_{sequence:04d}")
    out_path = run_dir / f"{sequence:04d}_{stem}_result.png"
    composed.save(out_path, optimize=False, compress_level=1)
    return str(out_path)


def _write_run_manifest(run_dir, history_row):
    manifest = {
        key: value for key, value in history_row.items()
        if key not in {"visualizations"}
    }
    with (run_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def _visual_snapshot(result):
    return {
        "image_name": result.get("image_name", ""),
        "prediction": result.get("prediction", ""),
        "is_defect": bool(result.get("is_defect")) or result.get("prediction") == "Defect",
        "defect_type": result.get("defect_type", ""),
        "crack_size": result.get("crack_size", ""),
        "power_loss": result.get("power_loss", "0.00%"),
        "original_b64": result.get("original_b64", ""),
        "heatmap_b64": result.get("heatmap_b64", ""),
        "defect_map_b64": result.get("defect_type_map_b64") or result.get("attention_b64", ""),
        "crack_map_b64": result.get("crack_size_map_b64") or result.get("feature_b64", ""),
    }


def _automation_record(result, image_path, pipeline, job, result_path=""):
    endpoint = "/api/analyze" if pipeline == "structured" else "/api/industrial-analyze"
    return {
        "endpoint": endpoint,
        "username": job.get("created_by", "automation"),
        "image_name": result.get("image_name") or image_path.name,
        "pipeline": pipeline,
        "prediction": result.get("prediction", ""),
        "is_defect": bool(result.get("is_defect")) or result.get("prediction") == "Defect",
        "severity": result.get("severity", ""),
        "defect_type": result.get("defect_type", ""),
        "crack_size": result.get("crack_size", ""),
        "power_loss": result.get("power_loss", "0.00%"),
        "confidence": result.get("confidence", ""),
        "result_path": result_path,
        "status": "success",
    }


def _write_job_and_history(job_id, history_row=None):
    with _lock:
        data = _load_store()
        job = _find_job(data, job_id)
        if history_row:
            data["history"] = [row for row in data["history"] if row.get("run_id") != history_row["run_id"]]
            data["history"].insert(0, history_row)
            data["history"] = data["history"][:500]
        _save_store(data)
        return job


def _call_internal_api(image_path, pipeline, job):
    if _flask_app is None:
        raise RuntimeError("Scheduler has not been initialized with the Flask app")

    endpoint = "/api/analyze" if pipeline == "structured" else "/api/industrial-analyze"
    with image_path.open("rb") as fh:
        storage = FileStorage(
            stream=io.BytesIO(fh.read()),
            filename=image_path.name,
            content_type="image/png",
        )
    with _flask_app.test_client() as client:
        with client.session_transaction() as sess:
            sess["user_id"] = 0
            sess["username"] = job.get("created_by") or "automation"
            sess["role"] = job.get("created_by_role") or "engineer"
            sess["email"] = f"{sess['username']}@localhost"
        response = client.post(
            endpoint,
            data={"image": storage, "automation_source": "scheduler"},
            content_type="multipart/form-data",
        )
        try:
            data = response.get_json() or {}
        except Exception:
            data = {}
    if response.status_code >= 400 or not data.get("success"):
        raise RuntimeError(data.get("error") or f"{endpoint} failed with HTTP {response.status_code}")
    return data


def run_job_now(job_id):
    with _lock:
        data = _load_store()
        job = _find_job(data, job_id)
        if not job:
            raise ValueError("Job not found")
        if job.get("status") == "stopped":
            return {"success": False, "error": "Job is stopped"}
        job["status"] = "running"
        job["progress"] = {
            "processed": 0,
            "total": 0,
            "percent": 0,
            "current_image": "",
            "eta_seconds": None,
            "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "finished_at": "",
        }
        _save_store(data)

    images = sorted(
        p for p in Path(job["folder_path"]).iterdir()
        if p.is_file() and p.suffix.lower() in ALLOWED_EXT
    )
    defect_count = 0
    processed = 0
    errors = []
    visualizations = []
    power_losses = []
    records = []
    run_id = uuid.uuid4().hex[:12]
    started_at = datetime.now()
    run_dir = _run_results_dir(job, run_id, started_at)
    history_row = {
        "run_id": run_id,
        "job_id": job_id,
        "run_time": started_at.strftime("%Y-%m-%d %H:%M:%S"),
        "status": "running",
        "images_processed": 0,
        "total_images": len(images),
        "progress_pct": 0,
        "current_image": "",
        "eta_seconds": None,
        "defect_count": 0,
        "power_loss": "0.00%",
        "pipeline_used": job["pipeline"],
        "folder": job.get("folder") or Path(job["folder_path"]).name,
        "source_folder": job.get("folder_path", ""),
        "result_folder": str(run_dir),
        "created_by": job.get("created_by", "automation"),
        "records": [],
        "visualizations": [],
        "errors": [],
    }
    _write_run_manifest(run_dir, history_row)
    _write_job_and_history(job_id, history_row)

    for image_path in images:
        with _lock:
            data = _load_store()
            current = _find_job(data, job_id)
            if current and current.get("status") == "stopped":
                history_row["status"] = "stopped"
                history_row["errors"] = errors[:10]
                _write_run_manifest(run_dir, history_row)
                _save_store(data)
                _write_job_and_history(job_id, history_row)
                return {"success": False, **history_row}
        try:
            history_row["current_image"] = image_path.name
            elapsed = max(0.1, (datetime.now() - started_at).total_seconds())
            if processed > 0:
                avg = elapsed / processed
                history_row["eta_seconds"] = int(avg * max(0, len(images) - processed))
            _write_job_and_history(job_id, history_row)

            result = _call_internal_api(image_path, job["pipeline"], job)
            processed += 1
            power_losses.append(_parse_percent(result.get("power_loss")))
            result_path = _save_automation_result_image(result, image_path, run_dir, processed)
            records.append(_automation_record(result, image_path, job["pipeline"], job, result_path))
            if _is_defect_result(result):
                visualizations.append(_visual_snapshot(result))
            if job["pipeline"] == "structured":
                defect_count += int(result.get("defective_cell_count") or (1 if _is_defect_result(result) else 0))
            elif _is_defect_result(result):
                defect_count += 1
        except Exception as exc:
            errors.append({"image": image_path.name, "error": str(exc)})
        avg_power_loss = sum(power_losses) / len(power_losses) if power_losses else 0.0
        elapsed = max(0.1, (datetime.now() - started_at).total_seconds())
        avg = elapsed / max(1, processed)
        history_row.update({
            "images_processed": processed,
            "progress_pct": round((processed / max(1, len(images))) * 100, 1),
            "current_image": image_path.name,
            "eta_seconds": int(avg * max(0, len(images) - processed)),
	            "defect_count": defect_count,
	            "power_loss": f"{avg_power_loss:.2f}%",
	            "records": records,
	            "visualizations": visualizations,
	            "errors": errors[:10],
	        })
        _write_run_manifest(run_dir, history_row)
        with _lock:
            data = _load_store()
            current = _find_job(data, job_id)
            if current:
                current["power_loss"] = history_row["power_loss"]
                current["progress"] = {
                    "processed": processed,
                    "total": len(images),
                    "percent": history_row["progress_pct"],
                    "current_image": image_path.name,
                    "eta_seconds": history_row["eta_seconds"],
                    "started_at": started_at.strftime("%Y-%m-%d %H:%M:%S"),
                    "finished_at": "",
                }
            _save_store(data)
        _write_job_and_history(job_id, history_row)

    run_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    avg_power_loss = sum(power_losses) / len(power_losses) if power_losses else 0.0
    history_row.update({
        "status": "completed",
        "last_update": run_time,
        "images_processed": processed,
        "total_images": len(images),
        "progress_pct": 100 if images else 0,
        "current_image": "",
        "eta_seconds": 0,
        "defect_count": defect_count,
	    "power_loss": f"{avg_power_loss:.2f}%",
	    "records": records,
	    "visualizations": visualizations,
	    "errors": errors[:10],
	})
    _write_run_manifest(run_dir, history_row)

    with _lock:
        data = _load_store()
        current = _find_job(data, job_id)
        if current:
            current["last_run"] = run_time
            current["power_loss"] = history_row["power_loss"]
            current["status"] = "completed" if current.get("schedule_type") == "once" else "scheduled"
            current["progress"] = {
                "processed": processed,
                "total": len(images),
                "percent": history_row["progress_pct"],
                "current_image": "",
                "eta_seconds": 0,
                "started_at": started_at.strftime("%Y-%m-%d %H:%M:%S"),
                "finished_at": run_time,
            }
        data["history"] = [row for row in data["history"] if row.get("run_id") != run_id]
        data["history"].insert(0, history_row)
        data["history"] = data["history"][:500]
        _save_store(data)

    return {"success": True, **history_row}


def _scheduled_runner(job_id):
    try:
        run_job_now(job_id)
    except Exception as exc:
        with _lock:
            data = _load_store()
            job = _find_job(data, job_id)
            if job:
                job["status"] = "error"
                job["last_error"] = str(exc)
            _save_store(data)
    with _lock:
        data = _load_store()
        job = _find_job(data, job_id)
        if job and job.get("schedule_type") == "once":
            return schedule.CancelJob if schedule else None
    return None


def _scheduled_once_runner(job_id):
    with _lock:
        data = _load_store()
        job = _find_job(data, job_id)
        run_date = job.get("date", "") if job else ""
    today = datetime.now().strftime("%Y-%m-%d")
    if run_date and today < run_date:
        return None
    if run_date and today > run_date:
        with _lock:
            data = _load_store()
            job = _find_job(data, job_id)
            if job and job.get("status") == "scheduled":
                job["status"] = "error"
                job["last_error"] = "Scheduled date was missed"
                _save_store(data)
        return schedule.CancelJob if schedule else None
    return _scheduled_runner(job_id)


def schedule_job(job):
    if schedule is None:
        return
    schedule.clear(job["job_id"])
    if job.get("status") not in {"scheduled", "running"}:
        return
    schedule_type = job.get("schedule_type")
    if schedule_type == "daily":
        schedule.every().day.at(job["time"]).do(_scheduled_runner, job["job_id"]).tag(job["job_id"])
    elif schedule_type == "every-hours":
        schedule.every(int(job["time"])).hours.do(_scheduled_runner, job["job_id"]).tag(job["job_id"])
    else:
        schedule.every().day.at(job["time"]).do(_scheduled_once_runner, job["job_id"]).tag(job["job_id"])


def _restore_running_jobs():
    if schedule is None:
        return
    with _lock:
        data = _load_store()
        for job in data["jobs"]:
            progress = job.get("progress") or {}
            if job.get("status") == "running" and not progress.get("started_at"):
                job["status"] = "scheduled"
        _save_store(data)
    for job in list_jobs(include_all=True):
        if job.get("status") in {"scheduled", "running"}:
            schedule_job(job)


def _loop():
    while True:
        if schedule is not None:
            schedule.run_pending()
        time_module.sleep(1)


def start_scheduler(app=None):
    global _thread, _started, _flask_app
    _flask_app = app or _flask_app
    if _started:
        return
    _started = True
    _restore_running_jobs()
    _thread = threading.Thread(target=_loop, name="automation-scheduler", daemon=True)
    _thread.start()
