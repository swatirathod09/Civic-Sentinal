"""
Civic Sentinel - Backend API
--------------------------------
AI-powered Smart City Complaint & Management System

Run:
    pip install -r requirements.txt
    python app.py
Server starts at http://localhost:5000

Endpoints:
    POST   /api/complaints            -> submit new complaint (image + geo + citizen info)
    GET    /api/complaints            -> list complaints (citizen: filter by phone, admin: all)
    GET    /api/complaints/<id>       -> get single complaint
    PATCH  /api/complaints/<id>       -> admin updates status/remarks/department
    GET    /api/stats                 -> dashboard summary stats for admin
    GET    /uploads/<filename>        -> serve uploaded images
    POST   /api/admin/login           -> simple admin login
"""

import os
import sys
import math
import json
import tempfile
from datetime import datetime, timezone
import requests
from flask import Flask, request, jsonify, send_from_directory, Response
from flask_cors import CORS
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash

sys.path.append(os.path.dirname(__file__))
from database_model import db, Complaint, Admin, gen_id
from detection_model import detect_issue, get_mode

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)
PROJECT_DIR = os.path.dirname(BASE_DIR)
FRONTEND_DIR = os.path.join(PROJECT_DIR, "Frontend")

ALLOWED_EXT = {"png", "jpg", "jpeg", "webp"}
API_KEY = os.environ.get("CIVIC_SENTINEL_API_KEY", "civic-sentinel-local-key")

app = Flask(__name__)
CORS(app)  # allow the static frontend (served separately) to call this API
app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{os.path.join(BASE_DIR, 'civic_sentinel.db')}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB max upload

db.init_app(app)


@app.before_request
def require_api_key():
    if request.path.startswith("/api/") and request.method != "OPTIONS":
        supplied_key = request.headers.get("X-API-Key", "")
        if supplied_key != API_KEY:
            return jsonify({"error": "valid X-API-Key header is required"}), 401

DEPARTMENT_MAP = {
    "pothole": "Roads & Infrastructure Dept.",
    "garbage": "Sanitation Dept.",
    "none": "General / Unclassified",
}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


@app.route("/")
def citizen_dashboard():
    return send_from_directory(FRONTEND_DIR, "citizen-index.html")


@app.route("/citizen")
@app.route("/citizen/")
def citizen_dashboard_alias():
    return send_from_directory(FRONTEND_DIR, "citizen-index.html")


@app.route("/admin")
@app.route("/admin/")
def admin_dashboard():
    return send_from_directory(FRONTEND_DIR, "admin-index.html")


@app.route("/Frontend/<path:filename>")
def frontend_assets(filename):
    return send_from_directory(FRONTEND_DIR, filename)


@app.route("/api.js")
def frontend_api_script():
    api_script_path = os.path.join(FRONTEND_DIR, "api.js")
    with open(api_script_path, "r", encoding="utf-8") as api_script_file:
        api_script = api_script_file.read()

    config_script = (
        "window.CIVIC_SENTINEL_API_KEY = "
        f"{json.dumps(API_KEY)};\n"
    )
    response = Response(
        config_script + api_script,
        mimetype="application/javascript",
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/style.css")
def frontend_styles():
    return send_from_directory(FRONTEND_DIR, "style.css")


@app.route("/uploads/<path:filename>")
def serve_upload(filename):
    return send_from_directory(UPLOAD_DIR, filename)


@app.route("/api/geocode", methods=["GET"])
def reverse_geocode():
    """Resolve GPS coordinates to a readable address using OpenStreetMap."""
    try:
        latitude = float(request.args.get("lat", ""))
        longitude = float(request.args.get("lng", ""))
    except (TypeError, ValueError):
        return jsonify({"error": "lat and lng must be numbers"}), 400

    if not (math.isfinite(latitude) and math.isfinite(longitude)):
        return jsonify({"error": "lat and lng must be finite numbers"}), 400
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        return jsonify({"error": "lat or lng is outside its valid range"}), 400

    try:
        response = requests.get(
            "https://nominatim.openstreetmap.org/reverse",
            params={"lat": latitude, "lon": longitude, "format": "jsonv2", "zoom": 18},
            headers={"User-Agent": "CivicSentinel/1.0 civic-issue-reporting-demo"},
            timeout=8,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError):
        try:
            response = requests.get(
                "https://photon.komoot.io/reverse",
                params={"lat": latitude, "lon": longitude},
                headers={"User-Agent": "CivicSentinel/1.0 civic-issue-reporting-demo"},
                timeout=8,
            )
            response.raise_for_status()
            payload = response.json()
            features = payload.get("features", [])
            address = features[0].get("properties", {}) if features else {}
            address_parts = [
                address.get(key)
                for key in ("name", "street", "housenumber", "postcode", "city", "state", "country")
                if address.get(key)
            ]
            return jsonify({
                "address": ", ".join(address_parts),
                "latitude": latitude,
                "longitude": longitude,
            })
        except (requests.RequestException, ValueError):
            return jsonify({"error": "address service is temporarily unavailable"}), 503

    return jsonify({
        "address": payload.get("display_name", ""),
        "latitude": latitude,
        "longitude": longitude,
    })


@app.route("/api/analyze", methods=["POST"])
def analyze_image():
    """Analyze an image without creating a complaint or saving the upload."""
    if "image" not in request.files:
        return jsonify({"error": "image file is required"}), 400

    image = request.files["image"]
    if image.filename == "" or not allowed_file(image.filename):
        return jsonify({"error": "invalid or missing image file"}), 400

    suffix = "." + image.filename.rsplit(".", 1)[1].lower()
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary_file:
            image.save(temporary_file)
            temporary_path = temporary_file.name
        location_context = request.form.get("address", "").strip()
        return jsonify(detect_issue(temporary_path, location_context))
    except Exception as exc:
        return jsonify({"error": f"could not analyze image: {exc}"}), 422
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.remove(temporary_path)


# ---------------------------------------------------------------------
# CITIZEN: submit a complaint
# ---------------------------------------------------------------------
@app.route("/api/complaints", methods=["POST"])
def submit_complaint():
    if "image" not in request.files:
        return jsonify({"error": "image file is required"}), 400

    image = request.files["image"]
    if image.filename == "" or not allowed_file(image.filename):
        return jsonify({"error": "invalid or missing image file"}), 400

    name = request.form.get("citizen_name", "").strip()
    phone = request.form.get("citizen_phone", "").strip()
    email = request.form.get("citizen_email", "").strip()
    note = request.form.get("citizen_note", "").strip()
    lat = request.form.get("latitude")
    lng = request.form.get("longitude")
    address = request.form.get("address", "").strip()

    if not name or not phone:
        return jsonify({"error": "citizen_name and citizen_phone are required"}), 400
    if lat is None or lng is None:
        return jsonify({"error": "latitude and longitude (live GPS) are required"}), 400
    try:
        latitude = float(lat)
        longitude = float(lng)
    except (TypeError, ValueError):
        return jsonify({"error": "latitude and longitude must be numbers"}), 400
    if not (math.isfinite(latitude) and math.isfinite(longitude)):
        return jsonify({"error": "latitude and longitude must be finite numbers"}), 400
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        return jsonify({"error": "latitude or longitude is outside its valid range"}), 400

    complaint_id = gen_id("CMP")
    ext = image.filename.rsplit(".", 1)[1].lower()
    filename = secure_filename(f"{complaint_id}.{ext}")
    save_path = os.path.join(UPLOAD_DIR, filename)
    try:
        image.save(save_path)
        # --- Run YOLOv11 (or demo-mode) detection ---
        result = detect_issue(save_path, address or None)
    except Exception as exc:
        if os.path.exists(save_path):
            os.remove(save_path)
        return jsonify({"error": f"could not process image: {exc}"}), 422

    complaint = Complaint(
        id=complaint_id,
        citizen_name=name,
        citizen_phone=phone,
        citizen_email=email or None,
        citizen_note=note or None,
        image_path=f"/uploads/{filename}",
        issue_type=result["issue_type"],
        ai_description=result["description"],
        recommended_measures=json.dumps(result["recommended_measures"]),
        measure_source=result["measure_source"],
        confidence=result["confidence"],
        severity=result["severity"],
        bbox_area_ratio=result["bbox_area_ratio"],
        latitude=latitude,
        longitude=longitude,
        address=address or None,
        status="Pending",
        assigned_department=DEPARTMENT_MAP.get(result["issue_type"], "General"),
    )
    db.session.add(complaint)
    db.session.commit()

    response = complaint.to_dict()
    response["ai_mode"] = result["mode"]  # "real" or "demo" -- transparency for the demo/viva
    return jsonify(response), 201


# ---------------------------------------------------------------------
# LIST complaints (citizen: ?phone=xxxx  |  admin: all, with filters)
# ---------------------------------------------------------------------
@app.route("/api/complaints", methods=["GET"])
def list_complaints():
    query = Complaint.query

    phone = request.args.get("phone")
    if phone:
        query = query.filter_by(citizen_phone=phone)

    status = request.args.get("status")
    if status and status != "All":
        query = query.filter_by(status=status)

    issue_type = request.args.get("issue_type")
    if issue_type and issue_type != "All":
        query = query.filter_by(issue_type=issue_type)

    severity = request.args.get("severity")
    if severity and severity != "All":
        query = query.filter_by(severity=severity)

    complaints = query.order_by(Complaint.created_at.desc()).all()
    return jsonify([c.to_dict() for c in complaints])


@app.route("/api/complaints/<complaint_id>", methods=["GET"])
def get_complaint(complaint_id):
    c = Complaint.query.get(complaint_id)
    if not c:
        return jsonify({"error": "complaint not found"}), 404
    return jsonify(c.to_dict())


# ---------------------------------------------------------------------
# ADMIN: update status / remarks / department
# ---------------------------------------------------------------------
@app.route("/api/complaints/<complaint_id>", methods=["PATCH"])
def update_complaint(complaint_id):
    c = Complaint.query.get(complaint_id)
    if not c:
        return jsonify({"error": "complaint not found"}), 404

    data = request.get_json(force=True, silent=True) or {}

    if "status" in data and data["status"] in ["Pending", "In Progress", "Resolved", "Rejected"]:
        c.status = data["status"]
    if "admin_remarks" in data:
        c.admin_remarks = data["admin_remarks"]
    if "assigned_department" in data:
        c.assigned_department = data["assigned_department"]

    c.updated_at = datetime.now(timezone.utc)
    db.session.commit()
    return jsonify(c.to_dict())


# ---------------------------------------------------------------------
# ADMIN dashboard stats
# ---------------------------------------------------------------------
@app.route("/api/stats", methods=["GET"])
def stats():
    all_complaints = Complaint.query.all()
    total = len(all_complaints)
    resolved = len([c for c in all_complaints if c.status == "Resolved"])
    pending = len([c for c in all_complaints if c.status == "Pending"])
    in_progress = len([c for c in all_complaints if c.status == "In Progress"])
    high_severity = len([c for c in all_complaints if c.severity == "High"])
    potholes = len([c for c in all_complaints if c.issue_type == "pothole"])
    garbage = len([c for c in all_complaints if c.issue_type == "garbage"])

    return jsonify({
        "total": total,
        "resolved": resolved,
        "pending": pending,
        "in_progress": in_progress,
        "high_severity": high_severity,
        "potholes": potholes,
        "garbage": garbage,
        "ai_mode": get_mode(),
    })


# ---------------------------------------------------------------------
# ADMIN auth (simple demo auth -- replace with proper JWT/OAuth in prod)
# ---------------------------------------------------------------------
@app.route("/api/admin/login", methods=["POST"])
def admin_login():
    data = request.get_json(force=True, silent=True) or {}
    username = data.get("username", "")
    password = data.get("password", "")

    admin = Admin.query.filter_by(username=username).first()
    if admin and check_password_hash(admin.password_hash, password):
        return jsonify({"success": True, "admin": admin.to_dict()})
    return jsonify({"success": False, "error": "invalid credentials"}), 401


def seed_default_admin():
    username = os.environ.get("CIVIC_SENTINEL_ADMIN_USERNAME", "").strip()
    password = os.environ.get("CIVIC_SENTINEL_ADMIN_PASSWORD", "")

    if not username or not password:
        raise RuntimeError(
            "CIVIC_SENTINEL_ADMIN_USERNAME and CIVIC_SENTINEL_ADMIN_PASSWORD "
            "must be set before starting the application"
        )

    admin = Admin.query.filter_by(username=username).first()
    if admin:
        admin.password_hash = generate_password_hash(password)
        admin.department = "Municipal Corporation"
    else:
        db.session.add(Admin(
            username=username,
            password_hash=generate_password_hash(password),
            department="Municipal Corporation",
        ))

    if username != "admin":
        legacy_admin = Admin.query.filter_by(username="admin").first()
        if legacy_admin:
            db.session.delete(legacy_admin)

    db.session.commit()
    print(f"[seed] Admin credentials configured for username: {username}")


def ensure_complaints_schema():
    with db.engine.connect() as connection:
        columns = {
            row[1]
            for row in connection.exec_driver_sql("PRAGMA table_info(complaints)").fetchall()
        }
        additions = {
            "recommended_measures": "TEXT",
            "measure_source": "VARCHAR(20)",
        }
        for column_name, column_type in additions.items():
            if column_name not in columns:
                connection.exec_driver_sql(
                    f"ALTER TABLE complaints ADD COLUMN {column_name} {column_type}"
                )
        connection.commit()


def initialize_application():
    with app.app_context():
        db.create_all()
        ensure_complaints_schema()
        seed_default_admin()
        print(f"[Civic Sentinel] AI detection mode: {get_mode().upper()}")


initialize_application()


if __name__ == "__main__":
    with app.app_context():
        port = int(os.environ.get("PORT", "5000"))
        print(f"[Civic Sentinel] Backend running at http://localhost:{port}")
    app.run(debug=True, port=port)
