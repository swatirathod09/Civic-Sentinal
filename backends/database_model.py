"""
Civic Sentinel - Database Models
----------------------------------
SQLite (via SQLAlchemy) schema for the complaint management system.
Run `python app.py` once to auto-create civic_sentinel.db
"""

from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import json
import uuid

db = SQLAlchemy()


def gen_id(prefix="CS"):
    return f"{prefix}-{uuid.uuid4().hex[:8].upper()}"
+9999999999

class Complaint(db.Model):
    __tablename__ = "complaints"

    id = db.Column(db.String(20), primary_key=True, default=lambda: gen_id("CMP"))

    # --- Citizen info ---
    citizen_name = db.Column(db.String(120), nullable=False)
    citizen_phone = db.Column(db.String(20), nullable=False)
    citizen_email = db.Column(db.String(120), nullable=True)
    citizen_note = db.Column(db.Text, nullable=True)  # optional free text from citizen

    # --- Image & AI detection result ---
    image_path = db.Column(db.String(255), nullable=False)
    issue_type = db.Column(db.String(50), nullable=False)       # pothole / garbage / none
    ai_description = db.Column(db.String(255), nullable=True)   # auto-generated 1-2 line desc
    recommended_measures = db.Column(db.Text, nullable=True)
    measure_source = db.Column(db.String(20), nullable=True)
    confidence = db.Column(db.Float, nullable=False, default=0.0)   # 0-100 %
    severity = db.Column(db.String(20), nullable=False, default="Low")  # Low/Medium/High
    bbox_area_ratio = db.Column(db.Float, nullable=True)        # fraction of image covered

    # --- Geo location ---
    latitude = db.Column(db.Float, nullable=False)
    longitude = db.Column(db.Float, nullable=False)
    address = db.Column(db.String(255), nullable=True)

    # --- Status / workflow ---
    status = db.Column(db.String(20), nullable=False, default="Pending")  # Pending/In Progress/Resolved/Rejected
    assigned_department = db.Column(db.String(80), nullable=True)
    admin_remarks = db.Column(db.Text, nullable=True)

    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    def to_dict(self):
        return {
            "id": self.id,
            "citizen_name": self.citizen_name,
            "citizen_phone": self.citizen_phone,
            "citizen_email": self.citizen_email,
            "citizen_note": self.citizen_note,
            "image_path": self.image_path,
            "issue_type": self.issue_type,
            "ai_description": self.ai_description,
            "recommended_measures": json.loads(self.recommended_measures) if self.recommended_measures else [],
            "measure_source": self.measure_source or "local",
            "confidence": self.confidence,
            "severity": self.severity,
            "bbox_area_ratio": self.bbox_area_ratio,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "address": self.address,
            "status": self.status,
            "assigned_department": self.assigned_department,
            "admin_remarks": self.admin_remarks,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class Admin(db.Model):
    __tablename__ = "admins"
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    department = db.Column(db.String(80), nullable=True)

    def to_dict(self):
        return {"id": self.id, "username": self.username, "department": self.department}
