# models.py
# This file defines all the database tables for CocoWatch.
# Tables: User, CaptureRecord, ImageResult

from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from datetime import datetime

db = SQLAlchemy()

class User(UserMixin, db.Model):
    __tablename__ = 'users'
    id           = db.Column(db.Integer, primary_key=True)
    first_name   = db.Column(db.String(50), nullable=False)
    last_name    = db.Column(db.String(50), nullable=False)
    email        = db.Column(db.String(120), unique=True, nullable=False)
    password     = db.Column(db.String(200), nullable=False)
    employee_id  = db.Column(db.String(50), unique=True, nullable=False)
    position     = db.Column(db.String(100), nullable=False)
    city         = db.Column(db.String(100), nullable=False)
    role         = db.Column(db.String(20), default='officer')   # 'officer' or 'admin'
    status       = db.Column(db.String(20), default='pending')   # 'pending', 'approved', 'rejected'
    created_at   = db.Column(db.DateTime, default=datetime.utcnow)

    # relationship to capture records
    records = db.relationship('CaptureRecord', backref='officer', lazy=True)

    def full_name(self):
        return f"{self.first_name} {self.last_name}"

    def initials(self):
        return f"{self.first_name[0]}{self.last_name[0]}".upper()


class CaptureRecord(db.Model):
    __tablename__ = 'capture_records'
    id            = db.Column(db.Integer, primary_key=True)
    user_id       = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    sector        = db.Column(db.String(100), nullable=False)
    notes         = db.Column(db.String(200))
    total_images  = db.Column(db.Integer, default=0)
    healthy_count = db.Column(db.Integer, default=0)
    abnormal_count= db.Column(db.Integer, default=0)
    healthy_pct   = db.Column(db.Float, default=0.0)
    abnormal_pct  = db.Column(db.Float, default=0.0)
    risk_level    = db.Column(db.String(20), default='Low')   # Low, Medium, High
    captured_at   = db.Column(db.DateTime, default=datetime.utcnow)

    # relationship to individual image results
    images = db.relationship('ImageResult', backref='record', lazy=True)

    def record_id(self):
        return f"REC-{self.id:04d}"


class ImageResult(db.Model):
    __tablename__ = 'image_results'
    id          = db.Column(db.Integer, primary_key=True)
    record_id   = db.Column(db.Integer, db.ForeignKey('capture_records.id'), nullable=False)
    filename    = db.Column(db.String(200), nullable=False)
    label       = db.Column(db.String(20), nullable=False)    # 'healthy' or 'abnormal'
    confidence  = db.Column(db.Float, nullable=False)
    uploaded_at = db.Column(db.DateTime, default=datetime.utcnow)
