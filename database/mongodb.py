"""
DermaAgent - MongoDB Screening History Store
Connects to MongoDB via pymongo when a local/remote MongoDB instance is available,
and falls back to a local JSON store (database/screening_history.json) when MongoDB
is unavailable so screening history always works reliably.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import uuid

try:
    from pymongo import MongoClient, DESCENDING
    HAS_PYMONGO = True
except ImportError:
    HAS_PYMONGO = False
    MongoClient = None
    DESCENDING = -1

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FALLBACK_FILE = PROJECT_ROOT / "database" / "screening_history.json"


class ScreeningDatabase:
    """Thread-safe persistence manager for screening history and follow-up updates."""

    _instance = None
    _init_lock = threading.Lock()

    def __init__(self, mongo_uri=None, db_name=None, fallback_path=None):
        self.mongo_uri = mongo_uri or os.environ.get("MONGODB_URI", "mongodb://localhost:27017/")
        self.db_name = db_name or os.environ.get("MONGODB_DB", "dermaagent")
        self.fallback_path = Path(fallback_path) if fallback_path else DEFAULT_FALLBACK_FILE
        self._io_lock = threading.Lock()

        self.client = None
        self.collection = None
        self.storage_backend = "json_fallback"
        self._connect_mongo()

    @classmethod
    def get_instance(cls):
        with cls._init_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _connect_mongo(self):
        """Attempt short-timeout MongoDB connection; fall back cleanly if offline."""
        if not HAS_PYMONGO:
            self.storage_backend = "json_fallback"
            return

        try:
            client = MongoClient(self.mongo_uri, serverSelectionTimeoutMS=1000)
            client.admin.command("ping")
            self.client = client
            self.collection = client[self.db_name]["screenings"]
            self.storage_backend = "mongodb"
        except Exception:
            self.client = None
            self.collection = None
            self.storage_backend = "json_fallback"

    def _read_fallback(self):
        if not self.fallback_path.exists():
            return []
        try:
            data = json.loads(self.fallback_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _write_fallback(self, records):
        self.fallback_path.parent.mkdir(parents=True, exist_ok=True)
        self.fallback_path.write_text(
            json.dumps(records, indent=2, ensure_ascii=True),
            encoding="utf-8",
        )

    def save_screening(self, record):
        """Persist a screening session and return the saved record summary."""
        screening_id = record.get("screening_id") or f"scr_{uuid.uuid4().hex[:10]}"
        user_id = record.get("user_id") or f"anon_{uuid.uuid4().hex[:8]}"
        timestamp = record.get("timestamp") or datetime.now(timezone.utc).isoformat()

        doc = {
            "screening_id": screening_id,
            "user_id": user_id,
            "timestamp": timestamp,
            "image_reference": record.get("image_reference") or record.get("image_filename", ""),
            "image_filename": record.get("image_filename", ""),
            "model_version": record.get("model_version") or record.get("model_type", "ham10000"),
            "model_type": record.get("model_type", "ham10000"),
            "symptoms": list(record.get("symptoms") or []),
            "duration": record.get("duration", ""),
            "body_area": record.get("body_area", ""),
            "predicted_class": record.get("predicted_class", ""),
            "confidence": float(record.get("confidence", 0.0)),
            "uncertainty_level": record.get("uncertainty_level", ""),
            "priority_level": record.get("priority_level", ""),
            "multimodal_alignment": record.get("multimodal_alignment", "Aligned"),
            "rag_sources": list(record.get("rag_sources") or []),
            "followup_answers": dict(record.get("followup_answers") or {}),
        }

        if self.storage_backend == "mongodb" and self.collection is not None:
            try:
                mongo_doc = dict(doc)
                self.collection.insert_one(mongo_doc)
                return {"screening_id": screening_id, "storage_backend": "mongodb"}
            except Exception:
                self.storage_backend = "json_fallback"

        with self._io_lock:
            records = self._read_fallback()
            records.insert(0, doc)
            records = records[:200]
            self._write_fallback(records)

        return {"screening_id": screening_id, "storage_backend": "json_fallback"}

    def get_recent_screenings(self, limit=20):
        """Return recent screening records ordered newest first."""
        limit = max(1, min(int(limit), 100))

        if self.storage_backend == "mongodb" and self.collection is not None:
            try:
                cursor = self.collection.find({}, {"_id": 0}).sort("timestamp", DESCENDING).limit(limit)
                return list(cursor)
            except Exception:
                self.storage_backend = "json_fallback"

        with self._io_lock:
            records = self._read_fallback()
            return records[:limit]

    def get_screening_by_id(self, screening_id):
        """Fetch a single screening record by screening_id."""
        if not screening_id:
            return None

        if self.storage_backend == "mongodb" and self.collection is not None:
            try:
                return self.collection.find_one({"screening_id": screening_id}, {"_id": 0})
            except Exception:
                self.storage_backend = "json_fallback"

        with self._io_lock:
            for item in self._read_fallback():
                if item.get("screening_id") == screening_id:
                    return item
        return None

    def update_followup(self, screening_id, followup_answers, updated_summary=None):
        """Update an existing screening record with follow-up answers and refined output."""
        if not screening_id:
            return False

        updates = {
            "followup_answers": dict(followup_answers or {}),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        if updated_summary:
            updates.update({
                k: v for k, v in updated_summary.items()
                if k in {
                    "symptoms", "duration", "body_area", "description",
                    "predicted_class", "confidence", "uncertainty_level",
                    "priority_level", "multimodal_alignment", "rag_sources"
                }
            })

        if self.storage_backend == "mongodb" and self.collection is not None:
            try:
                res = self.collection.update_one(
                    {"screening_id": screening_id},
                    {"$set": updates},
                )
                return res.matched_count > 0
            except Exception:
                self.storage_backend = "json_fallback"

        with self._io_lock:
            records = self._read_fallback()
            for item in records:
                if item.get("screening_id") == screening_id:
                    item.update(updates)
                    self._write_fallback(records)
                    return True
        return False

    def health_status(self):
        """Return active storage backend and total stored record count."""
        total = len(self.get_recent_screenings(limit=100))
        return {
            "backend": self.storage_backend,
            "mongodb_driver_installed": HAS_PYMONGO,
            "stored_records": total,
        }


def get_database():
    """Return singleton ScreeningDatabase instance."""
    return ScreeningDatabase.get_instance()


if __name__ == "__main__":
    db = ScreeningDatabase()
    print("Database health:", db.health_status())
