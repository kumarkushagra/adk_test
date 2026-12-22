from datetime import datetime, timedelta
from pathlib import Path
import sqlite3
from typing import Any, Optional


class ClinicDAO:
    """Simple SQLite DAO for doctors, patients, and appointments."""

    def __init__(self, db_path: str = "db/clinic.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not self.db_path.exists()
        self._init_db()
        if is_new:
            self._seed_data()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS doctors (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    specialty TEXT NOT NULL,
                    available_days TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS patients (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    phone TEXT NOT NULL,
                    dob TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS appointments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id INTEGER NOT NULL,
                    doctor_id INTEGER NOT NULL,
                    scheduled_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'booked',
                    FOREIGN KEY (patient_id) REFERENCES patients(id) ON DELETE CASCADE,
                    FOREIGN KEY (doctor_id) REFERENCES doctors(id) ON DELETE CASCADE
                );
                """
            )

    def _seed_data(self) -> None:
        doctors = [
            ("Dr. Maya Lin", "General Medicine", "Mon-Fri"),
            ("Dr. Arjun Patel", "Pediatrics", "Mon,Wed,Fri"),
            ("Dr. Elena Rostova", "Dermatology", "Tue,Thu,Sat"),
            ("Dr. Marcus Vance", "Cardiology", "Mon,Tue,Thu"),
            ("Dr. Priya Nair", "Gastroenterology", "Mon,Wed,Thu,Fri"),
            ("Dr. Liam O'Connor", "Orthopedics", "Tue,Wed,Fri"),
            ("Dr. Sofia Alvarez", "ENT", "Mon,Thu,Fri"),
            ("Dr. Noah Kim", "Psychiatry", "Tue,Wed,Thu"),
            ("Dr. Hannah Brooks", "Ophthalmology", "Mon,Tue,Fri"),
            ("Dr. Zainab Hassan", "Gynecology", "Wed,Thu,Sat"),
        ]
        patients = [
            ("Aarav Sharma", "555-0101", "1992-04-14"),
            ("Emily Carter", "555-0102", "1985-09-22"),
            ("Daniel Brooks", "555-0103", "2001-01-30"),
        ]
        base = datetime.now().replace(minute=0, second=0, microsecond=0)
        appointments = [
            (1, 5, (base + timedelta(days=1, hours=2)).strftime("%Y-%m-%d %H:%M"), "booked"),
            (1, 1, (base + timedelta(days=3, hours=4)).strftime("%Y-%m-%d %H:%M"), "booked"),
            (2, 3, (base + timedelta(days=2, hours=1)).strftime("%Y-%m-%d %H:%M"), "booked"),
            (2, 4, (base + timedelta(days=5, hours=3)).strftime("%Y-%m-%d %H:%M"), "booked"),
            (3, 7, (base + timedelta(days=4, hours=2)).strftime("%Y-%m-%d %H:%M"), "booked"),
        ]
        with self._conn() as conn:
            conn.executemany("INSERT INTO doctors (name, specialty, available_days) VALUES (?, ?, ?)", doctors)
            conn.executemany("INSERT INTO patients (name, phone, dob) VALUES (?, ?, ?)", patients)
            conn.executemany(
                "INSERT INTO appointments (patient_id, doctor_id, scheduled_at, status) VALUES (?, ?, ?, ?)",
                appointments,
            )

    def list_doctors(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM doctors").fetchall()]

    def add_patient(self, name: str, phone: str, dob: str) -> int:
        with self._conn() as conn:
            cur = conn.execute("INSERT INTO patients (name, phone, dob) VALUES (?, ?, ?)", (name, phone, dob))
            return cur.lastrowid

    def list_patients(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM patients").fetchall()]

    def book_appointment(self, patient_id: int, doctor_id: int, scheduled_at: str) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO appointments (patient_id, doctor_id, scheduled_at) VALUES (?, ?, ?)",
                (patient_id, doctor_id, scheduled_at),
            )
            return cur.lastrowid

    def list_appointments(self, patient_id: Optional[int] = None) -> list[dict[str, Any]]:
        with self._conn() as conn:
            if patient_id is not None:
                rows = conn.execute("SELECT * FROM appointments WHERE patient_id = ?", (patient_id,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM appointments").fetchall()
            return [dict(r) for r in rows]

    def update_appointment(self, appointment_id: int, status: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute("UPDATE appointments SET status = ? WHERE id = ?", (status, appointment_id))
            return cur.rowcount > 0

    def delete_appointment(self, appointment_id: int) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM appointments WHERE id = ?", (appointment_id,))
            return cur.rowcount > 0
