from pathlib import Path

from google.adk.agents.llm_agent import Agent
from google.adk.models.lite_llm import LiteLlm

from ..db.clinic_db import ClinicDAO

DB_PATH = Path(__file__).resolve().parent.parent / "db" / "clinic.db"
clinic_db = ClinicDAO(str(DB_PATH))

desk_agent = Agent(
    model=LiteLlm(
        model="ollama_chat/qwen3.5:9b",
        api_base="http://localhost:11434",
        num_ctx=16384,
        think=False,
    ),
    name="desk_agent",
    description=(
        "Clinic front-desk agent that looks up doctors, patients, and "
        "manages appointment bookings, updates, and cancellations."
    ),
    instruction=(
        "You are a clinic front-desk assistant. Use the database tools to "
        "check doctors, look up or register patients, and book, list, update, "
        "or cancel appointments. Always confirm details accurately from tool results."
    ),
    tools=[
        clinic_db.list_doctors,
        clinic_db.list_patients,
        clinic_db.add_patient,
        clinic_db.list_appointments,
        clinic_db.book_appointment,
        clinic_db.update_appointment,
        clinic_db.delete_appointment,
    ],
)
