from fastapi import FastAPI
from pydantic import BaseModel
from typing import Literal
from app.pipeline import run_pipeline

app = FastAPI(title="Task Recommendation API")

class EmployeeState(BaseModel):
    emotion: str
    task_nature: str
    social_demand: str
    time_pressure: Literal["flexible", "moderate", "urgent", "critical"]
    emotional_sensitivity: Literal["low", "medium", "high"]
    stress_level: Literal["low", "medium", "high"]
    energy_level: Literal["low", "medium", "high"]
    cognitive_load: float
    estimated_time: float

@app.get("/")
def home():
    return {"status": "API running"}

@app.post("/recommend")
def recommend_tasks(state: EmployeeState):
    return {
        "recommended_tasks": run_pipeline(state)
    }
