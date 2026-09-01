from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional

app = FastAPI()

class Task(BaseModel):
    title: str = Field(..., min_length=3, max_length=100)
    description: Optional[str] = None
    priority: int = Field(..., ge=1, le=5)

tasks: dict = {}
next_id = 1

@app.post("/tasks", status_code=201)
async def create_task(task: Task):
    global next_id
    task_data = task.dict()
    task_data["id"] = next_id
    tasks[next_id] = task_data
    next_id += 1
    return task_data

@app.get("/tasks/{task_id}")
async def get_task(task_id: int):
    if task_id not in tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    return tasks[task_id]
