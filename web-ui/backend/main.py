import asyncio
import json
import logging
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Add the parent directory to the path to import Musai modules
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Musai Web UI Backend",
    description="Backend API for Musai AI Agent Web Dashboard",
    version="1.0.0",
)

# CORS middleware for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files (React build)
app.mount("/static", StaticFiles(directory="static"), name="static")


# WebSocket connection manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(
            f"WebSocket connected. Total connections: {len(self.active_connections)}"
        )

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        logger.info(
            f"WebSocket disconnected. Total connections: {len(self.active_connections)}"
        )

    async def broadcast(self, message: dict):
        if self.active_connections:
            # Convert dict to JSON string
            message_json = json.dumps(message)
            # Send to all connected clients
            await asyncio.gather(
                *[
                    connection.send_text(message_json)
                    for connection in self.active_connections
                ],
                return_exceptions=True,
            )


manager = ConnectionManager()


# Pydantic models for API
class NewRequest(BaseModel):
    prompt: str
    user_id: Optional[str] = None


class LogEntry(BaseModel):
    timestamp: str
    level: str
    message: str
    category: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class PlanStep(BaseModel):
    id: str
    text: str
    status: str
    tool_choice: Optional[str] = None
    notes: Optional[str] = None
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    duration: Optional[int] = None


class PlanData(BaseModel):
    id: str
    title: str
    original_request: str
    steps: List[PlanStep]
    total_steps: int
    completed_steps: int
    progress_percentage: float
    created_at: str
    updated_at: str


class CurrentExecution(BaseModel):
    step_index: int
    step_text: str
    agent_name: str
    agent_description: str
    tool_being_used: Optional[str] = None
    tool_args: Optional[Dict[str, Any]] = None
    progress_indicator: Optional[str] = None
    start_time: str
    estimated_duration: Optional[int] = None


# Mock data for demonstration
mock_plan = PlanData(
    id="plan_001",
    title="Create a Python web application",
    original_request="Build a simple web application using Flask with user authentication",
    steps=[
        PlanStep(
            id="step_1",
            text="Set up project structure",
            status="completed",
            tool_choice="file_operators",
            start_time="2024-01-15T10:00:00Z",
            end_time="2024-01-15T10:05:00Z",
            duration=300,
        ),
        PlanStep(
            id="step_2",
            text="Install Flask dependencies",
            status="completed",
            tool_choice="bash",
            start_time="2024-01-15T10:05:00Z",
            end_time="2024-01-15T10:08:00Z",
            duration=180,
        ),
        PlanStep(
            id="step_3",
            text="Create basic Flask app",
            status="in_progress",
            tool_choice="python_execute",
            start_time="2024-01-15T10:08:00Z",
        ),
        PlanStep(
            id="step_4", text="Implement user authentication", status="not_started"
        ),
        PlanStep(id="step_5", text="Add database models", status="not_started"),
        PlanStep(id="step_6", text="Create user interface", status="not_started"),
        PlanStep(id="step_7", text="Test the application", status="not_started"),
    ],
    total_steps=7,
    completed_steps=2,
    progress_percentage=28.57,
    created_at="2024-01-15T10:00:00Z",
    updated_at="2024-01-15T10:08:00Z",
)

mock_execution = CurrentExecution(
    step_index=2,
    step_text="Create basic Flask app",
    agent_name="Software Engineer Agent",
    agent_description="Specialized in web development and Python programming",
    tool_being_used="python_execute",
    tool_args={
        "code": "from flask import Flask\napp = Flask(__name__)\n\n@app.route('/')\ndef hello():\n    return 'Hello, World!'"
    },
    progress_indicator="Writing Flask application code...",
    start_time="2024-01-15T10:08:00Z",
    estimated_duration=300,
)

# Global state
current_plan = mock_plan
current_execution = mock_execution
logs = []


@app.get("/")
async def serve_frontend():
    """Serve the React frontend"""
    return FileResponse("static/index.html")


@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


@app.get("/api/plan")
async def get_current_plan():
    """Get the current plan data"""
    return current_plan


@app.get("/api/execution")
async def get_current_execution():
    """Get the current execution status"""
    return current_execution


@app.get("/api/logs")
async def get_logs(limit: int = 100):
    """Get recent logs"""
    return logs[-limit:] if logs else []


@app.post("/api/request")
async def submit_new_request(request: NewRequest):
    """Submit a new request to Musai"""
    try:
        # Here you would integrate with the actual Musai core
        # For now, we'll just broadcast the new request
        message = {
            "type": "new_request",
            "data": {
                "prompt": request.prompt,
                "user_id": request.user_id,
                "timestamp": datetime.now().isoformat(),
            },
            "timestamp": datetime.now().isoformat(),
        }

        await manager.broadcast(message)

        # Add to logs
        log_entry = LogEntry(
            timestamp=datetime.now().isoformat(),
            level="info",
            message=f"New request submitted: {request.prompt}",
            category="planning",
        )
        logs.append(log_entry.dict())

        return {"status": "success", "message": "Request submitted successfully"}

    except Exception as e:
        logger.error(f"Error submitting request: {e}")
        raise HTTPException(status_code=500, detail="Failed to submit request")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time updates"""
    await manager.connect(websocket)

    try:
        # Send initial state
        initial_state = {
            "type": "initial_state",
            "data": {
                "plan": current_plan.dict(),
                "execution": current_execution.dict(),
                "logs": logs[-50:] if logs else [],
            },
            "timestamp": datetime.now().isoformat(),
        }
        await websocket.send_text(json.dumps(initial_state))

        # Keep connection alive and handle incoming messages
        while True:
            try:
                # Wait for messages from client
                data = await websocket.receive_text()
                message = json.loads(data)

                # Handle different message types
                if message.get("type") == "ping":
                    await websocket.send_text(
                        json.dumps(
                            {"type": "pong", "timestamp": datetime.now().isoformat()}
                        )
                    )

                elif message.get("type") == "request_update":
                    # Send current state
                    update = {
                        "type": "state_update",
                        "data": {
                            "plan": current_plan.dict(),
                            "execution": current_execution.dict(),
                            "logs": logs[-10:] if logs else [],
                        },
                        "timestamp": datetime.now().isoformat(),
                    }
                    await websocket.send_text(json.dumps(update))

            except WebSocketDisconnect:
                break
            except Exception as e:
                logger.error(f"WebSocket error: {e}")
                break

    except WebSocketDisconnect:
        pass
    finally:
        manager.disconnect(websocket)


# API endpoints for Musai integration
@app.post("/api/musai/plan_update")
async def update_plan(plan_data: PlanData):
    """Update the current plan (called by Musai core)"""
    global current_plan
    current_plan = plan_data

    # Broadcast to all connected clients
    message = {
        "type": "plan_update",
        "data": plan_data.dict(),
        "timestamp": datetime.now().isoformat(),
    }
    await manager.broadcast(message)

    return {"status": "success"}


@app.post("/api/musai/execution_update")
async def update_execution(execution_data: CurrentExecution):
    """Update the current execution status (called by Musai core)"""
    global current_execution
    current_execution = execution_data

    # Broadcast to all connected clients
    message = {
        "type": "execution_update",
        "data": execution_data.dict(),
        "timestamp": datetime.now().isoformat(),
    }
    await manager.broadcast(message)

    return {"status": "success"}


@app.post("/api/musai/log")
async def add_log(log_entry: LogEntry):
    """Add a new log entry (called by Musai core)"""
    logs.append(log_entry.dict())

    # Keep only last 1000 logs
    if len(logs) > 1000:
        logs.pop(0)

    # Broadcast to all connected clients
    message = {
        "type": "log_entry",
        "data": log_entry.dict(),
        "timestamp": datetime.now().isoformat(),
    }
    await manager.broadcast(message)

    return {"status": "success"}


@app.get("/api/musai/status")
async def get_musai_status():
    """Get current Musai status for integration"""
    return {
        "plan": current_plan.dict(),
        "execution": current_execution.dict(),
        "logs_count": len(logs),
        "connected_clients": len(manager.active_connections),
        "timestamp": datetime.now().isoformat(),
    }


if __name__ == "__main__":
    import uvicorn

    # Create static directory if it doesn't exist
    os.makedirs("static", exist_ok=True)

    # Check if static files exist, if not, create a simple fallback
    if not os.path.exists("static/index.html"):
        with open("static/index.html", "w") as f:
            f.write(
                """
<!DOCTYPE html>
<html>
<head>
    <title>Musai Dashboard</title>
    <style>
        body { font-family: Arial, sans-serif; background: #0f172a; color: #f1f5f9; }
        .container { max-width: 800px; margin: 50px auto; text-align: center; }
        .status { padding: 20px; background: #1e293b; border-radius: 10px; margin: 20px 0; }
        .success { color: #10b981; }
        .warning { color: #f59e0b; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🚀 Musai Dashboard Backend</h1>
        <div class="status success">
            ✅ Backend server is running successfully!
        </div>
        <div class="status">
            <h3>Next Steps:</h3>
            <p>1. Build the React frontend: <code>npm run build</code></p>
            <p>2. Copy build files to <code>static/</code> directory</p>
            <p>3. Refresh this page to see the full dashboard</p>
        </div>
        <div class="status warning">
            <p><strong>Note:</strong> This is the backend server. The full UI requires the React frontend to be built and served.</p>
        </div>
    </div>
</body>
</html>
            """
            )

    print("🌐 Starting Musai Web UI Backend...")
    print("📱 Web UI will be available at: http://localhost:8000")
    print("📚 API docs will be available at: http://localhost:8000/docs")
    print("🔌 WebSocket endpoint: ws://localhost:8000/ws")
    print("")
    print("Press Ctrl+C to stop the server")

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True, log_level="info")
