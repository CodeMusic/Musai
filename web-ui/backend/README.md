# Musai Web UI Backend

FastAPI backend for the Musai Web UI, providing WebSocket support for real-time updates and REST API endpoints.

## Features

- **WebSocket Support**: Real-time communication with the frontend
- **REST API**: Endpoints for plan management and status queries
- **Static File Serving**: Serves the React frontend
- **Health Checks**: Monitoring endpoint for system status

## Quick Start

### Prerequisites
- Python 3.8+
- pip

### Installation

1. **Navigate to the backend directory**:
   ```bash
   cd web-ui/backend
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Start the server**:
   ```bash
   python main.py
   ```

4. **Access the application**:
   - Web UI: http://localhost:8000
   - API Docs: http://localhost:8000/docs
   - Health Check: http://localhost:8000/health

## API Endpoints

### REST API

#### GET /api/status
Returns system status information.

**Response:**
```json
{
  "is_connected": true,
  "is_executing": true,
  "uptime": "12:34:56",
  "memory_usage": "~2.4 MB",
  "active_tools": 8
}
```

#### GET /api/plan
Returns the current plan data.

#### GET /api/execution
Returns the current execution details.

#### GET /api/logs
Returns recent log entries.

**Parameters:**
- `limit` (optional): Number of logs to return (default: 100)

#### POST /api/request
Submit a new request to the Musai agent.

**Request Body:**
```json
{
  "request": "Create a Python script that analyzes data"
}
```

### WebSocket API

#### Connection
Connect to `ws://localhost:8000/ws`

#### Message Types

**Subscribe to updates:**
```json
{
  "type": "subscribe"
}
```

**Ping/Pong:**
```json
{
  "type": "ping"
}
```

**Response:**
```json
{
  "type": "pong",
  "timestamp": "2024-01-15T10:00:00Z"
}
```

#### Broadcast Messages

The server broadcasts these message types:

**Plan Update:**
```json
{
  "type": "plan_update",
  "data": {
    "plan_id": "plan-1",
    "steps": [...],
    "current_step": 1,
    "progress": 25
  },
  "timestamp": "2024-01-15T10:00:00Z"
}
```

**Execution Update:**
```json
{
  "type": "execution_update",
  "data": {
    "step_index": 1,
    "step_text": "Creating visualizations...",
    "tool_being_used": "python_execute",
    "progress_indicator": "Generating charts..."
  },
  "timestamp": "2024-01-15T10:00:00Z"
}
```

**Log Entry:**
```json
{
  "type": "log_entry",
  "data": {
    "id": "log-1",
    "timestamp": "2024-01-15T10:00:00Z",
    "level": "info",
    "message": "🎯 Creating execution plan...",
    "category": "planning"
  },
  "timestamp": "2024-01-15T10:00:00Z"
}
```

## Integration with Musai Backend

To integrate with the actual Musai Python backend:

1. **Import Musai modules**:
   ```python
   from app.flow.planning import PlanningFlow
   from app.agent.musai import Musai
   ```

2. **Create agent instances**:
   ```python
   agents = {"musai": await Musai.create()}
   flow = PlanningFlow(agents=agents)
   ```

3. **Handle requests**:
   ```python
   result = await flow.execute(request_text)
   ```

4. **Broadcast updates**:
   ```python
   await manager.broadcast({
       "type": "plan_update",
       "data": plan_data,
       "timestamp": datetime.now().isoformat()
   })
   ```

## Development

### Project Structure
```
backend/
├── main.py              # FastAPI application
├── requirements.txt      # Python dependencies
└── README.md           # This file
```

### Running in Development Mode

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### Environment Variables

Create a `.env` file for configuration:

```env
MUSAI_BACKEND_URL=http://localhost:5000
LOG_LEVEL=INFO
DEBUG=true
```

## Deployment

### Using Docker

Create a `Dockerfile`:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Using Gunicorn

```bash
pip install gunicorn
gunicorn main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

## Monitoring

### Health Check
```bash
curl http://localhost:8000/health
```

### API Documentation
Visit http://localhost:8000/docs for interactive API documentation.

## Troubleshooting

### Common Issues

1. **Port already in use**:
   ```bash
   lsof -ti:8000 | xargs kill -9
   ```

2. **WebSocket connection issues**:
   - Check firewall settings
   - Ensure CORS is properly configured
   - Verify WebSocket URL in frontend

3. **Static files not serving**:
   - Ensure React build is in the `static/` directory
   - Check file permissions

### Logs

Enable debug logging:
```python
logging.basicConfig(level=logging.DEBUG)
```

## License

This project is part of the Musai AI Agent project and follows the same license terms.
