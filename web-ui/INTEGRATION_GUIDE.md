# Musai Web UI Integration Guide

This guide explains how to integrate the Musai Web UI with your existing Musai core backend to create a real-time, visual dashboard for monitoring AI agent execution.

## Architecture Overview

The Web UI consists of two main components:

1. **React Frontend** (`web-ui/`) - Modern, responsive dashboard with real-time updates
2. **FastAPI Backend** (`web-ui/backend/`) - WebSocket server that bridges the frontend with Musai core

```
┌─────────────────┐    WebSocket    ┌─────────────────┐    HTTP/REST    ┌─────────────────┐
│   React UI      │ ◄─────────────► │  FastAPI        │ ◄─────────────► │  Musai Core     │
│   (Frontend)    │                 │  (Backend)      │                 │  (Your App)     │
└─────────────────┘                 └─────────────────┘                 └─────────────────┘
```

## Quick Start

### 1. Start the Web UI Backend

```bash
cd web-ui/backend
pip install -r requirements.txt
python main.py
```

The backend will be available at:
- **Web UI**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs
- **WebSocket**: ws://localhost:8000/ws

### 2. Build and Serve the Frontend

```bash
cd web-ui
npm install
npm run build
```

The built files will be automatically served by the FastAPI backend.

### 3. Test the Integration

Run the demo script to see the Web UI in action:

```bash
cd web-ui
python integrate_with_musai.py
```

## Integration Methods

### Method 1: Direct API Calls (Recommended)

Send updates directly to the Web UI backend from your Musai core:

```python
import aiohttp
import asyncio
from datetime import datetime

class MusaiWebUIIntegration:
    def __init__(self, base_url="http://localhost:8000"):
        self.base_url = base_url

    async def send_plan_update(self, plan_data):
        """Send plan updates to the web UI"""
        async with aiohttp.ClientSession() as session:
            url = f"{self.base_url}/api/musai/plan_update"
            async with session.post(url, json=plan_data) as response:
                return await response.json()

    async def send_execution_update(self, execution_data):
        """Send execution updates to the web UI"""
        async with aiohttp.ClientSession() as session:
            url = f"{self.base_url}/api/musai/execution_update"
            async with session.post(url, json=execution_data) as response:
                return await response.json()

    async def send_log_entry(self, log_data):
        """Send log entries to the web UI"""
        async with aiohttp.ClientSession() as session:
            url = f"{self.base_url}/api/musai/log"
            async with session.post(url, json=log_data) as response:
                return await response.json()

# Usage example
async def update_web_ui():
    integration = MusaiWebUIIntegration()

    # Update plan
    await integration.send_plan_update({
        "id": "plan_001",
        "title": "Data Analysis",
        "original_request": "Analyze sales data",
        "steps": [...],
        "progress_percentage": 50.0,
        # ... other fields
    })

    # Update execution
    await integration.send_execution_update({
        "step_index": 1,
        "step_text": "Processing data...",
        "agent_name": "Data Agent",
        "tool_being_used": "python_execute",
        # ... other fields
    })

    # Send log
    await integration.send_log_entry({
        "timestamp": datetime.now().isoformat(),
        "level": "info",
        "message": "Step completed successfully",
        "category": "execution"
    })
```

### Method 2: WebSocket Integration

For real-time bidirectional communication:

```python
import asyncio
import websockets
import json

async def connect_to_web_ui():
    uri = "ws://localhost:8000/ws"
    async with websockets.connect(uri) as websocket:
        # Send updates
        await websocket.send(json.dumps({
            "type": "plan_update",
            "data": plan_data
        }))

        # Receive updates
        async for message in websocket:
            data = json.loads(message)
            print(f"Received: {data}")
```

## Data Formats

### Plan Data Structure

```python
{
    "id": "plan_001",
    "title": "Task Title",
    "original_request": "User's original request",
    "steps": [
        {
            "id": "step_1",
            "text": "Step description",
            "status": "completed|in_progress|not_started|blocked",
            "tool_choice": "python_execute",
            "notes": "Additional notes",
            "start_time": "2024-01-15T10:00:00Z",
            "end_time": "2024-01-15T10:05:00Z",
            "duration": 300
        }
    ],
    "total_steps": 5,
    "completed_steps": 2,
    "progress_percentage": 40.0,
    "created_at": "2024-01-15T10:00:00Z",
    "updated_at": "2024-01-15T10:05:00Z"
}
```

### Execution Data Structure

```python
{
    "step_index": 2,
    "step_text": "Current step description",
    "agent_name": "Agent Name",
    "agent_description": "Agent description",
    "tool_being_used": "python_execute",
    "tool_args": {
        "code": "print('Hello World')",
        "file": "script.py"
    },
    "progress_indicator": "Processing...",
    "start_time": "2024-01-15T10:05:00Z",
    "estimated_duration": 180
}
```

### Log Entry Structure

```python
{
    "timestamp": "2024-01-15T10:05:00Z",
    "level": "info|warning|error|debug",
    "message": "Log message",
    "category": "planning|execution|tool|system",
    "metadata": {
        "additional": "data"
    }
}
```

## Integration with Musai Core

### Option 1: Modify Existing Musai Code

Add Web UI integration to your existing Musai flow:

```python
# In your planning flow
async def update_plan_in_web_ui(plan_data):
    integration = MusaiWebUIIntegration()
    await integration.send_plan_update(plan_data)

# In your execution flow
async def update_execution_in_web_ui(execution_data):
    integration = MusaiWebUIIntegration()
    await integration.send_execution_update(execution_data)

# In your logging
async def log_to_web_ui(level, message, category="system"):
    integration = MusaiWebUIIntegration()
    await integration.send_log_entry({
        "timestamp": datetime.now().isoformat(),
        "level": level,
        "message": message,
        "category": category
    })
```

### Option 2: Create a Web UI Logger

Create a custom logger that sends data to the Web UI:

```python
import logging
from datetime import datetime

class WebUILogger(logging.Handler):
    def __init__(self, integration):
        super().__init__()
        self.integration = integration

    def emit(self, record):
        try:
            log_entry = {
                "timestamp": datetime.now().isoformat(),
                "level": record.levelname.lower(),
                "message": record.getMessage(),
                "category": getattr(record, 'category', 'system')
            }
            asyncio.create_task(self.integration.send_log_entry(log_entry))
        except Exception:
            pass

# Usage
integration = MusaiWebUIIntegration()
web_ui_handler = WebUILogger(integration)
logger.addHandler(web_ui_handler)
```

## Advanced Features

### Real-time Progress Updates

```python
async def update_progress(step_index, progress_text):
    execution_data = {
        "step_index": step_index,
        "progress_indicator": progress_text,
        # ... other fields
    }
    await integration.send_execution_update(execution_data)
```

### Error Handling

```python
async def handle_error(error, context):
    await integration.send_log_entry({
        "timestamp": datetime.now().isoformat(),
        "level": "error",
        "message": f"Error: {error}",
        "category": "system",
        "metadata": {"context": context}
    })
```

### Multiple Plans

```python
# Support multiple concurrent plans
async def switch_plan(plan_id):
    # Load plan data
    plan_data = load_plan(plan_id)
    await integration.send_plan_update(plan_data)
```

## Configuration

### Environment Variables

```bash
# Web UI Backend
export WEB_UI_HOST=0.0.0.0
export WEB_UI_PORT=8000
export WEB_UI_DEBUG=true

# Musai Integration
export MUSAI_WEB_UI_URL=http://localhost:8000
export MUSAI_WEB_UI_ENABLED=true
```

### Custom Styling

The Web UI uses Tailwind CSS with a custom theme. You can modify:

- `web-ui/tailwind.config.js` - Color scheme and theme
- `web-ui/src/index.css` - Global styles and components
- Individual component files for specific styling

## Troubleshooting

### Common Issues

1. **Backend not starting**
   ```bash
   # Check dependencies
   pip install -r requirements.txt

   # Check port availability
   lsof -i :8000
   ```

2. **Frontend not building**
   ```bash
   # Clear node modules
   rm -rf node_modules package-lock.json
   npm install
   ```

3. **WebSocket connection failed**
   - Check if backend is running
   - Verify WebSocket endpoint: `ws://localhost:8000/ws`
   - Check browser console for errors

4. **No real-time updates**
   - Verify WebSocket connection status
   - Check if data is being sent to correct endpoints
   - Monitor browser network tab

### Debug Mode

Enable debug logging in the backend:

```python
# In main.py
logging.basicConfig(level=logging.DEBUG)
```

### Health Check

Test the backend health:

```bash
curl http://localhost:8000/api/health
```

## Performance Considerations

1. **Log Volume**: Limit log entries to prevent memory issues
2. **WebSocket Connections**: Handle multiple concurrent connections
3. **Data Size**: Keep plan and execution data concise
4. **Update Frequency**: Balance real-time updates with performance

## Security

1. **CORS**: Configure allowed origins in production
2. **Authentication**: Add authentication for production use
3. **Rate Limiting**: Implement rate limiting for API endpoints
4. **Input Validation**: Validate all incoming data

## Production Deployment

### Using Docker

```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8000

CMD ["python", "main.py"]
```

### Using Nginx

```nginx
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://localhost:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }

    location /ws {
        proxy_pass http://localhost:8000;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
    }
}
```

## Support

For issues and questions:

1. Check the troubleshooting section above
2. Review the API documentation at `http://localhost:8000/docs`
3. Check browser console for frontend errors
4. Monitor backend logs for server-side issues

The Web UI is designed to be modular and extensible. You can easily add new features, modify the styling, or integrate with additional systems as needed.
