# 🎭 Musai Web UI

A modern, real-time web interface for the Musai AI Agent featuring a beautiful iOS-style design with gold and purple gradients on a dark theme. This interface provides comprehensive monitoring and control of AI agent execution with rich logging display.

## ✨ Features

### 🎨 Design & UX
- **iOS-style Interface**: Clean, modern design with glass morphism effects
- **Gold & Purple Theme**: Beautiful gradient colors on dark background
- **Responsive Layout**: Works seamlessly on desktop and mobile devices
- **Smooth Animations**: Framer Motion powered transitions and micro-interactions
- **Real-time Updates**: WebSocket-based live updates without page refresh

### 📊 Dashboard Layout
The interface is structured exactly as you requested:

#### **Top Panel** - Current Prompt & Plan Overview
- Displays the original user request/prompt
- Shows plan progress with completion percentage
- Displays plan statistics and creation time
- Real-time progress indicators

#### **Left Panel** - Step List with Checkboxes
- Lists all execution steps with status indicators
- Updates checkboxes from `[ ]` to `[x]` when completed
- Shows tool choices and step notes
- Clickable steps for detailed view
- Visual status indicators (completed, in progress, blocked, not started)

#### **Main Area** - Current Execution Details
- Shows what the agent is currently doing
- Displays real-time progress indicators
- Shows tool arguments and execution time
- Recent activity log with categorized entries
- Progress indicators for long-running operations

#### **Bottom Panel** - Detailed Log Information
- Comprehensive log viewer with filtering
- Search functionality for logs
- Export capabilities for log data
- System status indicators
- Log level filtering (info, warning, error, debug)

### 🔄 Real-time Features
- **Live Execution Monitoring**: See what the agent is currently doing
- **Progress Tracking**: Visual indicators for step completion
- **Tool Usage Display**: Shows which tools are being used with arguments
- **Log Streaming**: Real-time log updates with categorization
- **WebSocket Communication**: Bidirectional real-time updates

## 🚀 Quick Start

### Prerequisites
- Node.js 16+
- Python 3.8+
- npm or yarn

### One-Command Setup

```bash
# Navigate to the web-ui directory
cd web-ui

# Run the startup script (this will install dependencies, build the app, and start the server)
./start.sh
```

The web UI will be available at: **http://localhost:8000**

### Manual Setup

#### Frontend (React)
```bash
cd web-ui
npm install
npm run build
```

#### Backend (FastAPI)
```bash
cd web-ui/backend
pip install -r requirements.txt
python main.py
```

## 🏗️ Architecture

### Frontend (React + TypeScript)
```
src/
├── components/
│   ├── TopPanel.tsx      # Top panel with prompt and plan overview
│   ├── LeftPanel.tsx     # Left panel with step list and checkboxes
│   ├── MainArea.tsx      # Main area with current execution details
│   ├── BottomPanel.tsx   # Bottom panel with detailed logs
│   └── MusaiDashboard.tsx # Main dashboard component
├── types/
│   └── index.ts          # TypeScript type definitions
├── App.tsx               # Main app component
└── index.css             # Global styles with Tailwind CSS
```

### Backend (FastAPI + WebSocket)
```
backend/
├── main.py              # FastAPI application with WebSocket support
├── requirements.txt      # Python dependencies
└── README.md           # Backend documentation
```

### Key Technologies
- **Frontend**: React 18, TypeScript, Tailwind CSS, Framer Motion
- **Backend**: FastAPI, WebSocket, Pydantic
- **Styling**: Custom Tailwind configuration with glass morphism effects
- **Real-time**: WebSocket for bidirectional communication

## 🎯 Integration with Musai Backend

The web UI is designed to integrate seamlessly with your existing Musai Python backend:

### WebSocket Integration
The backend broadcasts real-time updates for:
- Plan creation and updates
- Step execution progress
- Tool usage and results
- Log entries and system status

### API Integration
REST endpoints for:
- Plan management
- Execution status queries
- Log retrieval
- Request submission

### Example Integration
```python
# In your Musai backend
from app.flow.planning import PlanningFlow
from app.agent.musai import Musai

# Create agent and flow
agents = {"musai": await Musai.create()}
flow = PlanningFlow(agents=agents)

# Execute with real-time updates
result = await flow.execute(request_text)

# Broadcast updates to web UI
await websocket_manager.broadcast({
    "type": "plan_update",
    "data": plan_data,
    "timestamp": datetime.now().isoformat()
})
```

## 🎨 Design System

### Color Palette
- **Primary (Gold)**: `#eab308` - Used for highlights and primary actions
- **Secondary (Purple)**: `#a855f7` - Used for secondary elements and gradients
- **Dark Background**: `#020617` - Main background color
- **Glass Effects**: Semi-transparent panels with backdrop blur

### Typography
- **Font Family**: iOS-style system fonts (`-apple-system`, `BlinkMacSystemFont`)
- **Font Weights**: Regular (400), Medium (500), Semibold (600), Bold (700)
- **Line Heights**: Optimized for readability

### Components
- **Glass Panels**: Semi-transparent containers with backdrop blur
- **Gradient Borders**: Subtle gradient borders for emphasis
- **Status Indicators**: Color-coded status badges and icons
- **Progress Bars**: Animated progress indicators
- **Tool Icons**: Emoji-based tool identification

## 📱 Responsive Design

The interface is fully responsive and works on:
- **Desktop**: Full dashboard layout with all panels visible
- **Tablet**: Optimized layout with collapsible panels
- **Mobile**: Stacked layout with touch-friendly controls

## 🔧 Customization

### Theme Colors
Edit `tailwind.config.js` to modify the color scheme:

```javascript
colors: {
  primary: {
    500: '#eab308', // Main gold
    // ... other shades
  },
  secondary: {
    500: '#a855f7', // Main purple
    // ... other shades
  },
  dark: {
    950: '#020617', // Darkest background
    // ... other shades
  }
}
```

### Layout Adjustments
Modify the grid layout in `MusaiDashboard.tsx`:

```jsx
<div className="grid grid-cols-12 gap-4 h-[calc(100vh-200px)]">
  {/* Adjust col-span values for different layouts */}
</div>
```

### Component Styling
All components use Tailwind CSS classes and can be easily customized by modifying the className props.

## 🚀 Deployment

### Development
```bash
# Frontend development server
npm start

# Backend development server
cd backend
uvicorn main:app --reload
```

### Production
```bash
# Build frontend
npm run build

# Start production server
cd backend
python main.py
```

### Docker Deployment
```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

## 📊 Monitoring & Debugging

### Health Checks
- **Backend Health**: `GET /health`
- **API Documentation**: `GET /docs`
- **WebSocket Status**: Connection status in UI

### Logging
- **Frontend**: Console logs for debugging
- **Backend**: Structured logging with different levels
- **WebSocket**: Connection and message logging

### Performance
- **Frontend**: React DevTools for component profiling
- **Backend**: FastAPI built-in performance monitoring
- **Network**: WebSocket connection monitoring

## 🔄 Real-time Features

### WebSocket Events
The interface handles these real-time events:

1. **Plan Updates**: When a new plan is created or updated
2. **Execution Updates**: When a step starts, progresses, or completes
3. **Log Entries**: New log entries as they occur
4. **Status Changes**: Connection status and system health

### Event Flow
```
Musai Backend → WebSocket → Frontend → UI Updates
     ↓              ↓           ↓          ↓
  Plan Created → Broadcast → Receive → Update Display
```

## 🛠️ Development

### Adding New Components
1. Create component in `src/components/`
2. Add TypeScript types in `src/types/index.ts`
3. Import and use in `MusaiDashboard.tsx`

### Adding New API Endpoints
1. Add endpoint in `backend/main.py`
2. Update TypeScript types if needed
3. Test with API documentation at `/docs`

### Styling Guidelines
- Use Tailwind CSS classes
- Follow the glass morphism design pattern
- Maintain the gold/purple color scheme
- Ensure responsive design

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

### Code Style
- **Frontend**: ESLint + Prettier configuration
- **Backend**: Black + isort for Python formatting
- **TypeScript**: Strict type checking enabled

## 📄 License

This project is part of the Musai AI Agent project and follows the same license terms.

## 🆘 Support

For issues and questions:
1. Check the documentation in each component
2. Review the API documentation at `/docs`
3. Check the browser console for frontend errors
4. Review the backend logs for server issues

---

**🎭 Musai Web UI** - Bringing beautiful, real-time monitoring to AI agent execution.
