# Musai Web UI

A modern React-based web interface for the Musai AI Agent, featuring real-time execution monitoring with a beautiful iOS-style design using gold and purple on black theme.

## Features

### 🎨 Design
- **iOS-style Interface**: Clean, modern design with glass morphism effects
- **Gold & Purple Theme**: Beautiful gradient colors on dark background
- **Responsive Layout**: Works on desktop and mobile devices
- **Smooth Animations**: Framer Motion powered transitions

### 📊 Dashboard Layout
- **Top Panel**: Current prompt and plan overview with progress statistics
- **Left Panel**: Step list with checkboxes that update from `[ ]` to `[x]` when completed
- **Main Area**: Current execution details with real-time progress indicators
- **Bottom Panel**: Detailed log information with filtering and export capabilities

### 🔄 Real-time Features
- **Live Execution Monitoring**: See what the agent is currently doing
- **Progress Tracking**: Visual indicators for step completion
- **Tool Usage Display**: Shows which tools are being used with arguments
- **Log Streaming**: Real-time log updates with categorization

## Quick Start

### Prerequisites
- Node.js 16+
- npm or yarn

### Installation

1. **Navigate to the web-ui directory**:
   ```bash
   cd web-ui
   ```

2. **Install dependencies**:
   ```bash
   npm install
   ```

3. **Start the development server**:
   ```bash
   npm start
   ```

4. **Open your browser** and navigate to `http://localhost:3000`

## Development

### Project Structure
```
web-ui/
├── src/
│   ├── components/
│   │   ├── TopPanel.tsx      # Top panel with prompt and plan overview
│   │   ├── LeftPanel.tsx     # Left panel with step list
│   │   ├── MainArea.tsx      # Main area with current execution
│   │   ├── BottomPanel.tsx   # Bottom panel with logs
│   │   └── MusaiDashboard.tsx # Main dashboard component
│   ├── types/
│   │   └── index.ts          # TypeScript type definitions
│   ├── App.tsx               # Main app component
│   └── index.css             # Global styles with Tailwind
├── public/
│   └── index.html            # HTML template
├── package.json              # Dependencies and scripts
├── tailwind.config.js        # Tailwind CSS configuration
└── README.md                 # This file
```

### Key Components

#### TopPanel
- Displays the current request/prompt
- Shows plan progress with completion percentage
- Displays plan statistics and creation time

#### LeftPanel
- Lists all execution steps with status indicators
- Updates checkboxes from `[ ]` to `[x]` when completed
- Shows tool choices and step notes
- Clickable steps for detailed view

#### MainArea
- Shows current step execution details
- Displays real-time progress indicators
- Shows tool arguments and execution time
- Recent activity log with categorized entries

#### BottomPanel
- Comprehensive log viewer with filtering
- Search functionality for logs
- Export capabilities for log data
- System status indicators

### Styling

The UI uses a custom Tailwind CSS configuration with:

- **Colors**: Gold (`primary`) and purple (`secondary`) gradients on dark background
- **Glass Effects**: Backdrop blur and transparency for modern look
- **Animations**: Smooth transitions and loading states
- **Typography**: iOS-style system fonts

### Backend Integration

To connect with the Musai backend:

1. **WebSocket Connection**: The dashboard is designed to receive real-time updates via WebSocket
2. **API Endpoints**: REST API calls for plan creation and status updates
3. **Event Streaming**: Real-time log streaming and execution updates

### Customization

#### Theme Colors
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

#### Layout
Modify the grid layout in `MusaiDashboard.tsx`:

```jsx
<div className="grid grid-cols-12 gap-4 h-[calc(100vh-200px)]">
  {/* Adjust col-span values for different layouts */}
</div>
```

## Building for Production

```bash
npm run build
```

This creates an optimized production build in the `build/` directory.

## Deployment

The web UI can be deployed to any static hosting service:

- **Vercel**: `vercel --prod`
- **Netlify**: Drag and drop the `build/` folder
- **GitHub Pages**: Use `gh-pages` package
- **AWS S3**: Upload the `build/` folder to an S3 bucket

## Backend Integration

To integrate with the Musai Python backend:

1. **WebSocket Server**: Implement WebSocket server in your Python backend
2. **Event Broadcasting**: Send real-time updates for plan changes and execution progress
3. **API Endpoints**: Create REST endpoints for plan management and status queries

Example WebSocket message format:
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

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is part of the Musai AI Agent project and follows the same license terms.
