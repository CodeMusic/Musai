import React, { useState, useEffect, useRef } from 'react';
import TopPanel from './TopPanel';
import LeftPanel from './LeftPanel';
import MainArea from './MainArea';
import BottomPanel from './BottomPanel';
import { MusaiState, WebSocketMessage, PlanData, CurrentExecution, LogEntry } from '../types';

interface MusaiDashboardProps {
  onNewRequest: (request: string) => void;
  onConnect: () => void;
  onDisconnect: () => void;
}

const MusaiDashboard: React.FC<MusaiDashboardProps> = ({
  onNewRequest,
  onConnect,
  onDisconnect
}) => {
  const [state, setState] = useState<MusaiState>({
    current_plan: undefined,
    current_execution: undefined,
    logs: [],
    is_connected: false,
    is_executing: false,
    error: undefined
  });

  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimeoutRef = useRef<NodeJS.Timeout | null>(null);

  // WebSocket connection management
  const connectWebSocket = () => {
    try {
      const ws = new WebSocket('ws://localhost:8000/ws');

      ws.onopen = () => {
        console.log('WebSocket connected');
        setState(prev => ({ ...prev, is_connected: true, error: undefined }));
        onConnect();
      };

      ws.onmessage = (event) => {
        try {
          const message: WebSocketMessage = JSON.parse(event.data);
          handleWebSocketMessage(message);
        } catch (error) {
          console.error('Error parsing WebSocket message:', error);
        }
      };

      ws.onclose = () => {
        console.log('WebSocket disconnected');
        setState(prev => ({ ...prev, is_connected: false }));
        onDisconnect();

        // Attempt to reconnect after 3 seconds
        if (reconnectTimeoutRef.current) {
          clearTimeout(reconnectTimeoutRef.current);
        }
        reconnectTimeoutRef.current = setTimeout(() => {
          console.log('Attempting to reconnect...');
          connectWebSocket();
        }, 3000);
      };

      ws.onerror = (error) => {
        console.error('WebSocket error:', error);
        setState(prev => ({
          ...prev,
          is_connected: false,
          error: 'Failed to connect to server'
        }));
      };

      wsRef.current = ws;
    } catch (error) {
      console.error('Error creating WebSocket:', error);
      setState(prev => ({
        ...prev,
        is_connected: false,
        error: 'Failed to create WebSocket connection'
      }));
    }
  };

  const disconnectWebSocket = () => {
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    if (reconnectTimeoutRef.current) {
      clearTimeout(reconnectTimeoutRef.current);
      reconnectTimeoutRef.current = null;
    }
  };

  const handleWebSocketMessage = (message: WebSocketMessage) => {
    switch (message.type) {
      case 'initial_state':
        setState(prev => ({
          ...prev,
          current_plan: message.data.plan,
          current_execution: message.data.execution,
          logs: message.data.logs || [],
          is_executing: !!message.data.execution
        }));
        break;

      case 'plan_update':
        setState(prev => ({
          ...prev,
          current_plan: message.data
        }));
        break;

      case 'execution_update':
        setState(prev => ({
          ...prev,
          current_execution: message.data,
          is_executing: true
        }));
        break;

      case 'log_entry':
        setState(prev => ({
          ...prev,
          logs: [...prev.logs, message.data]
        }));
        break;

      case 'state_update':
        setState(prev => ({
          ...prev,
          current_plan: message.data.plan,
          current_execution: message.data.execution,
          logs: [...prev.logs, ...message.data.logs]
        }));
        break;

      case 'new_request':
        // Handle new request notification
        console.log('New request received:', message.data);
        break;

      case 'pong':
        // Handle ping/pong for connection health
        break;

      default:
        console.log('Unknown message type:', message.type);
    }
  };

  // Load initial data from REST API
  const loadInitialData = async () => {
    try {
      const [planResponse, executionResponse, logsResponse] = await Promise.all([
        fetch('http://localhost:8000/api/plan'),
        fetch('http://localhost:8000/api/execution'),
        fetch('http://localhost:8000/api/logs')
      ]);

      if (planResponse.ok) {
        const plan = await planResponse.json();
        setState(prev => ({ ...prev, current_plan: plan }));
      }

      if (executionResponse.ok) {
        const execution = await executionResponse.json();
        setState(prev => ({
          ...prev,
          current_execution: execution,
          is_executing: !!execution
        }));
      }

      if (logsResponse.ok) {
        const logs = await logsResponse.json();
        setState(prev => ({ ...prev, logs }));
      }
    } catch (error) {
      console.error('Error loading initial data:', error);
      setState(prev => ({
        ...prev,
        error: 'Failed to load initial data from server'
      }));
    }
  };

  // Submit new request to backend
  const handleSubmitRequest = async (request: string) => {
    try {
      const response = await fetch('http://localhost:8000/api/request', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ prompt: request })
      });

      if (response.ok) {
        const result = await response.json();
        console.log('Request submitted successfully:', result);
        onNewRequest(request);
      } else {
        console.error('Failed to submit request');
        setState(prev => ({
          ...prev,
          error: 'Failed to submit request to server'
        }));
      }
    } catch (error) {
      console.error('Error submitting request:', error);
      setState(prev => ({
        ...prev,
        error: 'Failed to submit request'
      }));
    }
  };

  // Connect to WebSocket on component mount
  useEffect(() => {
    connectWebSocket();
    loadInitialData();

    return () => {
      disconnectWebSocket();
    };
  }, []);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (reconnectTimeoutRef.current) {
        clearTimeout(reconnectTimeoutRef.current);
      }
    };
  }, []);

  return (
    <div className="min-h-screen bg-dark-950 text-gray-100">
      {/* Connection Status Bar */}
      {state.error && (
        <div className="bg-error-500/20 border border-error-500/50 text-error-500 px-4 py-2 text-center">
          ⚠️ {state.error}
        </div>
      )}

      <div className="flex items-center justify-between px-4 py-2 bg-dark-900/50 border-b border-dark-700/50">
        <div className="flex items-center space-x-2">
          <div className={`w-3 h-3 rounded-full ${state.is_connected ? 'bg-success-500' : 'bg-error-500'}`}></div>
          <span className="text-sm">
            {state.is_connected ? 'Connected' : 'Disconnected'}
          </span>
        </div>
        <div className="flex items-center space-x-4">
          <button
            onClick={connectWebSocket}
            className="px-3 py-1 bg-primary-500/20 border border-primary-500/50 text-primary-500 rounded-lg text-sm hover:bg-primary-500/30 transition-colors"
          >
            Connect
          </button>
          <button
            onClick={disconnectWebSocket}
            className="px-3 py-1 bg-dark-700/50 border border-dark-600/50 text-gray-400 rounded-lg text-sm hover:bg-dark-600/50 transition-colors"
          >
            Disconnect
          </button>
        </div>
      </div>

      {/* Main Dashboard Layout */}
      <div className="grid grid-cols-12 gap-4 p-4 h-[calc(100vh-80px)]">
        {/* Top Panel - Full Width */}
        <div className="col-span-12">
          <TopPanel
            currentPlan={state.current_plan}
            onSubmitRequest={handleSubmitRequest}
          />
        </div>

        {/* Left Panel - Steps List */}
        <div className="col-span-3">
          <LeftPanel
            currentPlan={state.current_plan}
            currentExecution={state.current_execution}
          />
        </div>

        {/* Main Area - Current Activity */}
        <div className="col-span-6">
          <MainArea
            currentExecution={state.current_execution}
            isExecuting={state.is_executing}
          />
        </div>

        {/* Right Panel - Additional Info */}
        <div className="col-span-3">
          <div className="glass-panel h-full p-4">
            <h3 className="text-lg font-semibold text-primary-500 mb-4">
              System Status
            </h3>
            <div className="space-y-3">
              <div className="flex justify-between">
                <span className="text-gray-400">WebSocket:</span>
                <span className={state.is_connected ? 'text-success-500' : 'text-error-500'}>
                  {state.is_connected ? 'Connected' : 'Disconnected'}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-gray-400">Execution:</span>
                <span className={state.is_executing ? 'text-warning-500' : 'text-gray-400'}>
                  {state.is_executing ? 'Active' : 'Idle'}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-gray-400">Logs:</span>
                <span className="text-gray-300">{state.logs.length}</span>
              </div>
              {state.current_plan && (
                <div className="flex justify-between">
                  <span className="text-gray-400">Progress:</span>
                  <span className="text-primary-500">
                    {state.current_plan.progress_percentage.toFixed(1)}%
                  </span>
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Bottom Panel - Logs */}
        <div className="col-span-12">
          <BottomPanel
            logs={state.logs}
            isConnected={state.is_connected}
          />
        </div>
      </div>
    </div>
  );
};

export default MusaiDashboard;
