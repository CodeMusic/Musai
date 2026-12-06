import React from 'react';
import { motion } from 'framer-motion';
import { Play, Clock, User, Tool, Activity, Code, FileText } from 'lucide-react';
import { CurrentExecution } from '../types';

interface MainAreaProps {
  currentExecution?: CurrentExecution;
  isExecuting: boolean;
}

const MainArea: React.FC<MainAreaProps> = ({ currentExecution, isExecuting }) => {
  const formatTime = (timestamp: string) => {
    return new Date(timestamp).toLocaleTimeString();
  };

  const formatDuration = (seconds: number) => {
    if (seconds < 60) return `${seconds}s`;
    const minutes = Math.floor(seconds / 60);
    const remainingSeconds = seconds % 60;
    return `${minutes}m ${remainingSeconds}s`;
  };

  const getElapsedTime = (startTime: string) => {
    const start = new Date(startTime);
    const now = new Date();
    const elapsed = Math.floor((now.getTime() - start.getTime()) / 1000);
    return formatDuration(elapsed);
  };

  if (!currentExecution) {
    return (
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        className="glass-panel h-full p-6"
      >
        <div className="flex items-center gap-3 mb-6">
          <div className="p-2 bg-gradient-to-r from-primary-500 to-secondary-500 rounded-xl">
            <Activity className="w-5 h-5 text-white" />
          </div>
          <h3 className="text-lg font-semibold text-white">Current Activity</h3>
        </div>

        <div className="text-center text-gray-400 py-12">
          <Play className="w-16 h-16 mx-auto mb-4 opacity-50" />
          <p className="text-lg mb-2">No Active Execution</p>
          <p className="text-sm">Submit a request to see real-time execution details</p>
        </div>
      </motion.div>
    );
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      className="glass-panel h-full p-6"
    >
      <div className="flex items-center gap-3 mb-6">
        <div className="p-2 bg-gradient-to-r from-primary-500 to-secondary-500 rounded-xl">
          <Activity className="w-5 h-5 text-white" />
        </div>
        <div>
          <h3 className="text-lg font-semibold text-white">Current Activity</h3>
          <p className="text-sm text-gray-400">
            {isExecuting ? 'Executing step' : 'Step completed'}
          </p>
        </div>
      </div>

      <div className="space-y-6">
        {/* Current Step */}
        <div className="glass-panel-light p-4">
          <div className="flex items-center gap-2 mb-3">
            <Play className="w-4 h-4 text-warning-500" />
            <span className="text-sm font-medium text-warning-500">Current Step</span>
          </div>
          <p className="text-gray-200 leading-relaxed">
            {currentExecution.step_text}
          </p>
        </div>

        {/* Agent Information */}
        <div className="glass-panel-light p-4">
          <div className="flex items-center gap-2 mb-3">
            <User className="w-4 h-4 text-primary-500" />
            <span className="text-sm font-medium text-primary-500">Active Agent</span>
          </div>
          <div className="space-y-2">
            <div>
              <span className="text-sm font-medium text-gray-300">
                {currentExecution.agent_name}
              </span>
            </div>
            <p className="text-sm text-gray-400">
              {currentExecution.agent_description}
            </p>
          </div>
        </div>

        {/* Tool Information */}
        {currentExecution.tool_being_used && (
          <div className="glass-panel-light p-4">
            <div className="flex items-center gap-2 mb-3">
              <Tool className="w-4 h-4 text-secondary-500" />
              <span className="text-sm font-medium text-secondary-500">Active Tool</span>
            </div>
            <div className="space-y-2">
              <div>
                <span className="text-sm font-medium text-gray-300">
                  {currentExecution.tool_being_used}
                </span>
              </div>
              {currentExecution.tool_args && (
                <div className="bg-dark-800/50 rounded-lg p-3">
                  <div className="flex items-center gap-2 mb-2">
                    <Code className="w-3 h-3 text-gray-400" />
                    <span className="text-xs text-gray-400">Arguments</span>
                  </div>
                  <pre className="text-xs text-gray-300 overflow-x-auto">
                    {JSON.stringify(currentExecution.tool_args, null, 2)}
                  </pre>
                </div>
              )}
            </div>
          </div>
        )}

        {/* Progress Indicator */}
        {currentExecution.progress_indicator && (
          <div className="glass-panel-light p-4">
            <div className="flex items-center gap-2 mb-3">
              <Clock className="w-4 h-4 text-warning-500" />
              <span className="text-sm font-medium text-warning-500">Progress</span>
            </div>
            <div className="flex items-center gap-3">
              <div className="w-3 h-3 rounded-full bg-warning-500 animate-pulse"></div>
              <span className="text-sm text-gray-300">
                {currentExecution.progress_indicator}
              </span>
            </div>
          </div>
        )}

        {/* Timing Information */}
        <div className="glass-panel-light p-4">
          <div className="flex items-center gap-2 mb-3">
            <Clock className="w-4 h-4 text-gray-400" />
            <span className="text-sm font-medium text-gray-400">Timing</span>
          </div>
          <div className="grid grid-cols-2 gap-4 text-sm">
            <div>
              <span className="text-gray-500">Started:</span>
              <div className="text-gray-300">
                {formatTime(currentExecution.start_time)}
              </div>
            </div>
            <div>
              <span className="text-gray-500">Elapsed:</span>
              <div className="text-gray-300">
                {getElapsedTime(currentExecution.start_time)}
              </div>
            </div>
            {currentExecution.estimated_duration && (
              <div>
                <span className="text-gray-500">Estimated:</span>
                <div className="text-gray-300">
                  {formatDuration(currentExecution.estimated_duration)}
                </div>
              </div>
            )}
            <div>
              <span className="text-gray-500">Status:</span>
              <div className={`font-medium ${
                isExecuting ? 'text-warning-500' : 'text-success-500'
              }`}>
                {isExecuting ? 'In Progress' : 'Completed'}
              </div>
            </div>
          </div>
        </div>

        {/* Recent Activity Log */}
        <div className="glass-panel-light p-4">
          <div className="flex items-center gap-2 mb-3">
            <FileText className="w-4 h-4 text-gray-400" />
            <span className="text-sm font-medium text-gray-400">Recent Activity</span>
          </div>
          <div className="space-y-2 text-sm">
            <div className="flex items-center gap-2">
              <div className="w-2 h-2 rounded-full bg-primary-500"></div>
              <span className="text-gray-300">
                Step {currentExecution.step_index + 1} initiated
              </span>
            </div>
            <div className="flex items-center gap-2">
              <div className="w-2 h-2 rounded-full bg-secondary-500"></div>
              <span className="text-gray-300">
                Agent {currentExecution.agent_name} activated
              </span>
            </div>
            {currentExecution.tool_being_used && (
              <div className="flex items-center gap-2">
                <div className="w-2 h-2 rounded-full bg-warning-500"></div>
                <span className="text-gray-300">
                  Tool {currentExecution.tool_being_used} executing
                </span>
              </div>
            )}
            {currentExecution.progress_indicator && (
              <div className="flex items-center gap-2">
                <div className="w-2 h-2 rounded-full bg-success-500 animate-pulse"></div>
                <span className="text-gray-300">
                  {currentExecution.progress_indicator}
                </span>
              </div>
            )}
          </div>
        </div>
      </div>
    </motion.div>
  );
};

export default MainArea;
