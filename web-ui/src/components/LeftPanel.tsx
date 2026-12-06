import React from 'react';
import { motion } from 'framer-motion';
import { CheckCircle, Circle, Clock, AlertCircle, Play, Tool } from 'lucide-react';
import { PlanData, CurrentExecution, PlanStep } from '../types';

interface LeftPanelProps {
  currentPlan?: PlanData;
  currentExecution?: CurrentExecution;
}

const LeftPanel: React.FC<LeftPanelProps> = ({ currentPlan, currentExecution }) => {
  const getStatusIcon = (status: string) => {
    switch (status) {
      case 'completed':
        return <CheckCircle className="w-5 h-5 text-success-500" />;
      case 'in_progress':
        return <Play className="w-5 h-5 text-warning-500 animate-pulse" />;
      case 'blocked':
        return <AlertCircle className="w-5 h-5 text-error-500" />;
      default:
        return <Circle className="w-5 h-5 text-gray-400" />;
    }
  };

  const getStatusColor = (status: string) => {
    switch (status) {
      case 'completed':
        return 'text-success-500';
      case 'in_progress':
        return 'text-warning-500';
      case 'blocked':
        return 'text-error-500';
      default:
        return 'text-gray-400';
    }
  };

  const formatDuration = (seconds: number) => {
    if (seconds < 60) return `${seconds}s`;
    const minutes = Math.floor(seconds / 60);
    const remainingSeconds = seconds % 60;
    return `${minutes}m ${remainingSeconds}s`;
  };

  const isCurrentStep = (step: PlanStep, index: number) => {
    return currentExecution && currentExecution.step_index === index;
  };

  if (!currentPlan) {
    return (
      <motion.div
        initial={{ opacity: 0, x: -20 }}
        animate={{ opacity: 1, x: 0 }}
        className="glass-panel h-full p-6"
      >
        <div className="flex items-center gap-3 mb-4">
          <div className="p-2 bg-gradient-to-r from-primary-500 to-secondary-500 rounded-xl">
            <Clock className="w-5 h-5 text-white" />
          </div>
          <h3 className="text-lg font-semibold text-white">Execution Steps</h3>
        </div>
        <div className="text-center text-gray-400 py-8">
          <Circle className="w-12 h-12 mx-auto mb-4 opacity-50" />
          <p>No active plan</p>
          <p className="text-sm">Submit a request to see execution steps</p>
        </div>
      </motion.div>
    );
  }

  return (
    <motion.div
      initial={{ opacity: 0, x: -20 }}
      animate={{ opacity: 1, x: 0 }}
      className="glass-panel h-full p-6"
    >
      <div className="flex items-center gap-3 mb-6">
        <div className="p-2 bg-gradient-to-r from-primary-500 to-secondary-500 rounded-xl">
          <Clock className="w-5 h-5 text-white" />
        </div>
        <div>
          <h3 className="text-lg font-semibold text-white">Execution Steps</h3>
          <p className="text-sm text-gray-400">
            {currentPlan.completed_steps}/{currentPlan.total_steps} completed
          </p>
        </div>
      </div>

      <div className="space-y-3 max-h-[calc(100vh-200px)] overflow-y-auto scrollbar-thin">
        {currentPlan.steps.map((step, index) => (
          <motion.div
            key={step.id}
            initial={{ opacity: 0, x: -10 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ delay: index * 0.1 }}
            className={`glass-panel-light p-4 transition-all duration-200 ${
              isCurrentStep(step, index)
                ? 'border-primary-500/50 bg-primary-500/10'
                : 'border-dark-600/30'
            }`}
          >
            <div className="flex items-start gap-3">
              <div className="flex-shrink-0 mt-1">
                {getStatusIcon(step.status)}
              </div>

              <div className="flex-1 min-w-0">
                <div className="flex items-center gap-2 mb-2">
                  <span className={`text-sm font-medium ${getStatusColor(step.status)}`}>
                    Step {index + 1}
                  </span>
                  {step.tool_choice && (
                    <div className="flex items-center gap-1">
                      <Tool className="w-3 h-3 text-secondary-400" />
                      <span className="text-xs text-secondary-400">{step.tool_choice}</span>
                    </div>
                  )}
                </div>

                <p className="text-sm text-gray-200 leading-relaxed mb-2">
                  {step.text}
                </p>

                {step.notes && (
                  <div className="text-xs text-gray-400 bg-dark-800/50 rounded-lg p-2 mb-2">
                    {step.notes}
                  </div>
                )}

                <div className="flex items-center gap-4 text-xs text-gray-500">
                  {step.start_time && (
                    <span>
                      Started: {new Date(step.start_time).toLocaleTimeString()}
                    </span>
                  )}
                  {step.end_time && step.duration && (
                    <span>
                      Duration: {formatDuration(step.duration)}
                    </span>
                  )}
                  {isCurrentStep(step, index) && currentExecution?.progress_indicator && (
                    <span className="text-warning-500 animate-pulse">
                      {currentExecution.progress_indicator}
                    </span>
                  )}
                </div>
              </div>
            </div>
          </motion.div>
        ))}
      </div>

      {/* Summary */}
      <div className="mt-6 pt-4 border-t border-dark-700/50">
        <div className="flex justify-between items-center text-sm">
          <span className="text-gray-400">Overall Progress</span>
          <span className="text-primary-500 font-medium">
            {currentPlan.progress_percentage.toFixed(1)}%
          </span>
        </div>
        <div className="w-full bg-dark-800 rounded-full h-2 mt-2">
          <motion.div
            className="bg-gradient-to-r from-primary-500 to-secondary-500 h-2 rounded-full"
            initial={{ width: 0 }}
            animate={{ width: `${currentPlan.progress_percentage}%` }}
            transition={{ duration: 0.5, ease: "easeOut" }}
          />
        </div>
      </div>
    </motion.div>
  );
};

export default LeftPanel;
