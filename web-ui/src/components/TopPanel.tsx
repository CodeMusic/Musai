import React, { useState } from 'react';
import { motion } from 'framer-motion';
import { Zap, Send, Clock, Target } from 'lucide-react';
import { PlanData } from '../types';

interface TopPanelProps {
    currentPlan?: PlanData;
    onSubmitRequest: (request: string) => void;
}

const TopPanel: React.FC<TopPanelProps> = ({ currentPlan, onSubmitRequest }) => {
    const [newRequest, setNewRequest] = useState('');
    const [isSubmitting, setIsSubmitting] = useState(false);

    const handleSubmit = async (e: React.FormEvent) => {
        e.preventDefault();
        if (!newRequest.trim() || isSubmitting) return;

        setIsSubmitting(true);
        try {
            await onSubmitRequest(newRequest.trim());
            setNewRequest('');
        } catch (error) {
            console.error('Error submitting request:', error);
        } finally {
            setIsSubmitting(false);
        }
    };

    const formatTime = (timestamp: string) => {
        return new Date(timestamp).toLocaleTimeString();
    };

    return (
        <motion.div
            initial={{ opacity: 0, y: -20 }}
            animate={{ opacity: 1, y: 0 }}
            className="glass-panel p-6"
        >
            {/* Current Task Display */}
            <div className="mb-6">
                <div className="flex items-center gap-3 mb-4">
                    <div className="p-2 bg-gradient-to-r from-primary-500 to-secondary-500 rounded-xl">
                        <Target className="w-5 h-5 text-white" />
                    </div>
                    <div>
                        <h2 className="text-xl font-semibold text-white">
                            {currentPlan ? currentPlan.title : 'No Active Task'}
                        </h2>
                        <p className="text-sm text-gray-400">
                            {currentPlan ? currentPlan.original_request : 'Submit a new request to get started'}
                        </p>
                    </div>
                </div>

                {currentPlan && (
                    <div className="flex items-center gap-6 text-sm">
                        <div className="flex items-center gap-2">
                            <Clock className="w-4 h-4 text-gray-400" />
                            <span className="text-gray-300">
                                Created: {formatTime(currentPlan.created_at)}
                            </span>
                        </div>
                        <div className="flex items-center gap-2">
                            <div className="w-3 h-3 rounded-full bg-primary-500 animate-pulse"></div>
                            <span className="text-primary-500">
                                Progress: {currentPlan.progress_percentage.toFixed(1)}%
                            </span>
                        </div>
                        <div className="flex items-center gap-2">
                            <span className="text-gray-400">Steps:</span>
                            <span className="text-gray-300">
                                {currentPlan.completed_steps}/{currentPlan.total_steps}
                            </span>
                        </div>
                    </div>
                )}
            </div>

            {/* New Request Form */}
            <div className="border-t border-dark-700/50 pt-6">
                <form onSubmit={handleSubmit} className="flex items-center gap-4">
                    <div className="flex-1">
                        <input
                            type="text"
                            placeholder="Enter your request for Musai..."
                            value={newRequest}
                            onChange={(e) => setNewRequest(e.target.value)}
                            disabled={isSubmitting}
                            className="w-full bg-dark-800 border border-dark-600 rounded-xl px-4 py-3 text-white placeholder-gray-500 focus:outline-none focus:ring-2 focus:ring-primary-500 disabled:opacity-50 disabled:cursor-not-allowed"
                        />
                    </div>
                    <button
                        type="submit"
                        disabled={!newRequest.trim() || isSubmitting}
                        className="px-6 py-3 bg-gradient-to-r from-primary-500 to-secondary-500 hover:from-primary-600 hover:to-secondary-600 disabled:opacity-50 disabled:cursor-not-allowed text-white font-medium rounded-xl transition-all duration-200 flex items-center gap-2"
                    >
                        {isSubmitting ? (
                            <>
                                <div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin"></div>
                                Submitting...
                            </>
                        ) : (
                            <>
                                <Send className="w-5 h-5" />
                                Execute
                            </>
                        )}
                    </button>
                </form>
            </div>

            {/* Progress Bar */}
            {currentPlan && (
                <div className="mt-4">
                    <div className="flex justify-between text-sm text-gray-400 mb-2">
                        <span>Progress</span>
                        <span>{currentPlan.progress_percentage.toFixed(1)}%</span>
                    </div>
                    <div className="w-full bg-dark-800 rounded-full h-2">
                        <motion.div
                            className="bg-gradient-to-r from-primary-500 to-secondary-500 h-2 rounded-full"
                            initial={{ width: 0 }}
                            animate={{ width: `${currentPlan.progress_percentage}%` }}
                            transition={{ duration: 0.5, ease: "easeOut" }}
                        />
                    </div>
                </div>
            )}
        </motion.div>
    );
};

export default TopPanel;
