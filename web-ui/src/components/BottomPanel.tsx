import React, { useState, useMemo } from 'react';
import { motion } from 'framer-motion';
import { FileText, Filter, Search, Download, Trash2, AlertCircle, Info, CheckCircle } from 'lucide-react';
import { LogEntry } from '../types';

interface BottomPanelProps {
    logs: LogEntry[];
    isConnected: boolean;
}

const BottomPanel: React.FC<BottomPanelProps> = ({ logs, isConnected }) => {
    const [searchTerm, setSearchTerm] = useState('');
    const [selectedLevel, setSelectedLevel] = useState<string>('all');
    const [selectedCategory, setSelectedCategory] = useState<string>('all');

    const filteredLogs = useMemo(() => {
        return logs.filter(log => {
            const matchesSearch = log.message.toLowerCase().includes(searchTerm.toLowerCase());
            const matchesLevel = selectedLevel === 'all' || log.level === selectedLevel;
            const matchesCategory = selectedCategory === 'all' || log.category === selectedCategory;

            return matchesSearch && matchesLevel && matchesCategory;
        });
    }, [logs, searchTerm, selectedLevel, selectedCategory]);

    const getLevelIcon = (level: string) => {
        switch (level) {
            case 'error':
                return <AlertCircle className="w-4 h-4 text-error-500" />;
            case 'warning':
                return <AlertCircle className="w-4 h-4 text-warning-500" />;
            case 'info':
                return <Info className="w-4 h-4 text-primary-500" />;
            case 'debug':
                return <CheckCircle className="w-4 h-4 text-gray-400" />;
            default:
                return <Info className="w-4 h-4 text-gray-400" />;
        }
    };

    const getLevelColor = (level: string) => {
        switch (level) {
            case 'error':
                return 'text-error-500';
            case 'warning':
                return 'text-warning-500';
            case 'info':
                return 'text-primary-500';
            case 'debug':
                return 'text-gray-400';
            default:
                return 'text-gray-400';
        }
    };

    const getLevelCount = (level: string) => {
        return logs.filter(log => log.level === level).length;
    };

    const getCategoryCount = (category: string) => {
        return logs.filter(log => log.category === category).length;
    };

    const exportLogs = () => {
        const logData = filteredLogs.map(log => ({
            timestamp: log.timestamp,
            level: log.level,
            message: log.message,
            category: log.category,
            metadata: log.metadata
        }));

        const blob = new Blob([JSON.stringify(logData, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `musai-logs-${new Date().toISOString().split('T')[0]}.json`;
        a.click();
        URL.revokeObjectURL(url);
    };

    const clearLogs = () => {
        // This would need to be implemented in the backend
        console.log('Clear logs functionality would be implemented in backend');
    };

    const formatTime = (timestamp: string) => {
        return new Date(timestamp).toLocaleTimeString();
    };

    return (
        <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="glass-panel p-6"
        >
            <div className="flex items-center justify-between mb-6">
                <div className="flex items-center gap-3">
                    <div className="p-2 bg-gradient-to-r from-primary-500 to-secondary-500 rounded-xl">
                        <FileText className="w-5 h-5 text-white" />
                    </div>
                    <div>
                        <h3 className="text-lg font-semibold text-white">System Logs</h3>
                        <p className="text-sm text-gray-400">
                            {filteredLogs.length} of {logs.length} logs
                        </p>
                    </div>
                </div>

                <div className="flex items-center gap-2">
                    <button
                        onClick={exportLogs}
                        className="px-3 py-1 bg-secondary-500/20 border border-secondary-500/50 text-secondary-500 rounded-lg text-sm hover:bg-secondary-500/30 transition-colors flex items-center gap-1"
                    >
                        <Download className="w-4 h-4" />
                        Export
                    </button>
                    <button
                        onClick={clearLogs}
                        className="px-3 py-1 bg-error-500/20 border border-error-500/50 text-error-500 rounded-lg text-sm hover:bg-error-500/30 transition-colors flex items-center gap-1"
                    >
                        <Trash2 className="w-4 h-4" />
                        Clear
                    </button>
                </div>
            </div>

            {/* Filters */}
            <div className="flex items-center gap-4 mb-6">
                <div className="flex-1">
                    <div className="relative">
                        <Search className="w-4 h-4 absolute left-3 top-1/2 transform -translate-y-1/2 text-gray-400" />
                        <input
                            type="text"
                            placeholder="Search logs..."
                            value={searchTerm}
                            onChange={(e) => setSearchTerm(e.target.value)}
                            className="w-full bg-dark-800 border border-dark-600 rounded-lg pl-10 pr-4 py-2 text-white placeholder-gray-500 focus:outline-none focus:ring-2 focus:ring-primary-500"
                        />
                    </div>
                </div>

                <div className="flex items-center gap-2">
                    <Filter className="w-4 h-4 text-gray-400" />
                    <select
                        value={selectedLevel}
                        onChange={(e) => setSelectedLevel(e.target.value)}
                        className="bg-dark-800 border border-dark-600 rounded-lg px-3 py-2 text-white text-sm focus:outline-none focus:ring-2 focus:ring-primary-500"
                    >
                        <option value="all">All Levels</option>
                        <option value="error">Error ({getLevelCount('error')})</option>
                        <option value="warning">Warning ({getLevelCount('warning')})</option>
                        <option value="info">Info ({getLevelCount('info')})</option>
                        <option value="debug">Debug ({getLevelCount('debug')})</option>
                    </select>

                    <select
                        value={selectedCategory}
                        onChange={(e) => setSelectedCategory(e.target.value)}
                        className="bg-dark-800 border border-dark-600 rounded-lg px-3 py-2 text-white text-sm focus:outline-none focus:ring-2 focus:ring-primary-500"
                    >
                        <option value="all">All Categories</option>
                        <option value="planning">Planning ({getCategoryCount('planning')})</option>
                        <option value="execution">Execution ({getCategoryCount('execution')})</option>
                        <option value="tool">Tool ({getCategoryCount('tool')})</option>
                        <option value="system">System ({getCategoryCount('system')})</option>
                    </select>
                </div>
            </div>

            {/* Connection Status */}
            <div className="flex items-center gap-2 mb-4">
                <div className={`w-2 h-2 rounded-full ${isConnected ? 'bg-success-500' : 'bg-error-500'}`}></div>
                <span className="text-sm text-gray-400">
                    {isConnected ? 'Connected to backend' : 'Disconnected from backend'}
                </span>
            </div>

            {/* Logs List */}
            <div className="space-y-2 max-h-64 overflow-y-auto scrollbar-thin">
                {filteredLogs.length === 0 ? (
                    <div className="text-center text-gray-400 py-8">
                        <FileText className="w-8 h-8 mx-auto mb-2 opacity-50" />
                        <p>No logs found</p>
                        <p className="text-sm">Try adjusting your filters</p>
                    </div>
                ) : (
                    filteredLogs.map((log, index) => (
                        <motion.div
                            key={`${log.timestamp}-${index}`}
                            initial={{ opacity: 0, x: 20 }}
                            animate={{ opacity: 1, x: 0 }}
                            transition={{ delay: index * 0.05 }}
                            className={`glass-panel-light p-3 border-l-4 ${log.level === 'error' ? 'border-error-500/50' :
                                log.level === 'warning' ? 'border-warning-500/50' :
                                    log.level === 'info' ? 'border-primary-500/50' :
                                        'border-gray-500/50'
                                }`}
                        >
                            <div className="flex items-start gap-3">
                                <div className="flex-shrink-0 mt-1">
                                    {getLevelIcon(log.level)}
                                </div>

                                <div className="flex-1 min-w-0">
                                    <div className="flex items-center gap-2 mb-1">
                                        <span className="text-xs text-gray-500">
                                            {formatTime(log.timestamp)}
                                        </span>
                                        <span className={`text-xs px-2 py-1 rounded-full ${getLevelColor(log.level)} bg-dark-800/50`}>
                                            {log.level.toUpperCase()}
                                        </span>
                                        {log.category && (
                                            <span className="text-xs px-2 py-1 rounded-full bg-secondary-500/20 text-secondary-400">
                                                {log.category}
                                            </span>
                                        )}
                                    </div>

                                    <p className="text-sm text-gray-300 leading-relaxed">
                                        {log.message}
                                    </p>

                                    {log.metadata && Object.keys(log.metadata).length > 0 && (
                                        <div className="mt-2 p-2 bg-dark-800/50 rounded-lg">
                                            <pre className="text-xs text-gray-400 overflow-x-auto">
                                                {JSON.stringify(log.metadata, null, 2)}
                                            </pre>
                                        </div>
                                    )}
                                </div>
                            </div>
                        </motion.div>
                    ))
                )}
            </div>

            {/* Log Statistics */}
            <div className="mt-4 pt-4 border-t border-dark-700/50">
                <div className="grid grid-cols-4 gap-4 text-sm">
                    <div className="text-center">
                        <div className="text-2xl font-bold text-white">{logs.length}</div>
                        <div className="text-gray-400">Total</div>
                    </div>
                    <div className="text-center">
                        <div className="text-2xl font-bold text-error-500">{getLevelCount('error')}</div>
                        <div className="text-gray-400">Errors</div>
                    </div>
                    <div className="text-center">
                        <div className="text-2xl font-bold text-warning-500">{getLevelCount('warning')}</div>
                        <div className="text-gray-400">Warnings</div>
                    </div>
                    <div className="text-center">
                        <div className="text-2xl font-bold text-primary-500">{getLevelCount('info')}</div>
                        <div className="text-gray-400">Info</div>
                    </div>
                </div>
            </div>
        </motion.div>
    );
};

export default BottomPanel;
