export interface PlanStep {
    id: string;
    text: string;
    status: 'completed' | 'in_progress' | 'not_started' | 'blocked';
    tool_choice?: string;
    notes?: string;
    start_time?: string;
    end_time?: string;
    duration?: number;
}

export interface PlanData {
    id: string;
    title: string;
    original_request: string;
    steps: PlanStep[];
    total_steps: number;
    completed_steps: number;
    progress_percentage: number;
    created_at: string;
    updated_at: string;
}

export interface LogEntry {
    id: string;
    timestamp: string;
    level: 'info' | 'warning' | 'error' | 'debug';
    message: string;
    category?: 'planning' | 'execution' | 'tool' | 'system';
    metadata?: Record<string, any>;
}

export interface CurrentExecution {
    step_index: number;
    step_text: string;
    agent_name: string;
    agent_description: string;
    tool_being_used?: string;
    tool_args?: Record<string, any>;
    progress_indicator?: string;
    start_time: string;
    estimated_duration?: number;
}

export interface MusaiState {
    current_plan?: PlanData;
    current_execution?: CurrentExecution;
    logs: LogEntry[];
    is_connected: boolean;
    is_executing: boolean;
    error?: string;
}

export interface WebSocketMessage {
    type: 'plan_update' | 'execution_update' | 'log_entry' | 'status_update' | 'error';
    data: any;
    timestamp: string;
}

export interface ToolInfo {
    name: string;
    description: string;
    icon: string;
    category: string;
}

export interface AgentInfo {
    name: string;
    description: string;
    capabilities: string[];
    is_active: boolean;
}
