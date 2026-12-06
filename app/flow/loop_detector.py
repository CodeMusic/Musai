"""
Loop Detection for Musai Planning System

Implements circuit breaker patterns to prevent recursive validation loops
where agents get stuck re-discovering the same plans.
"""

import hashlib
import json
import logging
from collections import defaultdict
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class LoopDetected(Exception):
    """Exception raised when a planning loop is detected."""

    pass


class LoopDetector:
    """
    Detects and prevents recursive planning loops.

    Implements:
    1. Hash-based step comparison
    2. Retry count limits
    3. Circuit breaker pattern
    """

    def __init__(self, max_retries: int = 2, history_size: int = 5):
        self.max_retries = max_retries
        self.history_size = history_size
        self.step_history: List[str] = []
        self.retry_counts: Dict[str, int] = defaultdict(int)
        self.circuit_breaker_tripped = False

    def _compute_hash(self, step_data: Any) -> str:
        """Compute a hash of the step data for comparison."""
        if isinstance(step_data, (dict, list)):
            serialized = json.dumps(step_data, sort_keys=True, default=str)
        else:
            serialized = str(step_data)

        return hashlib.md5(serialized.encode()).hexdigest()

    def check_step(self, step_id: str, step_data: Any) -> None:
        """
        Check if the current step represents a loop.

        Raises:
            LoopDetected: If a loop is detected
        """
        if self.circuit_breaker_tripped:
            raise LoopDetected(
                "Circuit breaker is tripped - manual intervention required"
            )

        current_hash = self._compute_hash(step_data)

        # Check retry count
        if self.retry_counts[step_id] >= self.max_retries:
            raise LoopDetected(
                f"Step {step_id} has exceeded max retry count ({self.max_retries})"
            )

        # Check for hash-based loops
        if current_hash in self.step_history[-3:]:
            logger.error(f"Hash-based loop detected for step {step_id}")
            raise LoopDetected(
                "Step content is repeating - possible recursive validation loop"
            )

        # Enhanced semantic loop detection
        if self._detect_semantic_loop(step_data):
            logger.error(f"Semantic loop detected for step {step_id}")
            raise LoopDetected(
                "Similar actions are being repeated - consider different approach"
            )

        # Add to history
        self.step_history.append(current_hash)
        self.retry_counts[step_id] += 1

        # Maintain history size
        if len(self.step_history) > self.history_size:
            self.step_history.pop(0)

    def _detect_semantic_loop(self, step_data: Any) -> bool:
        """Detect semantic loops by analyzing tool usage patterns and content similarity."""
        if not isinstance(step_data, dict):
            return False

        # Check for repeated tool usage patterns
        if "step_type" in step_data and "result" in step_data:
            step_type = step_data["step_type"]
            result = str(step_data["result"])

            # Look for repeated search patterns with similar parameters
            if "search" in step_type.lower() or "web_search" in step_type.lower():
                # Check if we've seen similar search results recently
                for past_hash in self.step_history[-5:]:
                    # This is a simplified check - in practice you'd want more sophisticated
                    # semantic similarity detection
                    if "search" in str(past_hash).lower():
                        return True

            # Check for repeated tool names in results
            tool_indicators = ["search", "browser", "python_execute", "file_operators"]
            tool_count = sum(1 for tool in tool_indicators if tool in result.lower())
            if tool_count > 2:  # If multiple tools mentioned, might be repetitive
                return True

        # Enhanced parameter-based repetition detection
        if "result" in step_data:
            result = str(step_data["result"])

            # Look for repeated tool calls with similar parameters
            import re

            # Extract tool calls with parameters from the result
            tool_call_pattern = r"(\w+)\(([^)]*)\)"
            tool_calls = re.findall(tool_call_pattern, result)

            # Check for repeated tool calls with similar parameters
            for tool_name, params in tool_calls:
                if tool_name.lower() in ["search", "web_search", "google_search"]:
                    # For search tools, check if similar queries are being repeated
                    param_words = re.findall(r"\b\w+\b", params.lower())
                    if len(param_words) > 0:
                        # Check if we've seen similar parameter patterns recently
                        for past_hash in self.step_history[-3:]:
                            if any(
                                word in str(past_hash).lower()
                                for word in param_words[:3]
                            ):
                                return True

                elif tool_name.lower() in ["python_execute", "file_operators"]:
                    # For file operations, check for repeated file paths
                    file_paths = re.findall(r"[\w/\\\.-]+\.(py|txt|json|md)", params)
                    for path in file_paths:
                        for past_hash in self.step_history[-3:]:
                            if path in str(past_hash):
                                return True

        return False

    def record_step_completion(self, step_id: str) -> None:
        """Record successful step completion to reset retry count."""
        self.retry_counts[step_id] = 0

    def trip_circuit_breaker(self) -> None:
        """Manually trip the circuit breaker for emergency stop."""
        self.circuit_breaker_tripped = True
        logger.critical("Circuit breaker manually tripped")

    def reset_circuit_breaker(self) -> None:
        """Reset the circuit breaker."""
        self.circuit_breaker_tripped = False
        self.step_history.clear()
        self.retry_counts.clear()
        logger.info("Circuit breaker reset")


# Global instance
global_loop_detector = LoopDetector()


def detect_loop_manual(step_id: str, step_data: Any) -> bool:
    """Manual loop detection for debugging."""
    try:
        global_loop_detector.check_step(step_id, step_data)
        return False
    except LoopDetected:
        return True


def inject_circuit_breaker() -> None:
    """Manually inject a circuit breaker for emergency stop."""
    global_loop_detector.trip_circuit_breaker()


def reset_loop_detection() -> None:
    """Reset all loop detection state."""
    global_loop_detector.reset_circuit_breaker()
