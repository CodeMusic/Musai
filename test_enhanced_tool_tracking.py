#!/usr/bin/env python3
"""
Test script for enhanced tool tracking functionality.
"""

import asyncio
import json
from unittest.mock import AsyncMock, Mock


# Mock the necessary imports
class MockToolCall:
    def __init__(self, name, arguments):
        self.function = Mock()
        self.function.name = name
        self.function.arguments = json.dumps(arguments)


class MockExecutor:
    def __init__(self, tool_calls=None, recent_results=None):
        self.tool_calls = tool_calls or []
        self.recent_tool_results = recent_results or []


async def test_tool_extraction():
    """Test the tool extraction functionality."""

    # Test case 1: Tool calls with parameters
    executor1 = MockExecutor(
        [
            MockToolCall("search", {"query": "python tutorial", "engine": "google"}),
            MockToolCall(
                "python_execute", {"code": "print('hello')", "file": "test.py"}
            ),
        ]
    )

    # Test case 2: Recent tool results
    executor2 = MockExecutor(
        recent_results=[
            {
                "tool_name": "web_search",
                "tool_args": {"query": "machine learning", "count": 5},
            },
            {
                "tool_name": "file_operators",
                "tool_args": {"operation": "read", "path": "data.json"},
            },
        ]
    )

    # Test case 3: No tools
    executor3 = MockExecutor()

    # Import the method we want to test
    import os
    import sys

    sys.path.append(os.path.dirname(os.path.abspath(__file__)))

    from app.flow.planning import PlanningFlow

    # Create a mock planning flow instance
    flow = PlanningFlow({})

    # Test tool extraction
    tools1, details1 = flow._extract_tool_details(executor1)
    print(f"Test 1 - Tools: {tools1}")
    print(f"Test 1 - Details: {details1}")

    tools2, details2 = flow._extract_tool_details(executor2)
    print(f"Test 2 - Tools: {tools2}")
    print(f"Test 2 - Details: {details2}")

    tools3, details3 = flow._extract_tool_details(executor3)
    print(f"Test 3 - Tools: {tools3}")
    print(f"Test 3 - Details: {details3}")

    # Verify results
    assert tools1 == ["search", "python_execute"]
    assert "search(query: python tutorial, engine: google)" in details1
    assert "python_execute(code: print('hello'), file: test.py)" in details1

    assert tools2 == ["web_search", "file_operators"]
    assert "web_search(query: machine learning, count: 5)" in details2
    assert "file_operators(operation: read, path: data.json)" in details2

    assert tools3 == []
    assert details3 == []

    print("✅ All tool extraction tests passed!")


if __name__ == "__main__":
    asyncio.run(test_tool_extraction())
