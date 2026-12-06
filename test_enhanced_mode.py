#!/usr/bin/env python3
"""
Test script to verify enhanced mode functionality in llm_enhanced.py
"""

import asyncio
import sys
from pathlib import Path

# Add the app directory to the path
sys.path.insert(0, str(Path(__file__).parent))

from app.flow.vision_router import vision_router
from app.llm_enhanced import create_enhanced_llm


async def test_enhanced_mode():
    """Test the enhanced mode functionality."""
    print("🧪 Testing Enhanced LLM Mode...")

    # Test 1: Basic enhanced mode creation
    print("\n1. Testing enhanced mode creation...")
    try:
        enhanced_llm = create_enhanced_llm("default", enhanced_mode=True)
        print(f"✅ Enhanced LLM created successfully")
        print(f"   - Enhanced mode: {enhanced_llm.enhanced_mode}")
        print(f"   - Base config: {enhanced_llm.base_config_name}")
    except Exception as e:
        print(f"❌ Failed to create enhanced LLM: {e}")
        return False

    # Test 2: Vision router functionality
    print("\n2. Testing vision router...")

    # Test text-only content
    text_message = "Hello, this is a simple text message."
    routing = vision_router.route_request(text_message)
    print(f"   Text message routing: {routing['config']} - {routing['reason']}")

    # Test image content
    image_message = "Here is an image: data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    routing = vision_router.route_request(image_message)
    print(f"   Image message routing: {routing['config']} - {routing['reason']}")

    # Test file path content
    file_message = "Please analyze this screenshot: /path/to/screenshot.png"
    routing = vision_router.route_request(file_message)
    print(f"   File path routing: {routing['config']} - {routing['reason']}")

    # Test 3: Enhanced mode routing logic
    print("\n3. Testing enhanced mode routing...")

    # Test tool call in enhanced mode
    tool_call_message = "Execute this tool call with parameters"
    optimal_config = enhanced_llm._get_optimal_config(
        tool_call_message, is_tool_call=True
    )
    print(f"   Tool call routing (enhanced mode): {optimal_config}")

    # Test vision request in enhanced mode
    vision_message = "Analyze this image: data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    optimal_config = enhanced_llm._get_optimal_config(
        vision_message, is_tool_call=False
    )
    print(f"   Vision request routing (enhanced mode): {optimal_config}")

    print("\n✅ All tests completed successfully!")
    return True


async def test_file_saving():
    """Test the file saving functionality."""
    print("\n🧪 Testing File Saving Enhancement...")

    try:
        from app.agent.toolcall import ToolCallAgent

        # Create a test agent
        agent = ToolCallAgent()

        # Test file operation tracking
        print("1. Testing file operation tracking...")
        agent._track_file_operation(
            "create", "/workspace/test.py", "print('Hello, World!')"
        )
        print(f"   Tracked operations: {len(agent.file_operations)}")

        # Test auto-save detection
        print("2. Testing auto-save detection...")
        should_save = agent._should_auto_save("str_replace_editor", {"path": "test.py"})
        print(f"   Should auto-save str_replace_editor: {should_save}")

        should_save = agent._should_auto_save(
            "browser_use", {"url": "https://example.com"}
        )
        print(f"   Should auto-save browser_use: {should_save}")

        # Test file operation extraction
        print("3. Testing file operation extraction...")
        result = "File created successfully at: /workspace/test.py"
        file_ops = agent._extract_file_operations_from_result(
            "str_replace_editor", result
        )
        print(f"   Extracted operations: {len(file_ops)}")

        print("✅ File saving tests completed successfully!")
        return True

    except Exception as e:
        print(f"❌ File saving tests failed: {e}")
        return False


async def main():
    """Run all tests."""
    print("🚀 Starting Enhanced Mode Tests...")

    # Test enhanced mode
    enhanced_success = await test_enhanced_mode()

    # Test file saving
    file_success = await test_file_saving()

    if enhanced_success and file_success:
        print("\n🎉 All tests passed!")
        return 0
    else:
        print("\n❌ Some tests failed!")
        return 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
