#!/usr/bin/env python3
"""
Musai Web UI Integration Script

This script demonstrates how to integrate the Musai core with the web UI backend
by sending sample plan updates, execution updates, and log entries.

Usage:
    python integrate_with_musai.py

This will send sample data to the web UI backend running on localhost:8000
"""

import asyncio
import json
import os
import sys
import time
from datetime import datetime, timedelta

import aiohttp

# Add the parent directory to the path to import Musai modules
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))


class MusaiWebUIIntegration:
    def __init__(self, base_url="http://localhost:8000"):
        self.base_url = base_url
        self.session = None

    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()

    async def send_plan_update(self, plan_data):
        """Send a plan update to the web UI backend"""
        url = f"{self.base_url}/api/musai/plan_update"
        async with self.session.post(url, json=plan_data) as response:
            if response.status == 200:
                print(f"✅ Plan update sent successfully")
                return await response.json()
            else:
                print(f"❌ Failed to send plan update: {response.status}")
                return None

    async def send_execution_update(self, execution_data):
        """Send an execution update to the web UI backend"""
        url = f"{self.base_url}/api/musai/execution_update"
        async with self.session.post(url, json=execution_data) as response:
            if response.status == 200:
                print(f"✅ Execution update sent successfully")
                return await response.json()
            else:
                print(f"❌ Failed to send execution update: {response.status}")
                return None

    async def send_log_entry(self, log_data):
        """Send a log entry to the web UI backend"""
        url = f"{self.base_url}/api/musai/log"
        async with self.session.post(url, json=log_data) as response:
            if response.status == 200:
                print(f"✅ Log entry sent successfully")
                return await response.json()
            else:
                print(f"❌ Failed to send log entry: {response.status}")
                return None

    async def get_status(self):
        """Get the current status from the web UI backend"""
        url = f"{self.base_url}/api/musai/status"
        async with self.session.get(url) as response:
            if response.status == 200:
                return await response.json()
            else:
                print(f"❌ Failed to get status: {response.status}")
                return None


async def demo_integration():
    """Demonstrate the integration with sample data"""

    print("🚀 Starting Musai Web UI Integration Demo")
    print("=" * 50)

    async with MusaiWebUIIntegration() as integration:
        # Check if backend is running
        status = await integration.get_status()
        if not status:
            print("❌ Backend not running. Please start the backend first:")
            print("   cd web-ui/backend && python main.py")
            return

        print("✅ Backend is running")
        print(f"📊 Current status: {status['connected_clients']} connected clients")
        print()

        # Sample plan data
        plan_data = {
            "id": "demo_plan_001",
            "title": "Data Analysis Project",
            "original_request": "Analyze sales data and create visualizations",
            "steps": [
                {
                    "id": "step_1",
                    "text": "Load and validate sales data",
                    "status": "completed",
                    "tool_choice": "python_execute",
                    "notes": "Successfully loaded 10,000 records",
                    "start_time": (datetime.now() - timedelta(minutes=5)).isoformat(),
                    "end_time": (datetime.now() - timedelta(minutes=4)).isoformat(),
                    "duration": 60,
                },
                {
                    "id": "step_2",
                    "text": "Create data visualizations",
                    "status": "in_progress",
                    "tool_choice": "python_execute",
                    "notes": "Generating charts and graphs",
                    "start_time": (datetime.now() - timedelta(minutes=3)).isoformat(),
                },
                {
                    "id": "step_3",
                    "text": "Generate analysis report",
                    "status": "not_started",
                    "tool_choice": "file_operators",
                },
                {
                    "id": "step_4",
                    "text": "Export results",
                    "status": "not_started",
                    "tool_choice": "file_operators",
                },
            ],
            "total_steps": 4,
            "completed_steps": 1,
            "progress_percentage": 25.0,
            "created_at": (datetime.now() - timedelta(minutes=10)).isoformat(),
            "updated_at": datetime.now().isoformat(),
        }

        # Sample execution data
        execution_data = {
            "step_index": 1,
            "step_text": "Create data visualizations",
            "agent_name": "Data Analysis Agent",
            "agent_description": "Specialized in data processing and visualization",
            "tool_being_used": "python_execute",
            "tool_args": {
                "code": "import matplotlib.pyplot as plt\nimport pandas as pd\n# Create visualizations...",
                "file": "analysis_script.py",
            },
            "progress_indicator": "Generating charts...",
            "start_time": (datetime.now() - timedelta(minutes=3)).isoformat(),
            "estimated_duration": 180,
        }

        # Send initial data
        print("📋 Sending initial plan data...")
        await integration.send_plan_update(plan_data)
        await asyncio.sleep(1)

        print("⚡ Sending execution update...")
        await integration.send_execution_update(execution_data)
        await asyncio.sleep(1)

        # Send sample log entries
        log_entries = [
            {
                "timestamp": datetime.now().isoformat(),
                "level": "info",
                "message": "🎯 Starting data analysis project",
                "category": "planning",
            },
            {
                "timestamp": datetime.now().isoformat(),
                "level": "info",
                "message": "📊 Loaded sales data successfully (10,000 records)",
                "category": "execution",
            },
            {
                "timestamp": datetime.now().isoformat(),
                "level": "info",
                "message": "🔧 Using tool: python_execute for data visualization",
                "category": "tool",
            },
            {
                "timestamp": datetime.now().isoformat(),
                "level": "warning",
                "message": "⚠️ Large dataset detected, processing may take longer",
                "category": "system",
            },
        ]

        print("📝 Sending log entries...")
        for log_entry in log_entries:
            await integration.send_log_entry(log_entry)
            await asyncio.sleep(0.5)

        # Simulate progress updates
        print("🔄 Simulating progress updates...")
        for i in range(3):
            # Update progress indicator
            execution_data["progress_indicator"] = f"Processing chart {i+1}/3..."
            await integration.send_execution_update(execution_data)

            # Add progress log
            await integration.send_log_entry(
                {
                    "timestamp": datetime.now().isoformat(),
                    "level": "info",
                    "message": f"📈 Generated chart {i+1}/3",
                    "category": "execution",
                }
            )

            await asyncio.sleep(2)

        # Complete the step
        print("✅ Completing current step...")
        plan_data["steps"][1]["status"] = "completed"
        plan_data["steps"][1]["end_time"] = datetime.now().isoformat()
        plan_data["steps"][1]["duration"] = 180
        plan_data["completed_steps"] = 2
        plan_data["progress_percentage"] = 50.0
        plan_data["updated_at"] = datetime.now().isoformat()

        await integration.send_plan_update(plan_data)

        # Clear execution
        execution_data = None
        await integration.send_execution_update(execution_data)

        print("🎉 Demo completed!")
        print("\n📱 Check your web UI at http://localhost:8000 to see the updates")


def main():
    """Main function to run the integration demo"""
    try:
        asyncio.run(demo_integration())
    except KeyboardInterrupt:
        print("\n⏹️ Demo interrupted by user")
    except Exception as e:
        print(f"❌ Error running demo: {e}")


if __name__ == "__main__":
    main()
