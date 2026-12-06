import json
import time
from enum import Enum
from typing import Dict, List, Optional, Union
from uuid import uuid4

from pydantic import Field

from app.agent.base import BaseAgent
from app.config import config
from app.flow.base import BaseFlow
from app.flow.loop_detector import LoopDetected, global_loop_detector
from app.flow.plan_display import PlanDisplay
from app.llm import LLM
from app.llm_enhanced import EnhancedLLM
from app.logger import logger
from app.schema import AgentState, Message, ToolChoice
from app.tool import PlanningTool


class PlanStepStatus(str, Enum):
    """Enum class defining possible statuses of a plan step"""

    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    BLOCKED = "blocked"

    @classmethod
    def get_all_statuses(cls) -> list[str]:
        """Return a list of all possible step status values"""
        return [status.value for status in cls]

    @classmethod
    def get_active_statuses(cls) -> list[str]:
        """Return a list of values representing active statuses (not started or in progress)"""
        return [cls.NOT_STARTED.value, cls.IN_PROGRESS.value]

    @classmethod
    def get_status_marks(cls) -> Dict[str, str]:
        """Return a mapping of statuses to their marker symbols"""
        return {
            cls.COMPLETED.value: "[✓]",
            cls.IN_PROGRESS.value: "[→]",
            cls.BLOCKED.value: "[!]",
            cls.NOT_STARTED.value: "[ ]",
        }


class PlanningFlow(BaseFlow):
    """A flow that manages planning and execution of tasks using agents."""

    llm: LLM = Field(default_factory=lambda: LLM())
    planning_tool: PlanningTool = Field(default_factory=PlanningTool)
    executor_keys: List[str] = Field(default_factory=list)
    active_plan_id: str = Field(default_factory=lambda: f"plan_{int(time.time())}")
    current_step_index: Optional[int] = None

    def __init__(
        self, agents: Union[BaseAgent, List[BaseAgent], Dict[str, BaseAgent]], **data
    ):
        # Set executor keys before super().__init__
        if "executors" in data:
            data["executor_keys"] = data.pop("executors")

        # Set plan ID if provided
        if "plan_id" in data:
            data["active_plan_id"] = data.pop("plan_id")

        # Initialize the planning tool if not provided
        if "planning_tool" not in data:
            planning_tool = PlanningTool()
            data["planning_tool"] = planning_tool

        # Call parent's init with the processed data
        super().__init__(agents, **data)

        # Set executor_keys to all agent keys if not specified
        if not self.executor_keys:
            self.executor_keys = list(self.agents.keys())

    def get_executor(self, step_type: Optional[str] = None) -> BaseAgent:
        """
        Get an appropriate executor agent for the current step.
        Can be extended to select agents based on step type/requirements.
        """
        # If step type is provided and matches an agent key, use that agent
        if step_type and step_type in self.agents:
            return self.agents[step_type]

        # Otherwise use the first available executor or fall back to primary agent
        for key in self.executor_keys:
            if key in self.agents:
                return self.agents[key]

        # Fallback to primary agent
        return self.primary_agent

    async def execute(self, input_text: str) -> str:
        """Execute the planning flow with agents."""
        try:
            if not self.primary_agent:
                raise ValueError("No primary agent available")

            # Create initial plan if input provided
            if input_text:
                logger.info(
                    f"🎯 Creating execution plan for task: {input_text[:100]}{'...' if len(input_text) > 100 else ''}"
                )
                await self._create_initial_plan(input_text)

                # Verify plan was created successfully
                if self.active_plan_id not in self.planning_tool.plans:
                    logger.error(
                        f"Plan creation failed. Plan ID {self.active_plan_id} not found in planning tool."
                    )
                    return f"Failed to create plan for: {input_text}"

                # Log initial plan status
                if self.active_plan_id in self.planning_tool.plans:
                    plan_data = self.planning_tool.plans[self.active_plan_id]
                    total_steps = len(plan_data.get("steps", []))
                    logger.info(
                        f"📋 Plan created successfully with {total_steps} steps"
                    )
            else:
                logger.info("📋 Plan called without input")

            result = ""
            while True:
                # Get current step to execute
                self.current_step_index, step_info = await self._get_current_step_info()

                # Exit if no more steps or plan completed
                if self.current_step_index is None:
                    result += await self._finalize_plan()
                    break

                # Execute current step with appropriate agent
                step_type = step_info.get("type") if step_info else None
                executor = self.get_executor(step_type)
                step_result = await self._execute_step(executor, step_info)
                result += step_result + "\n"

                # Loop detection - check for recursive validation loops
                try:
                    step_data = {
                        "step_index": self.current_step_index,
                        "step_text": step_info.get("text", ""),
                        "step_type": step_type,
                        "result": step_result,
                    }
                    global_loop_detector.check_step(
                        f"step_{self.current_step_index}", step_data
                    )
                    global_loop_detector.record_step_completion(
                        f"step_{self.current_step_index}"
                    )
                except LoopDetected as e:
                    logger.error(f"🚨 Loop detected in planning flow: {e}")
                    result += f"\n🚨 Planning loop detected: {e}\n"
                    result += "Manual intervention required to break the recursive validation loop.\n"
                    break
                # Log plan progress after step completion
                if self.active_plan_id in self.planning_tool.plans:
                    plan_data = self.planning_tool.plans[self.active_plan_id]
                    total_steps = len(plan_data.get("steps", []))
                    completed_steps = sum(
                        1
                        for status in plan_data.get("step_statuses", [])
                        if status == "completed"
                    )
                    progress_percentage = (
                        (completed_steps / total_steps * 100) if total_steps > 0 else 0
                    )
                    logger.info(
                        f"📊 Plan Progress: {completed_steps}/{total_steps} steps completed ({progress_percentage:.1f}%)"
                    )

                # Check if agent wants to terminate
                if hasattr(executor, "state") and executor.state == AgentState.FINISHED:
                    break

            return result
        except Exception as e:
            logger.error(f"Error in PlanningFlow: {str(e)}")
            return f"Execution failed: {str(e)}"

    async def _create_initial_plan(self, request: str) -> None:
        """Create an initial plan based on the request using the flow's LLM and PlanningTool."""
        logger.info(f"Creating initial plan with ID: {self.active_plan_id}")

        system_message_content = (
            "You are a planning assistant. Create a concise, actionable plan with clear steps. "
            "Focus on key milestones rather than detailed sub-steps. "
            "Optimize for clarity and efficiency."
        )
        agents_description = []
        for key in self.executor_keys:
            if key in self.agents:
                agents_description.append(
                    {
                        "name": key.upper(),
                        "description": self.agents[key].description,
                    }
                )
        if len(agents_description) > 1:
            # Add description of agents to select
            system_message_content += (
                f"\nNow we have {agents_description} agents. "
                f"The infomation of them are below: {json.dumps(agents_description)}\n"
                "When creating steps in the planning tool, please specify the agent names using the format '[agent_name]'."
            )

        # Create a system message for plan creation
        system_message = Message.system_message(system_message_content)

        # Create a user message with the request
        user_message = Message.user_message(
            f"Create a reasonable plan with clear steps to accomplish the task: {request}"
        )

        # Call LLM with PlanningTool
        response = await self.llm.ask_tool_original(
            messages=[user_message],
            system_msgs=[system_message],
            tools=[self.planning_tool.to_param()],
            tool_choice=ToolChoice.AUTO,
        )

        # Process tool calls if present
        if response.tool_calls:
            for tool_call in response.tool_calls:
                if tool_call.function.name == "planning":
                    # Parse the arguments
                    args = tool_call.function.arguments
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            logger.error(f"Failed to parse tool arguments: {args}")
                            continue

                    # Debug: Log the arguments being passed
                    logger.info(f"🔍 Planning tool arguments: {args}")

                    # Ensure plan_id is set correctly and execute the tool
                    args["plan_id"] = self.active_plan_id

                    # Debug: Log the final arguments
                    logger.info(f"🔍 Final planning tool arguments: {args}")

                    try:
                        # Execute the tool via ToolCollection instead of directly
                        result = await self.planning_tool.execute(**args)
                        logger.info(f"Plan creation result: {str(result)}")
                    except TypeError as e:
                        logger.error(f"🚨 TypeError calling planning_tool.execute: {e}")
                        logger.error(f"🚨 Arguments that caused error: {args}")
                        logger.warning(
                            "🛠️ Check if PlanningTool expects different parameter names or structure."
                        )
                        # Try to create a default plan instead
                        await self._create_default_plan(request)
                        return

                    # Display beautiful plan guide after successful creation
                    await self._display_plan_guide(request)
                    return

        # If execution reached here, create a default plan
        logger.warning("Creating default plan")

        # Create default plan using the ToolCollection
        try:
            # Ensure we have a valid plan ID
            if not self.active_plan_id:
                self.active_plan_id = str(uuid4())
                logger.warning(
                    f"⚠️ No active_plan_id found. Generated new one: {self.active_plan_id}"
                )

            # Define the plan metadata
            title = f"Plan for: {request[:50]}{'...' if len(request) > 50 else ''}"
            steps = ["Analyze request", "Execute task", "Verify results"]

            # Execute tool
            await self.planning_tool.execute(
                command="create",
                plan_id=self.active_plan_id,
                title=title,
                steps=steps,
            )

        except TypeError as e:
            logger.error(f"🚨 TypeError calling planning_tool.execute: {e}")
            logger.warning(
                "🛠️ Check if PlanningTool expects different parameter names or structure."
            )
            raise

        except Exception as e:
            logger.exception(f"❌ Unexpected error during plan creation: {e}")
            raise

        # Display beautiful plan guide after default plan creation
        await self._display_plan_guide(request)

    async def _create_default_plan(self, request: str) -> None:
        """Create a default plan when LLM-generated plan fails."""
        logger.warning("Creating default plan due to LLM plan creation failure")

        try:
            # Ensure we have a valid plan ID
            if not self.active_plan_id:
                self.active_plan_id = str(uuid4())
                logger.warning(
                    f"⚠️ No active_plan_id found. Generated new one: {self.active_plan_id}"
                )

            # Define the plan metadata
            title = f"Plan for: {request[:50]}{'...' if len(request) > 50 else ''}"
            steps = ["Analyze request", "Execute task", "Verify results"]

            # Execute tool
            await self.planning_tool.execute(
                command="create",
                plan_id=self.active_plan_id,
                title=title,
                steps=steps,
            )

            logger.info("✅ Default plan created successfully")
            await self._display_plan_guide(request)

        except Exception as e:
            logger.exception(f"❌ Failed to create default plan: {e}")
            raise

    async def _display_plan_guide(self, original_request: str) -> None:
        """Display a beautiful program guide showing the original request and plan steps."""
        try:
            # Get the current plan data
            if self.active_plan_id not in self.planning_tool.plans:
                logger.warning(f"Plan {self.active_plan_id} not found for display")
                return

            plan_data = self.planning_tool.plans[self.active_plan_id]

            # Create and display the plan guide
            plan_display = PlanDisplay()
            plan_display.display_plan_guide(original_request, plan_data)

        except Exception as e:
            logger.error(f"Error displaying plan guide: {e}")
            # Fallback to simple logging
            logger.info(f"Plan created for request: {original_request}")

    async def _get_current_step_info(self) -> tuple[Optional[int], Optional[dict]]:
        """
        Parse the current plan to identify the first non-completed step's index and info.
        Returns (None, None) if no active step is found.
        """
        if (
            not self.active_plan_id
            or self.active_plan_id not in self.planning_tool.plans
        ):
            logger.error(f"Plan with ID {self.active_plan_id} not found")
            return None, None

        try:
            # Direct access to plan data from planning tool storage
            plan_data = self.planning_tool.plans[self.active_plan_id]
            steps = plan_data.get("steps", [])
            step_statuses = plan_data.get("step_statuses", [])

            # Find first non-completed step
            for i, step in enumerate(steps):
                if i >= len(step_statuses):
                    status = PlanStepStatus.NOT_STARTED.value
                else:
                    status = step_statuses[i]

                if status in PlanStepStatus.get_active_statuses():
                    # Extract step type/category if available
                    step_info = {"text": step}

                    # Try to extract step type from the text (e.g., [SEARCH] or [CODE])
                    import re

                    type_match = re.search(r"\[([A-Z_]+)\]", step)
                    if type_match:
                        step_info["type"] = type_match.group(1).lower()

                    # Mark current step as in_progress
                    try:
                        await self.planning_tool.execute(
                            command="mark_step",
                            plan_id=self.active_plan_id,
                            step_index=i,
                            step_status=PlanStepStatus.IN_PROGRESS.value,
                        )
                    except Exception as e:
                        logger.warning(f"Error marking step as in_progress: {e}")
                        # Update step status directly if needed
                        if i < len(step_statuses):
                            step_statuses[i] = PlanStepStatus.IN_PROGRESS.value
                        else:
                            while len(step_statuses) < i:
                                step_statuses.append(PlanStepStatus.NOT_STARTED.value)
                            step_statuses.append(PlanStepStatus.IN_PROGRESS.value)

                        plan_data["step_statuses"] = step_statuses

                    return i, step_info

            return None, None  # No active step found

        except Exception as e:
            logger.warning(f"Error finding current step index: {e}")
            return None, None

    async def _execute_step(self, executor: BaseAgent, step_info: dict) -> str:
        """Execute the current step with the specified agent using agent.run()."""
        # Prepare context for the agent with current plan status
        plan_status = await self._get_plan_text()
        step_text = step_info.get("text", f"Step {self.current_step_index}")

        # Enhanced logging for planning flow step execution
        step_type = step_info.get("type", "general")
        executor_name = executor.name
        executor_desc = executor.description or "No description"

        logger.info(
            f"📋 Planning Flow - Executing step {self.current_step_index}: '{step_text}'"
        )
        logger.info(f"🤖 Using agent: [{executor_name}] {executor_desc}")
        logger.info(f"🏷️ Step type: {step_type}")

        # Get information about previously completed steps to avoid repetition
        previous_tools_used = await self._get_previous_tools_used()

        # Create a prompt for the agent to execute the current step
        step_prompt = f"""
        CURRENT PLAN STATUS:
        {plan_status}

        YOUR CURRENT TASK:
        You are now working on step {self.current_step_index}: "{step_text}"

        PREVIOUS TOOLS USED IN THIS PLAN:
        {previous_tools_used}

        IMPORTANT GUIDELINES:
        1. Avoid repeating tools that have already been used unless absolutely necessary
        2. Check the previous tools list before selecting new tools to use
        3. If you need to use the same tool (like search), use different parameters/queries
        4. Focus on completing the current step efficiently without redundant operations
        5. If a tool was already used with similar parameters, consider alternative approaches

        Please only execute this current step using the appropriate tools. When you're done, provide a summary of what you accomplished.
        """

        # Use agent.run() to execute the step
        try:
            step_result = await executor.run(step_prompt)

            # Track tools used by the agent (if available)
            tools_used, tool_details = self._extract_tool_details(executor)

            # Record tools used in this step
            await self._record_tools_used(tools_used, tool_details)

            # Mark the step as completed after successful execution
            await self._mark_step_completed()

            return step_result
        except Exception as e:
            logger.error(f"Error executing step {self.current_step_index}: {e}")
            return f"Error executing step {self.current_step_index}: {str(e)}"

    async def _get_previous_tools_used(self) -> str:
        """Get a list of tools that have been used in previous steps of this plan."""
        if self.active_plan_id not in self.planning_tool.plans:
            return "No previous tools information available"

        plan_data = self.planning_tool.plans[self.active_plan_id]
        step_notes = plan_data.get("step_notes", [])

        tools_used = []
        tool_analysis = {}

        for i, note in enumerate(step_notes):
            if note and "tools used" in note.lower():
                tools_used.append(f"Step {i+1}: {note}")

                # Analyze tool usage patterns
                if "details:" in note.lower():
                    details_part = note.split("details:")[1].strip()
                    # Extract tool names and their usage frequency
                    for tool_detail in details_part.split(","):
                        tool_detail = tool_detail.strip()
                        if "(" in tool_detail and ")" in tool_detail:
                            tool_name = tool_detail.split("(")[0].strip()
                            if tool_name not in tool_analysis:
                                tool_analysis[tool_name] = []
                            tool_analysis[tool_name].append(f"Step {i+1}")

        # Create a summary of tool usage patterns
        summary = []
        if tool_analysis:
            summary.append("TOOL USAGE ANALYSIS:")
            for tool_name, steps in tool_analysis.items():
                if len(steps) > 1:
                    summary.append(
                        f"⚠️ {tool_name} used {len(steps)} times in steps: {', '.join(steps)}"
                    )
                else:
                    summary.append(f"✅ {tool_name} used once in step: {steps[0]}")
            summary.append("")

        if tools_used:
            return "\n".join(summary + tools_used)
        else:
            return "No tools have been used in previous steps yet."

    async def _record_tools_used(
        self, tools_used: list, tool_details: list = None
    ) -> None:
        """Record which tools were used in the current step with their parameters."""
        if self.current_step_index is None:
            return

        try:
            if self.active_plan_id in self.planning_tool.plans:
                plan_data = self.planning_tool.plans[self.active_plan_id]
                step_notes = plan_data.get("step_notes", [])

                # Ensure the step_notes list is long enough
                while len(step_notes) <= self.current_step_index:
                    step_notes.append("")

                # Record tools used with their parameters
                if tool_details:
                    tools_info = f"Tools used: {', '.join(tools_used)} | Details: {', '.join(tool_details)}"
                else:
                    tools_info = (
                        f"Tools used: {', '.join(tools_used)}"
                        if tools_used
                        else "No tools used"
                    )

                step_notes[self.current_step_index] = tools_info
                plan_data["step_notes"] = step_notes

                logger.info(
                    f"Recorded tools used in step {self.current_step_index}: {tools_used} with details: {tool_details}"
                )
        except Exception as e:
            logger.warning(f"Failed to record tools used: {e}")

    def _extract_tool_details(self, executor) -> tuple[list, list]:
        """Extract tool names and their parameters/details from the executor."""
        tools_used = []
        tool_details = []

        if hasattr(executor, "tool_calls") and executor.tool_calls:
            for call in executor.tool_calls:
                tool_name = call.function.name
                tools_used.append(tool_name)

                # Extract parameters for better tracking
                try:
                    args = json.loads(call.function.arguments or "{}")
                    if args:
                        # Create a summary of key parameters
                        param_summary = []
                        for key, value in args.items():
                            if isinstance(value, str) and len(value) > 50:
                                param_summary.append(f"{key}: {value[:50]}...")
                            else:
                                param_summary.append(f"{key}: {value}")
                        tool_details.append(f"{tool_name}({', '.join(param_summary)})")
                    else:
                        tool_details.append(f"{tool_name}()")
                except:
                    tool_details.append(f"{tool_name}(unknown_params)")

        elif hasattr(executor, "recent_tool_results") and executor.recent_tool_results:
            # Extract tool names from recent results
            for result in executor.recent_tool_results[-3:]:  # Last 3 results
                if "tool_name" in result:
                    tool_name = result["tool_name"]
                    tools_used.append(tool_name)

                    # Extract parameters if available
                    if "tool_args" in result:
                        args = result["tool_args"]
                        if isinstance(args, dict) and args:
                            param_summary = []
                            for key, value in args.items():
                                if isinstance(value, str) and len(value) > 50:
                                    param_summary.append(f"{key}: {value[:50]}...")
                                else:
                                    param_summary.append(f"{key}: {value}")
                            tool_details.append(
                                f"{tool_name}({', '.join(param_summary)})"
                            )
                        else:
                            tool_details.append(f"{tool_name}()")
                    else:
                        tool_details.append(f"{tool_name}(no_params)")

        return tools_used, tool_details

    async def _mark_step_completed(self) -> None:
        """Mark the current step as completed."""
        if self.current_step_index is None:
            return

        try:
            # Mark the step as completed
            await self.planning_tool.execute(
                command="mark_step",
                plan_id=self.active_plan_id,
                step_index=self.current_step_index,
                step_status=PlanStepStatus.COMPLETED.value,
            )
            logger.info(
                f"Marked step {self.current_step_index} as completed in plan {self.active_plan_id}"
            )
        except Exception as e:
            logger.warning(f"Failed to update plan status: {e}")
            # Update step status directly in planning tool storage
            if self.active_plan_id in self.planning_tool.plans:
                plan_data = self.planning_tool.plans[self.active_plan_id]
                step_statuses = plan_data.get("step_statuses", [])

                # Ensure the step_statuses list is long enough
                while len(step_statuses) <= self.current_step_index:
                    step_statuses.append(PlanStepStatus.NOT_STARTED.value)

                # Update the status
                step_statuses[self.current_step_index] = PlanStepStatus.COMPLETED.value
                plan_data["step_statuses"] = step_statuses

    async def _get_plan_text(self) -> str:
        """Get the current plan as formatted text."""
        try:
            result = await self.planning_tool.execute(
                command="get", plan_id=self.active_plan_id
            )
            return result.output if hasattr(result, "output") else str(result)
        except Exception as e:
            logger.error(f"Error getting plan: {e}")
            return self._generate_plan_text_from_storage()

    def _generate_plan_text_from_storage(self) -> str:
        """Generate plan text directly from storage if the planning tool fails."""
        try:
            if self.active_plan_id not in self.planning_tool.plans:
                return f"Error: Plan with ID {self.active_plan_id} not found"

            plan_data = self.planning_tool.plans[self.active_plan_id]
            title = plan_data.get("title", "Untitled Plan")
            steps = plan_data.get("steps", [])
            step_statuses = plan_data.get("step_statuses", [])
            step_notes = plan_data.get("step_notes", [])

            # Ensure step_statuses and step_notes match the number of steps
            while len(step_statuses) < len(steps):
                step_statuses.append(PlanStepStatus.NOT_STARTED.value)
            while len(step_notes) < len(steps):
                step_notes.append("")

            # Count steps by status
            status_counts = {status: 0 for status in PlanStepStatus.get_all_statuses()}

            for status in step_statuses:
                if status in status_counts:
                    status_counts[status] += 1

            completed = status_counts[PlanStepStatus.COMPLETED.value]
            total = len(steps)
            progress = (completed / total) * 100 if total > 0 else 0

            plan_text = f"Plan: {title} (ID: {self.active_plan_id})\n"
            plan_text += "=" * len(plan_text) + "\n\n"

            plan_text += (
                f"Progress: {completed}/{total} steps completed ({progress:.1f}%)\n"
            )
            plan_text += f"Status: {status_counts[PlanStepStatus.COMPLETED.value]} completed, {status_counts[PlanStepStatus.IN_PROGRESS.value]} in progress, "
            plan_text += f"{status_counts[PlanStepStatus.BLOCKED.value]} blocked, {status_counts[PlanStepStatus.NOT_STARTED.value]} not started\n\n"
            plan_text += "Steps:\n"

            status_marks = PlanStepStatus.get_status_marks()

            for i, (step, status, notes) in enumerate(
                zip(steps, step_statuses, step_notes)
            ):
                # Use status marks to indicate step status
                status_mark = status_marks.get(
                    status, status_marks[PlanStepStatus.NOT_STARTED.value]
                )

                plan_text += f"{i}. {status_mark} {step}\n"
                if notes:
                    plan_text += f"   Notes: {notes}\n"

            return plan_text
        except Exception as e:
            logger.error(f"Error generating plan text from storage: {e}")
            return f"Error: Unable to retrieve plan with ID {self.active_plan_id}"

    async def _finalize_plan(self) -> str:
        """Finalize the plan and provide a summary using the flow's LLM directly."""
        plan_text = await self._get_plan_text()

        # Create a summary using the flow's LLM directly
        try:
            system_message = Message.system_message(
                "You are a planning assistant. Your task is to summarize the completed plan."
            )

            user_message = Message.user_message(
                f"The plan has been completed. Here is the final plan status:\n\n{plan_text}\n\nPlease provide a summary of what was accomplished and any final thoughts."
            )

            response = await self.llm.ask(
                messages=[user_message], system_msgs=[system_message]
            )

            return f"Plan completed:\n\n{response}"
        except Exception as e:
            logger.error(f"Error finalizing plan with LLM: {e}")

            # Fallback to using an agent for the summary
            try:
                agent = self.primary_agent
                summary_prompt = f"""
                The plan has been completed. Here is the final plan status:

                {plan_text}

                Please provide a summary of what was accomplished and any final thoughts.
                """
                summary = await agent.run(summary_prompt)
                return f"Plan completed:\n\n{summary}"
            except Exception as e2:
                logger.error(f"Error finalizing plan with agent: {e2}")
                return "Plan completed. Error generating summary."
