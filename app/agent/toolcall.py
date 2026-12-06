import asyncio
import json
import re
from typing import Any, List, Optional, Union

from pydantic import Field

from app.agent.react import ReActAgent
from app.exceptions import TokenLimitExceeded
from app.logger import logger
from app.prompt.toolcall import NEXT_STEP_PROMPT, SYSTEM_PROMPT
from app.schema import (
    TOOL_CHOICE_TYPE,
    AgentState,
    Function,
    Message,
    ToolCall,
    ToolChoice,
)
from app.tool import CreateChatCompletion, Terminate, ToolCollection

TOOL_CALL_REQUIRED = "Tool calls required but none provided"


class ToolCallAgent(ReActAgent):
    """Base agent class for handling tool/function calls with enhanced abstraction"""

    name: str = "toolcall"
    description: str = "an agent that can execute tool calls."

    system_prompt: str = SYSTEM_PROMPT
    next_step_prompt: str = NEXT_STEP_PROMPT

    available_tools: ToolCollection = ToolCollection(
        CreateChatCompletion(), Terminate()
    )
    tool_choices: TOOL_CHOICE_TYPE = ToolChoice.AUTO  # type: ignore
    special_tool_names: List[str] = Field(default_factory=lambda: [Terminate().name])

    tool_calls: List[ToolCall] = Field(default_factory=list)
    current_base64_image: Optional[str] = None

    # Loop detection for preventing infinite retries
    recent_tool_results: List[dict] = Field(default_factory=list)
    max_result_history: int = Field(default=10)
    loop_detection_threshold: int = Field(default=2)

    # Enhanced monitoring and backoff
    tool_failure_counts: dict = Field(default_factory=dict)  # Track failures per tool
    max_tool_failures: int = Field(
        default=5
    )  # Max failures before suggesting alternatives

    # File operation tracking
    file_operations: List[dict] = Field(default_factory=list)  # Track file operations
    auto_save_files: bool = Field(default=True)  # Enable automatic file saving

    max_steps: int = 30
    max_observe: Optional[Union[int, bool]] = None

    def _is_similar_result(self, result1: str, result2: str) -> bool:
        """Check if two results are substantially similar (indicating a loop)."""
        if not result1 or not result2:
            return False

        # Remove timestamps and variable content for comparison
        import re

        clean1 = re.sub(r"\d{4}-\d{2}-\d{2}.*?\|", "", result1)
        clean1 = re.sub(r"step \d+", "step X", clean1.lower())
        clean2 = re.sub(r"\d{4}-\d{2}-\d{2}.*?\|", "", result2)
        clean2 = re.sub(r"step \d+", "step X", clean2.lower())

        # For very short results (like single words), require exact match
        if len(clean1) < 50 or len(clean2) < 50:
            return clean1.strip() == clean2.strip()

        # For longer results, check similarity ratio
        from difflib import SequenceMatcher

        similarity = SequenceMatcher(None, clean1, clean2).ratio()
        return similarity > 0.85  # 85% similarity threshold

    def _detect_tool_loop(self, tool_name: str, tool_args: dict, result: str) -> bool:
        """Detect if we're in a tool execution loop."""
        current_call = {
            "tool_name": tool_name,
            "tool_args": tool_args,
            "result": str(result),
            "step": self.current_step,
        }

        # Check for similar recent calls
        similar_count = 0
        for past_call in self.recent_tool_results[-5:]:  # Check last 5 calls
            if (
                past_call["tool_name"] == tool_name
                and past_call["tool_args"] == tool_args
                and self._is_similar_result(past_call["result"], current_call["result"])
            ):
                similar_count += 1

        # Add current call to history
        self.recent_tool_results.append(current_call)

        # Keep history size manageable
        if len(self.recent_tool_results) > self.max_result_history:
            self.recent_tool_results.pop(0)

        is_loop = similar_count >= self.loop_detection_threshold
        if is_loop:
            logger.warning(
                f"🔄 LOOP DETECTED: Tool '{tool_name}' has returned similar results {similar_count + 1} times"
            )
        return is_loop

    def _handle_detected_loop(self, tool_name: str, result: str) -> str:
        """Handle detected tool execution loops with psychological awareness."""
        logger.warning(f"🔄 Detected potential loop in tool '{tool_name}'")

        # Add loop detection to memory for context
        self.update_memory(
            "system",
            f"Loop detected in tool '{tool_name}'. Consider alternative approaches.",
        )

        # Provide guidance for breaking the loop
        guidance = f"""
🔄 Loop Detection Alert:
- Tool '{tool_name}' appears to be executing in a loop
- Consider trying a different approach or tool
- Review the current task and see if there's a simpler solution
- If stuck, consider asking for human guidance

Current result: {result[:200]}...
"""
        return guidance

    def _track_file_operation(
        self, operation_type: str, file_path: str, content: Optional[str] = None
    ):
        """
        Track file operations for automatic saving and monitoring.

        Args:
            operation_type: Type of operation (create, modify, delete)
            file_path: Path to the file
            content: File content (for create/modify operations)
        """
        operation = {
            "type": operation_type,
            "path": file_path,
            "content": content,
            "step": self.current_step,
            "timestamp": asyncio.get_event_loop().time(),
        }

        self.file_operations.append(operation)
        logger.info(f"📁 Tracked file operation: {operation_type} -> {file_path}")

        # Auto-save if enabled
        if self.auto_save_files and content is not None:
            self._auto_save_file(file_path, content)

    def _auto_save_file(self, file_path: str, content: str):
        """
        Automatically save file content to ensure persistence.

        Args:
            file_path: Path to save the file
            content: Content to save
        """
        try:
            # Import here to avoid circular imports
            from pathlib import Path

            from app.tool.file_operators import LocalFileOperator, SandboxFileOperator

            # Determine if we're in sandbox or local environment
            if file_path.startswith("/workspace") or file_path.startswith("/"):
                # Sandbox environment
                operator = SandboxFileOperator()
            else:
                # Local environment
                operator = LocalFileOperator()

            # Ensure parent directory exists
            parent_dir = Path(file_path).parent
            if parent_dir != Path(file_path).root:
                asyncio.create_task(operator.create_directory(parent_dir, parents=True))

            # Save the file
            asyncio.create_task(operator.write_file(file_path, content))
            logger.info(f"💾 Auto-saved file: {file_path}")

        except Exception as e:
            logger.warning(f"⚠️ Failed to auto-save file {file_path}: {e}")

    def _extract_file_operations_from_result(
        self, tool_name: str, result: str
    ) -> List[dict]:
        """
        Extract file operations from tool results for tracking.

        Args:
            tool_name: Name of the tool that was executed
            result: Result from the tool execution

        Returns:
            List of detected file operations
        """
        file_operations = []

        # Look for file creation/modification patterns in results
        if tool_name in ["str_replace_editor", "file_operators"]:
            # Common patterns for file operations
            patterns = [
                r"File created successfully at: (.+)",
                r"File (.+) has been edited",
                r"Created file: (.+)",
                r"Modified file: (.+)",
                r"Saved to: (.+)",
            ]

            for pattern in patterns:
                matches = re.findall(pattern, result, re.IGNORECASE)
                for match in matches:
                    file_operations.append(
                        {
                            "type": (
                                "create" if "created" in result.lower() else "modify"
                            ),
                            "path": match.strip(),
                            "content": None,  # Content not available from result
                            "step": self.current_step,
                        }
                    )

        return file_operations

    def _should_auto_save(self, tool_name: str, args: dict) -> bool:
        """
        Determine if a tool operation should trigger auto-save.

        Args:
            tool_name: Name of the tool
            args: Tool arguments

        Returns:
            True if auto-save should be triggered
        """
        # File-related tools that should trigger auto-save
        file_tools = [
            "str_replace_editor",
            "file_operators",
            "create_file",
            "write_file",
            "edit_file",
        ]

        if tool_name in file_tools:
            return True

        # Check if args contain file paths
        if args:
            arg_str = str(args).lower()
            if any(
                ext in arg_str
                for ext in [".py", ".js", ".html", ".css", ".txt", ".md", ".json"]
            ):
                return True

        return False

    def _parse_tool_calls_from_content(self, content: str) -> List[ToolCall]:
        """
        Parse tool calls from content when LLM returns tool call info as text.
        This is a fallback for when the model doesn't properly format tool calls.
        """
        tool_calls = []

        try:
            # First try to parse the entire content as JSON if it looks like a single tool call
            content_stripped = content.strip()
            if content_stripped.startswith("{") and content_stripped.endswith("}"):
                try:
                    tool_data = json.loads(content_stripped)
                    if "name" in tool_data and "arguments" in tool_data:
                        # Create a proper ToolCall object
                        function = Function(
                            name=tool_data["name"],
                            arguments=(
                                json.dumps(tool_data["arguments"])
                                if isinstance(tool_data["arguments"], dict)
                                else tool_data["arguments"]
                            ),
                        )
                        tool_call = ToolCall(
                            id="call_0",
                            function=function,
                            type="function",
                        )

                        # Verify the tool exists
                        if tool_data["name"] in self.available_tools.tool_map:
                            tool_calls.append(tool_call)
                            logger.info(
                                f"📝 Parsed single tool call from content: {tool_data['name']}"
                            )
                            return tool_calls
                except json.JSONDecodeError:
                    pass

            # Try to find JSON-like structures in the content using improved regex
            # This handles the format from the logs: {"name": "...", "arguments": {...}}
            json_pattern = (
                r'\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{[^}]*\}\s*\}'
            )
            matches = re.findall(json_pattern, content, re.DOTALL)

            for i, match in enumerate(matches):
                try:
                    # Parse the JSON-like structure
                    tool_data = json.loads(match)

                    # Check if it has the expected structure
                    if "name" in tool_data and "arguments" in tool_data:
                        # Create a proper ToolCall object
                        function = Function(
                            name=tool_data["name"],
                            arguments=(
                                json.dumps(tool_data["arguments"])
                                if isinstance(tool_data["arguments"], dict)
                                else tool_data["arguments"]
                            ),
                        )
                        tool_call = ToolCall(
                            id=f"call_{i}",
                            function=function,
                            type="function",
                        )

                        # Verify the tool exists
                        if tool_data["name"] in self.available_tools.tool_map:
                            tool_calls.append(tool_call)
                            logger.info(
                                f"📝 Parsed tool call from content: {tool_data['name']}"
                            )

                except json.JSONDecodeError:
                    continue

        except Exception as e:
            logger.debug(f"Failed to parse tool calls from content: {e}")

        return tool_calls

    async def think(self) -> bool:
        """Process current state and decide next actions using tools"""
        logger.info(f"🧠 Starting think process for step {self.current_step}...")

        if self.next_step_prompt:
            logger.info("📝 Adding next step prompt to messages...")
            user_msg = Message.user_message(self.next_step_prompt)
            self.messages += [user_msg]

        try:
            logger.info("🤖 Calling LLM with tool options...")
            # Get response with tool options
            response = await self.llm.ask_tool_original(
                messages=self.messages,
                system_msgs=(
                    [Message.system_message(self.system_prompt)]
                    if self.system_prompt
                    else None
                ),
                tools=self.available_tools.to_params(),
                tool_choice=self.tool_choices,
            )
            logger.info("✅ LLM response received successfully")
        except ValueError:
            logger.error("❌ LLM call failed with ValueError")
            raise
        except Exception as e:
            logger.error(f"❌ LLM call failed with exception: {str(e)}")
            # Check if this is a RetryError containing TokenLimitExceeded
            if hasattr(e, "__cause__") and isinstance(e.__cause__, TokenLimitExceeded):
                token_limit_error = e.__cause__
                logger.error(
                    f"🚨 Token limit error (from RetryError): {token_limit_error}"
                )
                self.memory.add_message(
                    Message.assistant_message(
                        f"Maximum token limit reached, cannot continue execution: {str(token_limit_error)}"
                    )
                )
                self.state = AgentState.FINISHED
                return False
            raise

        logger.info("🔍 Processing LLM response...")
        self.tool_calls = tool_calls = (
            response.tool_calls if response and response.tool_calls else []
        )
        content = response.content if response and response.content else ""

        # Fallback: If no tool_calls but content contains tool call information
        if not tool_calls and content and self.tool_choices != ToolChoice.NONE:
            logger.info("🔄 Attempting fallback tool call parsing...")
            parsed_tool_calls = self._parse_tool_calls_from_content(content)
            if parsed_tool_calls:
                self.tool_calls = tool_calls = parsed_tool_calls
                logger.info(
                    f"🔧 Applied fallback tool call parsing, found {len(tool_calls)} tools"
                )

        # Log response info
        logger.info(f"✨ {self.name}'s thoughts: {content}")
        logger.info(
            f"🛠️ {self.name} selected {len(tool_calls) if tool_calls else 0} tools to use"
        )
        if tool_calls:
            logger.info(
                f"🧰 Tools being prepared: {[call.function.name for call in tool_calls]}"
            )
            logger.info(f"🔧 Tool arguments: {tool_calls[0].function.arguments}")

        try:
            if response is None:
                logger.error("❌ No response received from the LLM")
                raise RuntimeError("No response received from the LLM")

            # Handle different tool_choices modes
            if self.tool_choices == ToolChoice.NONE:
                if tool_calls:
                    logger.warning(
                        f"🤔 Hmm, {self.name} tried to use tools when they weren't available!"
                    )
                if content:
                    self.memory.add_message(Message.assistant_message(content))
                    logger.info("✅ Added content message to memory")
                    return True
                logger.warning("⚠️ No content and no tools available")
                return False

            # Create and add assistant message
            logger.info("📝 Creating assistant message...")
            assistant_msg = (
                Message.from_tool_calls(content=content, tool_calls=self.tool_calls)
                if self.tool_calls
                else Message.assistant_message(content)
            )
            self.memory.add_message(assistant_msg)
            logger.info(
                f"💾 Added assistant message to memory (total: {len(self.memory.messages)})"
            )

            if self.tool_choices == ToolChoice.REQUIRED and not self.tool_calls:
                logger.info(
                    "🔄 Tool choice is REQUIRED but no tools selected - continuing"
                )
                return True  # Will be handled in act()

            # For 'auto' mode, continue with content if no commands but content exists
            if self.tool_choices == ToolChoice.AUTO and not self.tool_calls:
                logger.info(
                    f"🔄 Auto mode with no tools - continuing with content: {bool(content)}"
                )
                return bool(content)

            logger.info(
                f"✅ Think process completed - returning {bool(self.tool_calls)}"
            )
            return bool(self.tool_calls)
        except Exception as e:
            logger.error(f"🚨 Oops! The {self.name}'s thinking process hit a snag: {e}")
            self.memory.add_message(
                Message.assistant_message(
                    f"Error encountered while processing: {str(e)}"
                )
            )
            return False

    async def act(self) -> str:
        """Execute tool calls and handle their results"""
        if not self.tool_calls:
            if self.tool_choices == ToolChoice.REQUIRED:
                raise ValueError(TOOL_CALL_REQUIRED)

            # Return last message content if no tool calls
            return self.messages[-1].content or "No content or commands to execute"

        results = []
        for command in self.tool_calls:
            # Reset base64_image for each tool call
            self.current_base64_image = None

            result = await self.execute_tool(command)

            if self.max_observe:
                result = result[: self.max_observe]

            logger.info(
                f"✅ Tool '{command.function.name}' completed successfully! Result length: {len(str(result))} chars"
            )

            # Add tool response to memory
            tool_msg = Message.tool_message(
                content=result,
                tool_call_id=command.id,
                name=command.function.name,
                base64_image=self.current_base64_image,
            )
            self.memory.add_message(tool_msg)
            results.append(result)

        return "\n\n".join(results)

    async def step(self) -> str:
        """Execute a single step in the agent's workflow."""
        logger.info(f"🔍 Starting ToolCallAgent step {self.current_step}...")

        # Check if we should continue
        if not await self.think():
            logger.info("🤔 Agent decided to stop thinking - finishing execution")
            self.state = AgentState.FINISHED
            return "Agent finished execution"

        # Get the latest message
        if not self.memory.messages:
            logger.warning("⚠️ No messages in memory - cannot proceed")
            return "No messages to process"

        latest_message = self.memory.messages[-1]
        logger.info(f"📝 Processing latest message: {latest_message.role}")

        # Check if the message has tool calls
        if not latest_message.tool_calls:
            logger.info("💬 No tool calls in message - returning content")
            return latest_message.content or "No content"

        # Execute tool calls
        logger.info(
            f"🔧 Found {len(latest_message.tool_calls)} tool call(s) to execute"
        )

        results = []
        for i, tool_call in enumerate(latest_message.tool_calls):
            logger.info(
                f"🔧 Executing tool call {i+1}/{len(latest_message.tool_calls)}: {tool_call.function.name}"
            )

            try:
                result = await self.execute_tool(tool_call)
                results.append(result)
                logger.info(f"✅ Tool call {i+1} completed successfully")
            except Exception as e:
                error_msg = f"Tool call {i+1} failed: {str(e)}"
                logger.error(f"❌ {error_msg}")
                results.append(f"Error: {error_msg}")

        # Combine results
        combined_result = "\n".join(results)
        logger.info(
            f"📋 Step {self.current_step} completed with {len(results)} tool call results"
        )

        return combined_result

    async def execute_tool(self, command: ToolCall) -> str:
        """Execute a single tool call with robust error handling and file tracking"""
        if not command or not command.function or not command.function.name:
            return "Error: Invalid command format"

        name = command.function.name
        if name not in self.available_tools.tool_map:
            return f"Error: Unknown tool '{name}'"

        try:
            # Parse arguments
            args = json.loads(command.function.arguments or "{}")

            # Execute the tool with timeout protection
            logger.info(f"🔧 Activating tool: '{name}' with args: {args}")

            # Track tool usage for monitoring
            if name not in self.tool_failure_counts:
                self.tool_failure_counts[name] = 0

            # Check if this tool operation should trigger auto-save
            should_auto_save = self._should_auto_save(name, args)

            # Add timeout protection for tool execution
            try:
                logger.info(f"⏱️ Executing tool '{name}'... (timeout: 300 seconds)")
                result = await asyncio.wait_for(
                    self.available_tools.execute(name=name, tool_input=args),
                    timeout=300,  # 5 minute timeout for tool execution
                )
                logger.info(f"✅ Tool '{name}' completed successfully")
            except asyncio.TimeoutError:
                error_msg = f"⏰ Tool '{name}' timed out after 300 seconds"
                logger.error(error_msg)
                return f"Error: {error_msg}"

            # Track file operations if this was a file-related tool
            if should_auto_save:
                # Extract file operations from the result
                file_ops = self._extract_file_operations_from_result(name, str(result))
                for op in file_ops:
                    self._track_file_operation(
                        op["type"], op["path"], op.get("content")
                    )

            # Format result for display (standard case)
            if name == "planning":
                # Enhanced logging for planning tool
                logger.info(f"📋 PLANNING TOOL RESULT:\n{str(result)}")
                observation = (
                    f"📋 PLANNING RESULT:\n{str(result)}"
                    if result
                    else f"Cmd `{name}` completed with no output"
                )
            else:
                observation = (
                    f"Observed output of cmd `{name}` executed:\n{str(result)}"
                    if result
                    else f"Cmd `{name}` completed with no output"
                )

            # **FAILURE TRACKING**: Monitor tool failures for exponential backoff
            if hasattr(result, "error") and result.error:
                self.tool_failure_counts[name] += 1
                logger.warning(
                    f"⚠️ Tool '{name}' failed (failure count: {self.tool_failure_counts[name]}): {result.error}"
                )
            else:
                # Reset failure count on success
                self.tool_failure_counts[name] = 0

            return observation

        except Exception as e:
            # Track failures
            if name not in self.tool_failure_counts:
                self.tool_failure_counts[name] = 0
            self.tool_failure_counts[name] += 1

            error_msg = f"Tool '{name}' execution failed: {str(e)}"
            logger.error(f"❌ {error_msg}")
            return f"Error: {error_msg}"
