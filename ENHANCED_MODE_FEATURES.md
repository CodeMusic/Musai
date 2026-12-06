# Enhanced Mode Features

## Overview

This document describes the new enhanced mode features that improve LLM routing and file handling in Musai.

## Features

### 1. Enhanced LLM Mode

The enhanced mode provides intelligent routing between different LLM models based on the type of request:

- **Tool Calls**: Uses the regular LLM (`llm` config) for tool execution
- **Vision Tasks**: Uses the vision model (`llm.vision` config) for image analysis
- **Text Processing**: Uses the regular LLM for text-only requests

#### Configuration

Enable enhanced mode in your `config.toml`:

```toml
[llm]
model = "claude-3-7-sonnet-20250219"
base_url = "https://api.anthropic.com/v1/"
api_key = "YOUR_API_KEY"
max_tokens = 8192
temperature = 0.0
enhanced_mode = true  # Enable enhanced mode

[llm.vision]
model = "claude-3-7-sonnet-20250219"
base_url = "https://api.anthropic.com/v1/"
api_key = "YOUR_API_KEY"
max_tokens = 8192
temperature = 0.0
enhanced_mode = true  # Enable enhanced mode for vision
```

#### Usage

```python
from app.llm_enhanced import create_enhanced_llm

# Create enhanced LLM (reads enhanced_mode from config)
llm = create_enhanced_llm("default")

# Or explicitly set enhanced mode
llm = create_enhanced_llm("default", enhanced_mode=True)
```

### 2. Improved Vision Router

The vision router now has better detection for:

- **Base64 Images**: Improved pattern matching for base64 encoded images
- **File Paths**: Detection of image file paths with various extensions
- **Visual Keywords**: Enhanced keyword detection for image-related content
- **HTML/Markdown**: Support for img tags and markdown image syntax

#### Detection Patterns

```python
# Base64 image detection
data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==

# File path detection
/path/to/screenshot.png
image.jpg
photo.jpeg

# Visual keywords
"analyze this image"
"look at this screenshot"
"examine the photo"
```

### 3. Automatic File Saving

Agents now automatically save files when they're created or modified:

#### Features

- **File Operation Tracking**: Monitors all file operations during agent execution
- **Auto-Save**: Automatically saves files to ensure persistence
- **Directory Creation**: Creates parent directories as needed
- **Cross-Platform**: Works in both local and sandbox environments

#### Supported Tools

The following tools trigger automatic file saving:

- `str_replace_editor`: File editing operations
- `file_operators`: File creation and modification
- Any tool with file path arguments

#### Configuration

```python
from app.agent.toolcall import ToolCallAgent

agent = ToolCallAgent()
agent.auto_save_files = True  # Enable automatic file saving (default: True)
```

#### File Operation Tracking

```python
# Track file operations
agent._track_file_operation("create", "/workspace/test.py", "print('Hello, World!')")
agent._track_file_operation("modify", "/workspace/test.py", "print('Updated content')")

# View tracked operations
for op in agent.file_operations:
    print(f"{op['type']}: {op['path']} (step {op['step']})")
```

## Benefits

### Enhanced Mode Benefits

1. **Optimal Model Selection**: Uses the best model for each task type
2. **Cost Efficiency**: Avoids using expensive vision models for text-only tasks
3. **Performance**: Faster processing for tool calls with regular LLMs
4. **Accuracy**: Better image analysis with dedicated vision models

### File Saving Benefits

1. **Reliability**: Files are automatically saved and won't be lost
2. **Persistence**: Works across different environments (local/sandbox)
3. **Directory Support**: Automatically creates necessary directories
4. **Monitoring**: Track all file operations for debugging

## Testing

Run the test script to verify functionality:

```bash
python test_enhanced_mode.py
```

This will test:
- Enhanced mode creation and configuration
- Vision router functionality
- File operation tracking
- Auto-save detection

## Migration Guide

### From Standard Mode to Enhanced Mode

1. **Update Configuration**: Add `enhanced_mode = true` to your `config.toml`
2. **Update Code**: Replace `LLM` with `EnhancedLLM` where needed
3. **Test**: Run the test script to verify functionality

### Example Migration

**Before:**
```python
from app.llm import LLM

llm = LLM()
result = await llm.ask("Analyze this image: data:image/png;base64,...")
```

**After:**
```python
from app.llm_enhanced import create_enhanced_llm

llm = create_enhanced_llm("default")  # Reads enhanced_mode from config
result = await llm.ask("Analyze this image: data:image/png;base64,...")
```

## Troubleshooting

### Common Issues

1. **Enhanced Mode Not Working**: Check that `enhanced_mode = true` is set in config
2. **File Not Saving**: Verify `auto_save_files = True` on the agent
3. **Vision Router Issues**: Check that `llm.vision` config is properly set

### Debug Information

Enable debug logging to see routing decisions:

```python
import logging
logging.getLogger().setLevel(logging.DEBUG)
```

This will show:
- Vision router decisions
- Enhanced mode routing logic
- File operation tracking
- Auto-save operations

## Future Enhancements

- **Custom Routing Rules**: Allow custom routing logic
- **Model Performance Tracking**: Monitor which models perform best for different tasks
- **Advanced File Operations**: Support for more complex file operations
- **Batch Processing**: Handle multiple files efficiently
