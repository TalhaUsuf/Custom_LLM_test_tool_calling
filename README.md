# Custom LLM Test Tool Calling

A comprehensive testing suite for LangChain's structured outputs and tool calling capabilities using custom LLM endpoints. This project demonstrates how to integrate custom LLM models with LangChain's advanced features including structured data extraction, function calling, and complex workflow orchestration.

## Features

- **Structured Outputs**: Extract structured data using Pydantic models
- **Tool Calling**: Execute functions and tools through LLM interactions
- **Complete Workflow**: End-to-end demonstrations combining both capabilities
- **Error Handling**: Robust error handling and validation
- **Batch Processing**: Support for processing multiple requests
- **Custom LLM Support**: Works with custom OpenAI-compatible endpoints

## Project Structure

```
Custom_LLM_test_tool_calling/
├── langchain_demo.py              # Complete demo combining structured outputs + tool calling
├── langchain_structured_outputs.py # Structured output examples and tests
├── langchain_tool_calling.py      # Tool calling examples and tests
├── README.md                      # This file
└── LICENSE                        # License file
```

## Requirements

The project includes a `requirements.txt` file with all necessary dependencies. See [SECURITY.md](SECURITY.md) for security best practices and configuration.

## Installation

**Deploy a custom LLM with vLLM (it will spin up openai compatible server) also pass the flags to allow the auto tool calling abilities and tool parser plugin.**


1. Clone or download this repository
2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

3. Set up your environment variables:
   ```bash
   # Copy the example configuration
   cp .env.example .env
   
   # Edit .env with your API credentials
   # See .env.example for detailed configuration options
   ```

## Testing Commands

### 1. Test Structured Outputs

Run the structured outputs test suite to see Pydantic model-based data extraction:

```bash
python langchain_structured_outputs.py
```

**What this tests:**
- Person information extraction
- Joke generation with structure
- Movie review analysis
- Business card data extraction
- Chat prompt templates
- Batch processing
- Error handling

### 2. Test Tool Calling

Run the tool calling test suite to see function execution through LLM:

```bash
python langchain_tool_calling.py
```

**What this tests:**
- Basic tool calling (weather, population)
- Multiple tool calls in one query
- Tool execution with results
- Complex tool interactions
- Chat templates with tools
- Error handling in tools

### 3. Test Complete Demo

Run the comprehensive demo that combines both structured outputs and tool calling:

```bash
python langchain_demo.py
```

**What this demonstrates:**
- Task analysis using structured outputs
- Tool execution based on analysis
- Result formatting with structured outputs
- End-to-end workflow orchestration
- Multiple demo scenarios

### 4. Run All Tests

To run all tests sequentially:

```bash
python langchain_structured_outputs.py && python langchain_tool_calling.py && python langchain_demo.py
```

### 5. Individual Test Scenarios

You can also run specific test functions by modifying the main functions or creating custom scripts:

```python
# Example: Test only joke generation
from langchain_structured_outputs import test_joke_generation
test_joke_generation()

# Example: Test only weather tool
from langchain_tool_calling import test_basic_tool_calling
test_basic_tool_calling()
```

## Configuration

### Environment Variables

- `OPENAI_API_KEY`: Your API key for the LLM service (required)
- `OPENAI_MODEL`: Model name (default: "gpt-4")
- `OPENAI_API_BASE`: Custom API endpoint URL (optional)

### Using Different LLM Providers

#### OpenAI (Default)
```bash
OPENAI_API_KEY=your-openai-api-key
OPENAI_MODEL=gpt-4
# OPENAI_API_BASE not needed for OpenAI
```

#### Custom vLLM or Compatible Endpoints
```bash
OPENAI_API_KEY=your-api-key
OPENAI_MODEL=your-model-name
OPENAI_API_BASE=http://your-server:port/v1
```

See [SECURITY.md](SECURITY.md) for security best practices when configuring API endpoints.

## Example Outputs

### Structured Output Example
```
🧪 Testing Basic Structured Output - Person Info
==================================================
✅ Extracted Information:
   Name: John Smith
   Age: 35
   Occupation: software engineer
   Location: San Francisco, California
   Type: <class '__main__.PersonInfo'>
```

### Tool Calling Example
```
🔧 Testing Basic Tool Calling
==================================================
✅ Response Type: <class 'langchain_core.messages.ai.AIMessage'>
📝 Content: I'll get the weather information for New York.
🔧 Tool Calls Made: 1
   Tool 1:
     Name: get_weather_tool
     Args: {'location': 'New York', 'unit': 'celsius'}
     ID: call_abc123
```

### Complete Demo Example
```
🚀 LangChain Complete Demo
==================================================
📝 User Request: Analyze the sentiment of this text: 'I had an amazing day!'

🔍 Step 1: Analyzing request...
✅ Analysis Complete:
   Task Type: analysis
   Complexity: simple
   Required Tools: ['analyze_text']
   Estimated Steps: 2
   Confidence: 0.9

⚙️  Step 2: Executing task...
🔧 Executing 1 tool(s)...
   Calling analyze_text with: {'text': 'I had an amazing day!'}
   Result: Text Analysis: Word count: 5, Character count: 20, Sentiment: positive...

📊 Step 3: Formatting results...
✅ Final Result:
   Success: True
   Summary: Successfully analyzed text sentiment
   Details: ['Analyzed text for sentiment', 'Identified positive sentiment']
```

## Troubleshooting

### Common Issues

1. **API Key Error**: Make sure your `OPENAI_API_KEY` is set correctly in the `.env` file
2. **Connection Error**: Verify the `OPENAI_API_BASE` URL is accessible
3. **Model Not Found**: Check if the specified model name is available on your endpoint
4. **Import Errors**: Ensure all required packages are installed with correct versions

### Debug Mode

To enable more detailed logging, add this to your script:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## License

This project is licensed under the terms specified in the LICENSE file.

## Contributing

Feel free to submit issues, feature requests, or pull requests to improve this testing suite.
