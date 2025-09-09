#!/usr/bin/env python3
"""
LangChain Tool Calling Examples
Using langchain_openai ChatOpenAI for function/tool calling capabilities
"""

import os
import json
import random
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

# Tool definitions using Pydantic models
class GetWeather(BaseModel):
    """Get the current weather in a given location."""
    location: str = Field(..., description="The city and state/country, e.g., San Francisco, CA or London, UK")
    unit: str = Field(default="celsius", description="Temperature unit: celsius or fahrenheit")

class GetPopulation(BaseModel):
    """Get the current population of a given location."""
    location: str = Field(..., description="The city and state/country, e.g., San Francisco, CA or London, UK")

class CalculateMath(BaseModel):
    """Perform mathematical calculations."""
    expression: str = Field(..., description="Mathematical expression to evaluate, e.g., '2 + 3 * 4'")

class SearchWeb(BaseModel):
    """Search the web for information."""
    query: str = Field(..., description="Search query")
    max_results: int = Field(default=5, description="Maximum number of results to return")

class SendEmail(BaseModel):
    """Send an email to specified recipients."""
    to: List[str] = Field(..., description="List of recipient email addresses")
    subject: str = Field(..., description="Email subject")
    body: str = Field(..., description="Email body content")

class CreateReminder(BaseModel):
    """Create a reminder for a specific date and time."""
    title: str = Field(..., description="Reminder title")
    datetime: str = Field(..., description="Date and time in YYYY-MM-DD HH:MM format")
    description: Optional[str] = Field(default=None, description="Optional reminder description")

# Tool implementations using @tool decorator
@tool
def get_weather_tool(location: str, unit: str = "celsius") -> str:
    """Get the current weather in a given location."""
    # Mock weather data
    temperatures = {"celsius": random.randint(-10, 35), "fahrenheit": random.randint(14, 95)}
    conditions = ["sunny", "cloudy", "rainy", "snowy", "partly cloudy"]
    
    temp = temperatures[unit]
    condition = random.choice(conditions)
    
    return f"Weather in {location}: {temp}°{unit[0].upper()}, {condition}"

@tool
def get_population_tool(location: str) -> str:
    """Get the current population of a given location."""
    # Mock population data
    populations = {
        "new york": "8.3 million",
        "los angeles": "4.0 million", 
        "chicago": "2.7 million",
        "london": "9.0 million",
        "paris": "2.2 million",
        "tokyo": "14.0 million"
    }
    
    location_key = location.lower().split(",")[0].strip()
    population = populations.get(location_key, f"approximately {random.randint(100, 5000)} thousand")
    
    return f"Population of {location}: {population}"

@tool
def calculate_math_tool(expression: str) -> str:
    """Perform mathematical calculations."""
    import ast
    import operator
    
    # Define safe operations
    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
        ast.USub: operator.neg,
    }
    
    def eval_expr(node):
        if isinstance(node, ast.Num):  # <number>
            return node.n
        elif isinstance(node, ast.BinOp):  # <left> <operator> <right>
            return ops[type(node.op)](eval_expr(node.left), eval_expr(node.right))
        elif isinstance(node, ast.UnaryOp):  # <operator> <operand> e.g., -1
            return ops[type(node.op)](eval_expr(node.operand))
        else:
            raise TypeError(f"Unsupported expression type: {type(node)}")
    
    try:
        # Parse and validate the expression
        tree = ast.parse(expression, mode='eval')
        
        # Check if it's a simple mathematical expression
        if not isinstance(tree.body, (ast.BinOp, ast.UnaryOp, ast.Num)):
            return f"Error: Only basic mathematical operations are supported"
        
        result = eval_expr(tree.body)
        return f"Result: {result}"
    except (SyntaxError, TypeError, KeyError) as e:
        return f"Error calculating '{expression}': Invalid mathematical expression"
    except ZeroDivisionError:
        return f"Error calculating '{expression}': Division by zero"
    except Exception as e:
        return f"Error calculating '{expression}': {str(e)}"

@tool
def search_web_tool(query: str, max_results: int = 5) -> str:
    """Search the web for information."""
    # Mock search results
    mock_results = [
        f"Result 1: Information about {query} from example.com",
        f"Result 2: {query} explained in detail on wikipedia.org",
        f"Result 3: Latest news about {query} from news.com",
        f"Result 4: {query} tutorial on tutorial-site.com",
        f"Result 5: {query} discussion on forum.com"
    ]
    
    results = mock_results[:max_results]
    return f"Search results for '{query}':\n" + "\n".join(results)

@tool
def send_email_tool(to: List[str], subject: str, body: str) -> str:
    """Send an email to specified recipients."""
    # Mock email sending
    recipients = ", ".join(to)
    return f"Email sent successfully!\nTo: {recipients}\nSubject: {subject}\nBody preview: {body[:50]}..."

@tool
def create_reminder_tool(title: str, datetime: str, description: str = None) -> str:
    """Create a reminder for a specific date and time."""
    # Mock reminder creation
    desc_text = f"\nDescription: {description}" if description else ""
    return f"Reminder created!\nTitle: {title}\nDateTime: {datetime}{desc_text}"

def setup_chat_model_with_tools(model_name: str = os.getenv("OPENAI_MODEL", "gpt-4"), temperature: float = 0):
    """Initialize ChatOpenAI model with tool binding."""
    base_url = os.getenv("OPENAI_API_BASE")
    chat_model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        max_tokens=1000,
        base_url=base_url if base_url else None
    )
    
    # Define tools - mix of Pydantic models and @tool decorated functions
    pydantic_tools = [GetWeather, GetPopulation, CalculateMath, SearchWeb, SendEmail, CreateReminder]
    function_tools = [get_weather_tool, get_population_tool, calculate_math_tool, 
                     search_web_tool, send_email_tool, create_reminder_tool]
    
    # Bind tools to the model
    model_with_tools = chat_model.bind_tools(function_tools)
    
    return model_with_tools, function_tools

def test_basic_tool_calling():
    """Test basic tool calling functionality."""
    print("🔧 Testing Basic Tool Calling")
    print("=" * 50)
    
    model_with_tools, tools = setup_chat_model_with_tools()
    
    # Test weather query
    response = model_with_tools.invoke("What's the weather like in New York?")
    
    print(f"✅ Response Type: {type(response)}")
    print(f"📝 Content: {response.content}")
    
    if hasattr(response, 'tool_calls') and response.tool_calls:
        print(f"🔧 Tool Calls Made: {len(response.tool_calls)}")
        for i, tool_call in enumerate(response.tool_calls):
            print(f"   Tool {i+1}:")
            print(f"     Name: {tool_call['name']}")
            print(f"     Args: {tool_call['args']}")
            print(f"     ID: {tool_call['id']}")
    
    return response

def test_multiple_tool_calls():
    """Test queries that require multiple tool calls."""
    print("\n🔧 Testing Multiple Tool Calls")
    print("=" * 50)
    
    model_with_tools, tools = setup_chat_model_with_tools()
    
    # Query that should trigger multiple tools
    query = "Which city is hotter today and which is bigger: LA or NYC? Also calculate 15 * 23."
    response = model_with_tools.invoke(query)
    
    print(f"📝 Query: {query}")
    print(f"📝 Response Content: {response.content}")
    
    if hasattr(response, 'tool_calls') and response.tool_calls:
        print(f"🔧 Tool Calls Made: {len(response.tool_calls)}")
        for i, tool_call in enumerate(response.tool_calls):
            print(f"   Tool {i+1}: {tool_call['name']} - {tool_call['args']}")
    
    return response

def test_tool_execution_with_results():
    """Test complete tool execution cycle with results."""
    print("\n🔄 Testing Tool Execution with Results")
    print("=" * 50)
    
    model_with_tools, tools = setup_chat_model_with_tools()
    
    # Create a tool map for easy lookup
    tool_map = {tool.name: tool for tool in tools}
    
    query = "What's the weather in London and what's the population of Paris?"
    
    # Step 1: Get initial response with tool calls
    response = model_with_tools.invoke(query)
    print(f"📝 Initial Query: {query}")
    
    messages = [HumanMessage(content=query), response]
    
    # Step 2: Execute tool calls and get results
    if hasattr(response, 'tool_calls') and response.tool_calls:
        print(f"🔧 Executing {len(response.tool_calls)} tool calls...")
        
        for tool_call in response.tool_calls:
            tool_name = tool_call['name']
            tool_args = tool_call['args']
            tool_id = tool_call['id']
            
            print(f"   Calling {tool_name} with args: {tool_args}")
            
            # Execute the tool
            if tool_name in tool_map:
                try:
                    result = tool_map[tool_name].invoke(tool_args)
                    print(f"   Result: {result}")
                    
                    # Add tool result to conversation
                    messages.append(ToolMessage(
                        content=str(result),
                        tool_call_id=tool_id
                    ))
                except Exception as e:
                    print(f"   Error: {e}")
                    messages.append(ToolMessage(
                        content=f"Error: {str(e)}",
                        tool_call_id=tool_id
                    ))
        
        # Step 3: Get final response with tool results
        final_response = model_with_tools.invoke(messages)
        print(f"\n✅ Final Response: {final_response.content}")
    
    return response

def test_complex_tool_interactions():
    """Test complex scenarios with conditional tool usage."""
    print("\n🧠 Testing Complex Tool Interactions")
    print("=" * 50)
    
    model_with_tools, tools = setup_chat_model_with_tools()
    tool_map = {tool.name: tool for tool in tools}
    
    scenarios = [
        "Send an email to john@example.com about the weather in Tokyo, and create a reminder for tomorrow at 2 PM to check the population of London",
        "Search for information about climate change and calculate the percentage increase if temperature rises from 20 to 25 degrees",
        "What's 100 divided by 4, and then search for information about that number in mathematics"
    ]
    
    for i, scenario in enumerate(scenarios):
        print(f"\n🎯 Scenario {i+1}: {scenario}")
        
        response = model_with_tools.invoke(scenario)
        
        if hasattr(response, 'tool_calls') and response.tool_calls:
            print(f"   🔧 Tools called: {[tc['name'] for tc in response.tool_calls]}")
            
            # Execute tools and show results
            messages = [HumanMessage(content=scenario), response]
            
            for tool_call in response.tool_calls:
                tool_name = tool_call['name']
                tool_args = tool_call['args']
                tool_id = tool_call['id']
                
                if tool_name in tool_map:
                    try:
                        result = tool_map[tool_name].invoke(tool_args)
                        messages.append(ToolMessage(content=str(result), tool_call_id=tool_id))
                    except Exception as e:
                        messages.append(ToolMessage(content=f"Error: {str(e)}", tool_call_id=tool_id))
            
            # Get final response
            final_response = model_with_tools.invoke(messages)
            print(f"   ✅ Final result: {final_response.content[:100]}...")
        else:
            print(f"   📝 Direct response: {response.content[:100]}...")

def test_tool_calling_with_chat_template():
    """Test tool calling with structured chat templates."""
    print("\n📝 Testing Tool Calling with Chat Templates")
    print("=" * 50)
    
    model_with_tools, tools = setup_chat_model_with_tools()
    
    # Create a chat template for a virtual assistant
    template = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful virtual assistant with access to various tools. "
                  "Use the appropriate tools to help the user with their requests. "
                  "Always provide clear and helpful responses."),
        ("human", "{user_input}")
    ])
    
    # Create a chain
    chain = template | model_with_tools
    
    user_queries = [
        "I need to know the weather in Seattle and send an email to my team about it",
        "Calculate 25% of 400 and search for information about that result",
        "What's the population of Tokyo and create a reminder to research it more tomorrow at 10 AM"
    ]
    
    for query in user_queries:
        print(f"\n🗣️  User: {query}")
        response = chain.invoke({"user_input": query})
        
        print(f"🤖 Assistant: {response.content}")
        if hasattr(response, 'tool_calls') and response.tool_calls:
            print(f"🔧 Tools used: {[tc['name'] for tc in response.tool_calls]}")

def test_error_handling_in_tools():
    """Test error handling when tools fail or receive invalid input."""
    print("\n⚠️  Testing Error Handling in Tools")
    print("=" * 50)
    
    model_with_tools, tools = setup_chat_model_with_tools()
    tool_map = {tool.name: tool for tool in tools}
    
    # Test scenarios that might cause errors
    error_scenarios = [
        "Calculate the result of 10 divided by zero",
        "Send an email with no recipient",
        "Get weather for an invalid location like 'XYZ123'"
    ]
    
    for scenario in error_scenarios:
        print(f"\n🧪 Testing: {scenario}")
        
        try:
            response = model_with_tools.invoke(scenario)
            
            if hasattr(response, 'tool_calls') and response.tool_calls:
                messages = [HumanMessage(content=scenario), response]
                
                for tool_call in response.tool_calls:
                    tool_name = tool_call['name']
                    tool_args = tool_call['args']
                    tool_id = tool_call['id']
                    
                    try:
                        if tool_name in tool_map:
                            result = tool_map[tool_name].invoke(tool_args)
                            print(f"   ✅ Tool result: {result}")
                        else:
                            print(f"   ❌ Tool not found: {tool_name}")
                    except Exception as e:
                        print(f"   ⚠️  Tool error: {str(e)}")
            else:
                print(f"   📝 Direct response: {response.content}")
                
        except Exception as e:
            print(f"   ❌ Model error: {str(e)}")

def main():
    """Run all tool calling tests."""
    print("🚀 LangChain Tool Calling Test Suite")
    print("=" * 60)
    
    try:
        # Run all tests
        test_basic_tool_calling()
        test_multiple_tool_calls()
        test_tool_execution_with_results()
        test_complex_tool_interactions()
        test_tool_calling_with_chat_template()
        test_error_handling_in_tools()
        
        print("\n🎉 All tool calling tests completed!")
        
    except Exception as e:
        print(f"\n❌ Error during testing: {e}")
        print("Make sure you have:")
        print("1. Set OPENAI_API_KEY environment variable")
        print("2. Installed required packages: pip install langchain-openai pydantic")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
