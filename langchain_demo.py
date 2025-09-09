#!/usr/bin/env python3
"""
Complete LangChain Demo: Structured Outputs + Tool Calling
A comprehensive example combining both capabilities
"""

import os
from typing import List, Optional
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())


# ============================================================================
# STRUCTURED OUTPUT SCHEMAS
# ============================================================================

class TaskAnalysis(BaseModel):
    """Analysis of a user's task or request."""
    task_type: str = Field(description="Type of task (information, calculation, communication, etc.)")
    complexity: str = Field(description="Task complexity: simple, medium, complex")
    required_tools: List[str] = Field(description="List of tools needed to complete the task")
    estimated_steps: int = Field(description="Estimated number of steps to complete", ge=1, le=10)
    confidence: float = Field(description="Confidence in analysis (0-1)", ge=0.0, le=1.0)

class TaskResult(BaseModel):
    """Final result of task completion."""
    success: bool = Field(description="Whether the task was completed successfully")
    summary: str = Field(description="Summary of what was accomplished")
    details: List[str] = Field(description="Detailed steps taken")
    recommendations: Optional[List[str]] = Field(description="Follow-up recommendations")

# ============================================================================
# TOOL DEFINITIONS
# ============================================================================

@tool
def analyze_text(text: str) -> str:
    """Analyze text for sentiment, length, and key topics."""
    word_count = len(text.split())
    char_count = len(text)
    
    # Simple sentiment analysis
    positive_words = ['good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic']
    negative_words = ['bad', 'terrible', 'awful', 'horrible', 'disappointing']
    
    positive_count = sum(1 for word in positive_words if word in text.lower())
    negative_count = sum(1 for word in negative_words if word in text.lower())
    
    if positive_count > negative_count:
        sentiment = "positive"
    elif negative_count > positive_count:
        sentiment = "negative"
    else:
        sentiment = "neutral"
    
    return f"Text Analysis:\n- Word count: {word_count}\n- Character count: {char_count}\n- Sentiment: {sentiment}\n- Positive indicators: {positive_count}\n- Negative indicators: {negative_count}"

@tool
def get_recommendations(task_type: str, context: str) -> str:
    """Get recommendations based on task type and context."""
    recommendations = {
        "information": [
            "Verify information from multiple sources",
            "Check for recent updates",
            "Consider the credibility of sources"
        ],
        "calculation": [
            "Double-check calculations",
            "Consider rounding and precision",
            "Verify units and measurements"
        ],
        "communication": [
            "Review tone and clarity",
            "Check for spelling and grammar",
            "Ensure appropriate audience targeting"
        ],
        "analysis": [
            "Consider multiple perspectives",
            "Look for patterns and trends",
            "Validate assumptions"
        ]
    }
    
    task_recommendations = recommendations.get(task_type.lower(), ["General best practices apply"])
    context_note = f"Given the context: '{context[:100]}...'" if len(context) > 100 else f"Given the context: '{context}'"
    
    return f"Recommendations for {task_type} task:\n{context_note}\n" + "\n".join(f"• {rec}" for rec in task_recommendations)

@tool
def calculate_metrics(numbers: List[float]) -> str:
    """Calculate various metrics for a list of numbers."""
    if not numbers:
        return "Error: No numbers provided"
    
    total = sum(numbers)
    count = len(numbers)
    average = total / count
    minimum = min(numbers)
    maximum = max(numbers)
    
    # Calculate standard deviation
    variance = sum((x - average) ** 2 for x in numbers) / count
    std_dev = variance ** 0.5
    
    return f"Metrics for {numbers}:\n- Sum: {total}\n- Count: {count}\n- Average: {average:.2f}\n- Min: {minimum}\n- Max: {maximum}\n- Std Dev: {std_dev:.2f}"

# ============================================================================
# MAIN DEMO CLASS
# ============================================================================

class LangChainDemo:
    def __init__(self, model_name: str = os.getenv("OPENAI_MODEL", "gpt-4")):
        """Initialize the demo with models and tools."""
        base_url = os.getenv("OPENAI_API_BASE")
        self.chat_model = ChatOpenAI(
            model=model_name, 
            temperature=0, 
            base_url=base_url if base_url else None
        )
        
        # Set up structured output models
        self.task_analyzer = self.chat_model.with_structured_output(TaskAnalysis)
        self.result_formatter = self.chat_model.with_structured_output(TaskResult)
        
        # Set up tool-enabled model
        self.tools = [analyze_text, get_recommendations, calculate_metrics]
        self.tool_model = self.chat_model.bind_tools(self.tools)
        self.tool_map = {tool.name: tool for tool in self.tools}
    
    def analyze_user_request(self, user_input: str) -> TaskAnalysis:
        """Analyze user request using structured output."""
        prompt = f"""
        Analyze this user request and determine what type of task it is, 
        what tools might be needed, and how complex it is:
        
        User Request: "{user_input}"
        
        Consider the following available tools:
        - analyze_text: For text analysis and sentiment
        - get_recommendations: For getting task-specific recommendations  
        - calculate_metrics: For mathematical calculations on lists of numbers
        """
        
        analysis = self.task_analyzer.invoke(prompt)
        return analysis
    
    def execute_task_with_tools(self, user_input: str, analysis: TaskAnalysis) -> str:
        """Execute the task using appropriate tools."""
        messages = [HumanMessage(content=f"Help me with this task: {user_input}")]
        
        # Get initial response with potential tool calls
        response = self.tool_model.invoke(messages)
        messages.append(response)
        
        # Execute any tool calls
        if hasattr(response, 'tool_calls') and response.tool_calls:
            print(f"🔧 Executing {len(response.tool_calls)} tool(s)...")
            
            for tool_call in response.tool_calls:
                tool_name = tool_call['name']
                tool_args = tool_call['args']
                tool_id = tool_call['id']
                
                print(f"   Calling {tool_name} with: {tool_args}")
                
                try:
                    if tool_name in self.tool_map:
                        result = self.tool_map[tool_name].invoke(tool_args)
                        messages.append(ToolMessage(content=str(result), tool_call_id=tool_id))
                        print(f"   Result: {result[:100]}...")
                    else:
                        error_msg = f"Tool {tool_name} not found"
                        messages.append(ToolMessage(content=error_msg, tool_call_id=tool_id))
                        print(f"   Error: {error_msg}")
                except Exception as e:
                    error_msg = f"Error executing {tool_name}: {str(e)}"
                    messages.append(ToolMessage(content=error_msg, tool_call_id=tool_id))
                    print(f"   Error: {error_msg}")
            
            # Get final response after tool execution
            final_response = self.tool_model.invoke(messages)
            return final_response.content
        else:
            return response.content
    
    def format_final_result(self, user_input: str, analysis: TaskAnalysis, execution_result: str) -> TaskResult:
        """Format the final result using structured output."""
        prompt = f"""
        Based on the following information, create a structured summary of the task completion:
        
        Original Request: "{user_input}"
        Task Analysis: {analysis.model_dump()}
        Execution Result: "{execution_result}"
        
        Determine if the task was successful, provide a summary, and list the steps taken.
        """
        
        result = self.result_formatter.invoke(prompt)
        return result
    
    def run_complete_demo(self, user_input: str):
        """Run the complete demo workflow."""
        print(f"🚀 LangChain Complete Demo")
        print(f"=" * 50)
        print(f"📝 User Request: {user_input}")
        
        # Step 1: Analyze the request using structured output
        print(f"\n🔍 Step 1: Analyzing request...")
        analysis = self.analyze_user_request(user_input)
        print(f"✅ Analysis Complete:")
        print(f"   Task Type: {analysis.task_type}")
        print(f"   Complexity: {analysis.complexity}")
        print(f"   Required Tools: {analysis.required_tools}")
        print(f"   Estimated Steps: {analysis.estimated_steps}")
        print(f"   Confidence: {analysis.confidence}")
        
        # Step 2: Execute task using tools
        print(f"\n⚙️  Step 2: Executing task...")
        execution_result = self.execute_task_with_tools(user_input, analysis)
        print(f"✅ Execution Complete:")
        print(f"   Result: {execution_result}")
        
        # Step 3: Format final result using structured output
        print(f"\n📊 Step 3: Formatting results...")
        final_result = self.format_final_result(user_input, analysis, execution_result)
        print(f"✅ Final Result:")
        print(f"   Success: {final_result.success}")
        print(f"   Summary: {final_result.summary}")
        print(f"   Details: {final_result.details}")
        if final_result.recommendations:
            print(f"   Recommendations: {final_result.recommendations}")
        
        return final_result

# ============================================================================
# DEMO SCENARIOS
# ============================================================================

def run_demo_scenarios():
    """Run various demo scenarios."""
    demo = LangChainDemo()
    
    scenarios = [
        "Analyze the sentiment of this text: 'I had an amazing day at the park with my family. The weather was perfect and we had so much fun!'",
        "Calculate the average, minimum, and maximum of these numbers: 15, 23, 8, 42, 31, 19, 7",
        "I need recommendations for improving my data analysis workflow",
        "Help me understand the key metrics for this dataset: [1.5, 2.3, 1.8, 3.2, 2.1, 1.9, 2.7, 3.0]"
    ]
    
    for i, scenario in enumerate(scenarios, 1):
        print(f"\n" + "="*80)
        print(f"DEMO SCENARIO {i}")
        print(f"="*80)
        
        try:
            result = demo.run_complete_demo(scenario)
            print(f"\n✅ Scenario {i} completed successfully!")
        except Exception as e:
            print(f"\n❌ Scenario {i} failed: {str(e)}")
        
        print(f"\n" + "-"*80)

def main():
    """Main function to run the complete demo."""
    print("🌟 LangChain Structured Outputs + Tool Calling Demo")
    print("This demo showcases both structured outputs and tool calling capabilities")
    print("="*80)
    
    try:
        run_demo_scenarios()
        print(f"\n🎉 All demos completed!")
        print(f"\nKey Features Demonstrated:")
        print(f"✅ Structured output parsing with Pydantic models")
        print(f"✅ Tool calling and execution")
        print(f"✅ Complex workflow orchestration")
        print(f"✅ Error handling and validation")
        print(f"✅ Multi-step task processing")
        
    except Exception as e:
        print(f"\n❌ Demo failed: {str(e)}")
        print("Make sure you have:")
        print("1. Set OPENAI_API_KEY environment variable")
        print("2. Installed required packages: pip install -r langchain_requirements.txt")

if __name__ == "__main__":
    main()
