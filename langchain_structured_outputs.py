#!/usr/bin/env python3
"""
LangChain Structured Outputs Examples
Using langchain_openai ChatOpenAI for structured data extraction and validation
"""

import os
from typing import List, Optional, Literal
from pydantic import BaseModel, Field, validator
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
import json
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

class PersonInfo(BaseModel):
    """Schema for extracting person information."""
    name: str = Field(description="Full name of the person")
    age: Optional[int] = Field(description="Age of the person", ge=0, le=150)
    occupation: Optional[str] = Field(description="Person's job or profession")
    location: Optional[str] = Field(description="City and country/state where person lives")
    
    @validator('name')
    def name_must_not_be_empty(cls, v):
        if not v.strip():
            raise ValueError('Name cannot be empty')
        return v.strip()

class Joke(BaseModel):
    """Schema for a joke with setup and punchline."""
    setup: str = Field(description="The setup of the joke")
    punchline: str = Field(description="The punchline of the joke")
    category: Optional[str] = Field(description="Category of joke (e.g., 'dad joke', 'pun', 'observational')")

class MovieReview(BaseModel):
    """Schema for movie review analysis."""
    title: str = Field(description="Movie title")
    rating: int = Field(description="Rating from 1-10", ge=1, le=10)
    sentiment: Literal["positive", "negative", "neutral"] = Field(description="Overall sentiment")
    key_points: List[str] = Field(description="Main points from the review")
    would_recommend: bool = Field(description="Whether the reviewer recommends the movie")

class BusinessCard(BaseModel):
    """Schema for business card information extraction."""
    name: str = Field(description="Person's name")
    title: Optional[str] = Field(description="Job title")
    company: Optional[str] = Field(description="Company name")
    email: Optional[str] = Field(description="Email address")
    phone: Optional[str] = Field(description="Phone number")
    address: Optional[str] = Field(description="Business address")

def setup_chat_model(model_name: str = os.getenv("OPENAI_MODEL", "gpt-4"), temperature: float = 0):
    """Initialize ChatOpenAI model with specified parameters."""
    base_url = os.getenv("OPENAI_API_BASE")
    return ChatOpenAI(
        model=model_name,
        temperature=temperature,
        max_tokens=1000,
        base_url=base_url if base_url else None
    )

def test_basic_structured_output():
    """Test basic structured output with person information."""
    print("🧪 Testing Basic Structured Output - Person Info")
    print("=" * 50)
    
    # Initialize model
    chat_model = setup_chat_model()
    
    # Bind structured output schema
    structured_model = chat_model.with_structured_output(PersonInfo)
    
    # Test with sample text
    text = """
    John Smith is a 35-year-old software engineer living in San Francisco, California. 
    He works at a tech startup and enjoys hiking in his free time.
    """
    
    response = structured_model.invoke(f"Extract person information from: {text}")
    
    print(f"✅ Extracted Information:")
    print(f"   Name: {response.name}")
    print(f"   Age: {response.age}")
    print(f"   Occupation: {response.occupation}")
    print(f"   Location: {response.location}")
    print(f"   Type: {type(response)}")
    
    return response

def test_joke_generation():
    """Test structured output with joke generation."""
    print("\n🎭 Testing Structured Output - Joke Generation")
    print("=" * 50)
    
    chat_model = setup_chat_model(temperature=0.7)  # Higher temperature for creativity
    structured_model = chat_model.with_structured_output(Joke)
    
    response = structured_model.invoke("Tell me a programming joke")
    
    print(f"✅ Generated Joke:")
    print(f"   Setup: {response.setup}")
    print(f"   Punchline: {response.punchline}")
    print(f"   Category: {response.category}")
    
    return response

def test_movie_review_analysis():
    """Test complex structured output with movie review."""
    print("\n🎬 Testing Complex Structured Output - Movie Review")
    print("=" * 50)
    
    chat_model = setup_chat_model()
    structured_model = chat_model.with_structured_output(MovieReview)
    
    review_text = """
    I just watched "The Matrix" and it completely blew my mind! The special effects were 
    groundbreaking for 1999, and Keanu Reeves delivered an amazing performance. The plot 
    about reality vs simulation is fascinating and makes you question everything. The action 
    scenes are incredible, especially the bullet-time effects. I'd definitely recommend this 
    to anyone who loves sci-fi or action movies. Solid 9/10!
    """
    
    response = structured_model.invoke(f"Analyze this movie review: {review_text}")
    
    print(f"✅ Review Analysis:")
    print(f"   Title: {response.title}")
    print(f"   Rating: {response.rating}/10")
    print(f"   Sentiment: {response.sentiment}")
    print(f"   Would Recommend: {response.would_recommend}")
    print(f"   Key Points:")
    for point in response.key_points:
        print(f"     • {point}")
    
    return response

def test_business_card_extraction():
    """Test structured output with business card data extraction."""
    print("\n💼 Testing Structured Output - Business Card")
    print("=" * 50)
    
    chat_model = setup_chat_model()
    structured_model = chat_model.with_structured_output(BusinessCard)
    
    card_text = """
    Dr. Sarah Johnson, MD
    Chief Medical Officer
    HealthTech Solutions Inc.
    sarah.johnson@healthtech.com
    (555) 123-4567
    1234 Medical Center Drive
    Boston, MA 02101
    """
    
    response = structured_model.invoke(f"Extract business card information: {card_text}")
    
    print(f"✅ Business Card Info:")
    print(f"   Name: {response.name}")
    print(f"   Title: {response.title}")
    print(f"   Company: {response.company}")
    print(f"   Email: {response.email}")
    print(f"   Phone: {response.phone}")
    print(f"   Address: {response.address}")
    
    return response

def test_with_chat_template():
    """Test structured output with chat prompt templates."""
    print("\n📝 Testing with Chat Prompt Template")
    print("=" * 50)
    
    chat_model = setup_chat_model()
    structured_model = chat_model.with_structured_output(PersonInfo)
    
    # Create a chat prompt template
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert at extracting structured information from text. "
                  "Extract person information accurately and completely."),
        ("human", "Please extract person information from this text: {text}")
    ])
    
    # Chain the prompt with the structured model
    chain = prompt | structured_model
    
    text = "Meet Alice Chen, a 28-year-old data scientist from Toronto, Canada."
    response = chain.invoke({"text": text})
    
    print(f"✅ Template-based Extraction:")
    print(f"   Name: {response.name}")
    print(f"   Age: {response.age}")
    print(f"   Occupation: {response.occupation}")
    print(f"   Location: {response.location}")
    
    return response

def test_batch_processing():
    """Test structured output with multiple inputs."""
    print("\n📦 Testing Batch Processing")
    print("=" * 50)
    
    chat_model = setup_chat_model()
    structured_model = chat_model.with_structured_output(PersonInfo)
    
    texts = [
        "Bob Wilson, 42, works as a teacher in Chicago, Illinois.",
        "Maria Garcia is a 31-year-old nurse from Madrid, Spain.",
        "David Kim, age 26, software developer living in Seoul, South Korea."
    ]
    
    responses = structured_model.batch([f"Extract info: {text}" for text in texts])
    
    print(f"✅ Batch Processing Results:")
    for i, response in enumerate(responses):
        print(f"   Person {i+1}: {response.name}, {response.age}, {response.occupation}, {response.location}")
    
    return responses

def test_error_handling():
    """Test error handling with invalid inputs."""
    print("\n⚠️  Testing Error Handling")
    print("=" * 50)
    
    chat_model = setup_chat_model()
    structured_model = chat_model.with_structured_output(PersonInfo)
    
    # Test with minimal information
    try:
        response = structured_model.invoke("Extract info from: Just some random text with no person info.")
        print(f"✅ Handled minimal info: {response.name if response.name else 'No name found'}")
    except Exception as e:
        print(f"❌ Error with minimal info: {e}")
    
    # Test with empty input
    try:
        response = structured_model.invoke("")
        print(f"✅ Handled empty input: {response}")
    except Exception as e:
        print(f"❌ Error with empty input: {e}")

def main():
    """Run all structured output tests."""
    print("🚀 LangChain Structured Outputs Test Suite")
    print("=" * 60)
    
    try:
        # Run all tests
        test_basic_structured_output()
        test_joke_generation()
        test_movie_review_analysis()
        test_business_card_extraction()
        test_with_chat_template()
        test_batch_processing()
        test_error_handling()
        
        print("\n🎉 All structured output tests completed!")
        
    except Exception as e:
        print(f"\n❌ Error during testing: {e}")
        print("Make sure you have:")
        print("1. Set OPENAI_API_KEY environment variable")
        print("2. Installed required packages: pip install langchain-openai pydantic")

if __name__ == "__main__":
    main()
