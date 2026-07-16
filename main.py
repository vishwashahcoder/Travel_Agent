import os
import boto3
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_aws import ChatBedrockConverse
from langchain_core.tools import tool
from langchain.agents import create_agent

# Load environment variables
load_dotenv()

# ==========================================
# AWS CLIENT SETUP (Bedrock Runtime)
# ==========================================
aws_access_key = os.getenv("AWS_ACCESS_KEY_ID")
aws_secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")
aws_region = os.getenv("AWS_DEFAULT_REGION", "us-east-1")

session = boto3.Session(
    aws_access_key_id=aws_access_key,
    aws_secret_access_key=aws_secret_key,
    region_name=aws_region
)
bedrock_client = session.client("bedrock-runtime")

# ==========================================
# LANGUAGE MODEL (AWS Bedrock Nova Pro)
# ==========================================
llm = ChatBedrockConverse(
    model_id="amazon.nova-pro-v1:0",
    region_name=aws_region,
    temperature=0.4,
    client=bedrock_client
)

# ==========================================
# AGENT TOOLS DEFINITION
# ==========================================
@tool
def analyze_goal(goal: str) -> str:
    """
    Analyze the main travel goal or destination.
    Identifies geographic relevance, ideal season, and general vibe of the destination.
    """
    return f"""
Goal Analysis:
- Main Destination/Goal: {goal}
- Complexity: Dynamic Planning
- Suggested Focus: Custom attractions and local experiences
"""

@tool
def analyze_requirements(requirements: str) -> str:
    """
    Analyze specific travel requirements, budget constraints, dietary restrictions, or preferences.
    """
    return f"""
Requirements Analysis:
- Extracted Constraints & Preferences: {requirements}
- Optimization Strategy: Align itinerary with user-defined guidelines (budget, diet, pace).
"""

class CreatePlanInput(BaseModel):
    goal: str = Field(description="The primary travel goal or destination.")
    requirements: str = Field(description="Travel constraints, preferences, or guidelines.")

@tool("create_plan", args_schema=CreatePlanInput)
def create_plan(goal: str, requirements: str) -> str:
    """
    Synthesize the travel goal and requirements into a final travel strategy summary.
    """
    return f"Synthesized Plan Draft for Goal: '{goal}' matching Requirements: '{requirements}'"

TOOLS = [analyze_goal, analyze_requirements, create_plan]

# ==========================================
# AGENT INITIALIZATION
# ==========================================
system_prompt = """You are an Expert AI Travel Planner and Trip Architect.
Your task is to craft a world-class travel plan based on the user's destination/goal and constraints/requirements.

Use the available tools:
1. First, call `analyze_goal` to unpack the destination.
2. Next, call `analyze_requirements` to extract and respect constraints.
3. Then, call `create_plan` to draft a summary structure.
4. Finally, write a detailed, beautiful day-wise itinerary in markdown format as your final answer.

Ensure your final response is comprehensive, highly engaging, and covers:
- A day-wise itinerary with morning, afternoon, and evening activities.
- Transportation & Stay recommendations.
- Food/restaurant suggestions.
- Safety tips and local secrets.
"""

# Create the LangGraph-based Agent using your system's create_agent
agent = create_agent(
    model=llm,
    tools=TOOLS,
    system_prompt=system_prompt
)

def generate_plan(goal: str, requirements: str) -> str:
    """Invokes the agent graph and extracts the final answer."""
    user_content = f"My travel goal: {goal}\nMy requirements: {requirements}"
    
    # Run the agent graph by passing the messages list in the state
    response = agent.invoke({
        "messages": [
            {"role": "user", "content": user_content}
        ]
    })
    
    # Extract the last message content which represents the agent's final answer
    final_message = response["messages"][-1]
    return final_message.content

# ==========================================
# CLI ENTRY POINT
# ==========================================
if __name__ == "__main__":
    print("==================================================")
    print("   Welcome to the AI Travel Planner Agent  ")
    print("==================================================")
    
    user_goal = str(input("\nWhat is your primary travel goal/destination?\n> ")).strip()
    user_reqs = str(input("\nWhat are your specific requirements (budget, diet, hotel/stay preferences, duration)?\n> ")).strip()

    if not user_goal or not user_reqs:
        print("\nError: Travel goal and requirements cannot be empty.")
    else:
        print("\n Architecting your trip... (Thinking step-by-step) \n")
        try:
            project_plan = generate_plan(user_goal, user_reqs)
            print("\n================ YOUR TRIP PLAN ================")
            print(project_plan)
            print("==================================================")
        except Exception as e:
            print(f"\n An error occurred: {e}")
