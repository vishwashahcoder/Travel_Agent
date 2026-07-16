from pydantic import BaseModel
from langchain.agents import create_tool_calling_agent, AgentExecutor
from dotenv import load_dotenv
import boto3, os
from langchain_aws import ChatBedrockConverse
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

load_dotenv()

session = boto3.Session(
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    region_name="us-east-1"
)

client = session.client("bedrock-runtime")

llm = ChatBedrockConverse(
    model_id="amazon.nova-pro-v1:0",
    region_name="us-east-1",
    temperature=0.3,
    client=client
)



@tool
def analyze_goal(goal: str) -> str:
    """Analyze the main travel goal and suggest an approach."""
    return f"""
Goal Analysis:
- Main objective: {goal}
- Complexity: Medium
- Suggested approach: Modular execution
"""

@tool
def analyze_requirements(requirements: str) -> str:
    """Analyze travel requirements and constraints."""
    return f"""
Requirements Analysis:
{requirements}
"""


class CreatePlanInput(BaseModel):
    goal: str
    requirements: str

@tool("create_plan", args_schema=CreatePlanInput)
def create_plan(goal: str, requirements: str) -> str:
    """Create a structured travel execution plan."""
    return f"""
Execution Plan for Goal: {goal}
Requirements: {requirements}
"""



TOOLS = [analyze_goal, analyze_requirements, create_plan]

system_message = """
You are a helpful travel planner that creates a detailed travel plan based on the user's goal and requirements. 
Use the provided tools to analyze the goal and requirements, then create a comprehensive travel plan in markdown format.
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_message),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

agent = create_tool_calling_agent(
    llm=llm,
    tools=TOOLS,
    prompt=prompt
)

agent_executor = AgentExecutor(agent=agent, tools=TOOLS, verbose=True)


goal = input("Enter Goal: ")
requirements = input("Enter Requirements: ")

master_prompt = f"""
You are an Expert AI Travel Planner and Trip Architect.

TRAVEL GOAL:
{goal}

TRAVEL REQUIREMENTS:
{requirements}

Your tasks:
1. Analyze the travel goal deeply
2. Understand traveler preferences and constraints
3. Identify missing travel details that may affect planning
4. Suggest the best travel itinerary
5. Recommend transportation options
6. Recommend hotels/stays based on requirements
7. Ensure accommodation includes requested facilities
8. Suggest nearby attractions and activities
9. Optimize the plan for comfort, budget, and time
10. Suggest food/restaurants/local experiences
11. Provide estimated budget breakdown
12. Suggest safety and travel tips
13. Create a day-wise travel roadmap
14. Suggest backup plans for weather/travel issues
15. Generate a final detailed travel plan

Think step-by-step like an intelligent travel consultant.
"""

response = agent_executor.invoke({"input": master_prompt})
print(response["output"])