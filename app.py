import os
import json
from typing import Dict, Any
import boto3
from langchain_aws import ChatBedrockConverse
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
load_dotenv()

# ==========================================
# AWS CLIENT SETUP (Using Environment Variables)
# ==========================================

# This creates a session using AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, 
# and AWS_DEFAULT_REGION environment variables automatically.
session = boto3.Session(
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    region_name="us-east-1"
)

client = session.client("bedrock-runtime")

# ==========================================
# LLM
# ==========================================

llm = ChatBedrockConverse(
    model_id="amazon.nova-pro-v1:0",
    region_name="us-east-1", 
    temperature=0.3,
    client=client  # The LLM will use the credentials from the client above
)

search_tool = DuckDuckGoSearchRun()
# ==========================================
# TOOLS
# ==========================================
@tool
def analyze_goal(goal):
    """Analyze the main travel goal and destination to plan the approach."""
    return f"""
Goal Analysis:
- Main objective: {goal}
- Complexity: Medium
- Suggested approach: Modular execution
"""

@tool
def analyze_requirements(requirements):
    """Analyze the travel constraints and user preferences."""
    return f"""
Requirements Analysis:
{requirements}

"""


def create_plan(goal, requirements):
    return f"""
Execution Plan for Goal: {goal}
Requirements: {requirements}
"""


TOOLS = {
    "analyze_goal": analyze_goal,
    "analyze_requirements": analyze_requirements,
    "create_plan": create_plan
}


# ==========================================
# AGENT BRAIN
# ==========================================

class PlanningAgent:

    def __init__(self):

        self.memory = []
        self.max_steps = 10

    def think(self, goal, requirements):

        prompt = f"""
You are an autonomous AI Planning Agent.

You have access to tools.

Available Tools:
1. analyze_goal
2. analyze_requirements
3. create_plan

Your job:
- Think step-by-step
- Decide next action
- Use tools
- Observe outputs
- Store observations in memory
- Continue until final plan is ready

Current Memory:
{self.memory}

Goal:
{goal}

Requirements:
{requirements}


"""
# IMPORTANT:

# Respond ONLY in JSON format.

# Example:

# {{
#     "thought": "I should analyze the goal first",
#     "action": "analyze_goal",
#     "action_input": "{goal}",
#     "final_answer": null
# }}

# OR

# {{
#     "thought": "I now have enough information",
#     "action": null,
#     "action_input": null,
#     "final_answer": "FULL FINAL PLAN"
# }}
        response = llm.invoke(prompt)

        return response.content

    def run(self, goal, requirements):

        for step in range(self.max_steps):

            print(f"\n===== STEP {step + 1} =====")

            output = self.think(goal, requirements)

            print("LLM OUTPUT:")
            print(output)

            parsed = json.loads(output)

            thought = parsed.get("thought")
            action = parsed.get("action")
            action_input = parsed.get("action_input")
            final_answer = parsed.get("final_answer")

            print("\nTHOUGHT:")
            print(thought)

            # FINAL ANSWER
            if final_answer:
                return final_answer

            # TOOL EXECUTION
            if action:

                tool = TOOLS.get(action)

                if not tool:
                    observation = f"Tool {action} not found"

                else:

                    if action == "create_plan":
                        observation = tool(goal, requirements)
                    else:
                        observation = tool(action_input)

                print("\nOBSERVATION:")
                print(observation)

                # STORE MEMORY
                self.memory.append({
                    "thought": thought,
                    "action": action,
                    "observation": observation
                })

        return "Agent stopped due to max iterations"


# ==========================================
# MAIN FUNCTION
# ==========================================

def generate_plan(goal, requirements):

    agent = PlanningAgent()

    result = agent.run(goal, requirements)

    return result


# ==========================================
# TEST
# ==========================================

if __name__ == "__main__":
    goal = "weight gain"

    requirements = """
    no non-veg
    """

    response = generate_plan(goal, requirements)

    print("\n\nFINAL RESULT:\n")
    print(response)