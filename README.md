# 🌐 AI Travel Planner & Trip Architect Agent

An elite, state-of-the-art AI Travel Agent that orchestrates multi-step travel planning. It leverages **LangChain**, **LangGraph**, and **AWS Bedrock (Amazon Nova Pro)** to analyze travel destinations, validate budget and dietary constraints, and automatically generate comprehensive, day-by-day markdown itineraries.

---

## 🏗️ Architecture & Flow

This project uses an agentic state-machine orchestration pattern. The agent runs a loop checking for tool invocations, processing observations, and updating its state until the trip planning objective is achieved.

```mermaid
graph TD
    User([User Goal & Requirements]) --> AgentExecutor[Agent Graph / Executor]
    AgentExecutor --> LLM[AWS Bedrock Nova Pro]
    LLM -->|Identify Next Tool| Decision{Tool Call Needed?}
    Decision -->|Yes| Tools[Agent Tools]
    Tools -->|analyze_goal| Tool1[Destination Analyzer]
    Tools -->|analyze_requirements| Tool2[Constraint Validator]
    Tools -->|create_plan| Tool3[Plan Synthesizer]
    Tool1 & Tool2 & Tool3 -->|Observation| AgentExecutor
    Decision -->|No| FinalPlan([Generated Markdown Itinerary])
```

---

## 🚀 Key Features

*   **State-of-the-Art LLM Integration:** Powered by `amazon.nova-pro-v1:0` via AWS Bedrock for fast, intelligent reasoning and native tool calling.
*   **Modern Orchestration:** Built on top of LangGraph's robust state management for reliability and control over complex, multi-step logic.
*   **Structured Output & Validation:** Enforces strict Pydantic inputs for tool arguments (`CreatePlanInput`) to ensure stable execution.
*   **Modular Architecture:** Easily extendable to integrate new tools (e.g., live flight search, hotel booking APIs, weather retrieval).
*   **Secure Config Management:** Strict credential management using environment isolation (`python-dotenv`) preventing API leaks.

---

## 📦 Project Structure

```text
├── .gitignore          # Prevents tracking credentials (.env) and Python artifacts
├── .env                # Local environment variables containing secret AWS keys (IGNORED BY GIT)
├── requirements.txt    # Declared project dependencies with precise constraints
├── main.py             # Primary entry point: LangGraph-based CLI Travel Agent
├── app.py              # Alternative entry point: Custom ReAct planning loop
└── demo.py             # Tool-calling agent sandbox
```

---

## 🛠️ Setup & Installation

### 1. Clone the Repository
```bash
git clone <your-repository-url>
cd travel_agent
```

### 2. Set Up a Virtual Environment
Create and activate a clean virtual environment to manage dependencies:
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
Install all required libraries:
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create a file named `.env` in the root of the project and populate it with your AWS credentials:
```env
AWS_ACCESS_KEY_ID=your_aws_access_key_here
AWS_SECRET_ACCESS_KEY=your_aws_secret_key_here
AWS_DEFAULT_REGION=us-east-1
```
> [!IMPORTANT]
> The `.env` file is excluded from git commits by the `.gitignore` configuration. **Never check this file into source control.**

---

## 🏃 Running the Application

To run the interactive Command Line interface:
```bash
python main.py
```

### Example Session
```text
==================================================
   🌐 Welcome to the AI Travel Planner Agent 🌐   
==================================================

What is your primary travel goal/destination?
> A 5-day cultural trip to Kyoto, Japan.

What are your specific requirements (budget, diet, hotel/stay preferences, duration)?
> Budget: Mid-range, Diet: Vegetarian, Stay: Traditional Ryokan if possible.

🤖 Architecting your trip... (Thinking step-by-step) 🤖

[Agent invokes analyze_goal for Kyoto...]
[Agent invokes analyze_requirements for vegetarian diet and Ryokan stay...]
[Agent synthesizes the plan...]

================ YOUR TRIP PLAN ================
# Kyoto Culture & Ryokan Experience - 5 Day Itinerary

... Detailed Markdown output including stay, day-by-day sightseeing, and food recommendations ...
```

---

## 🔒 Security & Best Practices

1.  **Credential Safety:** The repository contains a `.gitignore` preset targeting the `.env` file. Do not commit credentials.
2.  **Model Configuration:** The model is set to `amazon.nova-pro-v1:0`. Ensure your AWS IAM role has access to Bedrock models in the selected region.
3.  **Strict Typing:** Pydantic is used to validate arguments passed to the LLM to prevent formatting deviations.

---
*Created and maintained by Vishwa.*
