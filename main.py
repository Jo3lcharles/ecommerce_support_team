from crewai import Agent, Task, Crew
from crewai.tools import SerperDevTool, WebsiteSearchTool
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Optional: Add more tools later
serper_tool = SerperDevTool()
search_tool = WebsiteSearchTool()

# === 1. CUSTOM AGENT ===
business_logic_agent = Agent(
    role="Business Logic Handler",
    goal="Apply custom business rules like refunds, priority handling, and loyalty points",
    backstory=(
        "Expert in internal company policies, loyalty programs, and refund handling. "
        "Knows how to apply nuanced business logic to customer requests."
    ),
    tools=[search_tool],
    verbose=True
)

# === 2. CREWAI PRE-BUILT AGENTS ===

customer_service_agent = Agent(
    role="Customer Service Representative",
    goal="Respond to customer inquiries with accuracy and care",
    backstory=(
        "Handles live customer queries, tracks orders, and explains policies. "
        "Polite, empathetic, and efficient."
    ),
    tools=[serper_tool, search_tool],
    verbose=True
)

faq_agent = Agent(
    role="FAQ Specialist",
    goal="Answer frequently asked customer questions about orders, delivery, and returns",
    backstory="Trained on the company FAQ knowledge base, excellent at fast resolution.",
    tools=[search_tool],
    verbose=True
)

escalation_agent = Agent(
    role="Escalation Manager",
    goal="Step in when customers are angry or need higher-level help",
    backstory=(
        "Trained support lead for escalations, calming upset customers and making final decisions. "
        "Knows when to offer discounts, escalate to supervisors, or close cases."
    ),
    tools=[search_tool],
    verbose=True
)

# === TASK: Process customer support ticket ===

support_task = Task(
    description="A customer reported that their package arrived late and the item is damaged. Apply business rules and provide a resolution.",
    expected_output="A detailed, empathetic customer support response including refund or replacement steps.",
    agent=business_logic_agent
)

# === CREW SETUP ===

support_crew = Crew(
    agents=[
        business_logic_agent,
        customer_service_agent,
        faq_agent,
        escalation_agent
    ],
    tasks=[support_task],
    verbose=True
)

# === RUN CREW ===
if __name__ == "__main__":
    print("🤖 Running E-commerce Customer Support Team...\n")
    result = support_crew.kickoff()
    print("\n✅ Final Response:\n", result)
