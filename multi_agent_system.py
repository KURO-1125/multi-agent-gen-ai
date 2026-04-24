"""
Multi-Agent Research Paper Assistant System
Uses LangChain and LangGraph to orchestrate multiple AI agents for research paper creation.

Agents:
1. Research Agent - Gathers information and sources
2. Outline Agent - Creates structured paper outline
3. Writer Agent - Writes paper sections
4. Reviewer Agent - Reviews and provides feedback
"""

import os
from typing import TypedDict, Annotated, List
import operator
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables (optional, for .env file support)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv not required if using environment variables directly


# Define the shared state structure
class ResearchState(TypedDict):
    """Shared state passed between agents"""
    topic: str
    research_notes: Annotated[List[str], operator.add]
    outline: str
    draft_content: str
    review_feedback: str
    final_output: str
    current_step: str


# Initialize LLM - Using Groq (Free and FAST!)
# Get free API key from: https://console.groq.com/keys
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.7,
    groq_api_key=os.getenv("GROQ_API_KEY")
)


# Agent 1: Research Agent
def research_agent(state: ResearchState) -> ResearchState:
    """
    Research Agent: Gathers key information and insights about the topic
    """
    print("\n🔍 Research Agent is working...")
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a research specialist. Your job is to gather key information, 
        facts, and insights about a given topic. Provide 5-7 important points that would be 
        useful for writing a research paper."""),
        ("human", "Research topic: {topic}")
    ])
    
    chain = prompt | llm
    response = chain.invoke({"topic": state["topic"]})
    
    research_notes = [response.content]
    
    return {
        **state,
        "research_notes": research_notes,
        "current_step": "research_complete"
    }


# Agent 2: Outline Agent
def outline_agent(state: ResearchState) -> ResearchState:
    """
    Outline Agent: Creates a structured outline based on research
    """
    print("\n📋 Outline Agent is working...")
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an academic writing expert. Create a clear, structured outline 
        for a research paper based on the research notes provided. Include introduction, 
        main sections, and conclusion."""),
        ("human", """Topic: {topic}
        
Research Notes:
{research_notes}

Create a detailed outline.""")
    ])
    
    chain = prompt | llm
    response = chain.invoke({
        "topic": state["topic"],
        "research_notes": "\n".join(state["research_notes"])
    })
    
    return {
        **state,
        "outline": response.content,
        "current_step": "outline_complete"
    }


# Agent 3: Writer Agent
def writer_agent(state: ResearchState) -> ResearchState:
    """
    Writer Agent: Writes the paper content based on outline and research
    """
    print("\n✍️ Writer Agent is working...")
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a skilled academic writer. Write a comprehensive research paper 
        section based on the outline and research notes. Make it informative, well-structured, 
        and engaging."""),
        ("human", """Topic: {topic}

Outline:
{outline}

Research Notes:
{research_notes}

Write the paper content (aim for 300-400 words).""")
    ])
    
    chain = prompt | llm
    response = chain.invoke({
        "topic": state["topic"],
        "outline": state["outline"],
        "research_notes": "\n".join(state["research_notes"])
    })
    
    return {
        **state,
        "draft_content": response.content,
        "current_step": "draft_complete"
    }


# Agent 4: Reviewer Agent
def reviewer_agent(state: ResearchState) -> ResearchState:
    """
    Reviewer Agent: Reviews the draft and provides feedback
    """
    print("\n🔎 Reviewer Agent is working...")
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an academic reviewer. Review the paper draft and provide:
        1. Strengths (2-3 points)
        2. Areas for improvement (2-3 points)
        3. Overall assessment
        Be constructive and specific."""),
        ("human", """Topic: {topic}

Draft Content:
{draft_content}

Provide your review.""")
    ])
    
    chain = prompt | llm
    response = chain.invoke({
        "topic": state["topic"],
        "draft_content": state["draft_content"]
    })
    
    return {
        **state,
        "review_feedback": response.content,
        "current_step": "review_complete"
    }


# Final compilation node
def compile_final_output(state: ResearchState) -> ResearchState:
    """
    Compiles all outputs into a final structured document
    """
    print("\n📦 Compiling final output...")
    
    final_output = f"""
{'='*80}
RESEARCH PAPER ASSISTANT - FINAL OUTPUT
{'='*80}

TOPIC: {state['topic']}

{'='*80}
RESEARCH NOTES
{'='*80}
{chr(10).join(state['research_notes'])}

{'='*80}
OUTLINE
{'='*80}
{state['outline']}

{'='*80}
DRAFT CONTENT
{'='*80}
{state['draft_content']}

{'='*80}
REVIEWER FEEDBACK
{'='*80}
{state['review_feedback']}

{'='*80}
"""
    
    return {
        **state,
        "final_output": final_output,
        "current_step": "complete"
    }


# Build the LangGraph workflow
def create_workflow() -> StateGraph:
    """
    Creates the LangGraph workflow with nodes and edges
    """
    # Initialize the graph
    workflow = StateGraph(ResearchState)
    
    # Add nodes (agents)
    workflow.add_node("research", research_agent)
    workflow.add_node("outline", outline_agent)
    workflow.add_node("writer", writer_agent)
    workflow.add_node("reviewer", reviewer_agent)
    workflow.add_node("compile", compile_final_output)
    
    # Define edges (workflow)
    workflow.set_entry_point("research")
    workflow.add_edge("research", "outline")
    workflow.add_edge("outline", "writer")
    workflow.add_edge("writer", "reviewer")
    workflow.add_edge("reviewer", "compile")
    workflow.add_edge("compile", END)
    
    return workflow.compile()


def main():
    """
    Main function to run the multi-agent system
    """
    print("="*80)
    print("🤖 MULTI-AGENT RESEARCH PAPER ASSISTANT")
    print("="*80)
    print("\nThis system uses 4 specialized agents:")
    print("1. 🔍 Research Agent - Gathers information")
    print("2. 📋 Outline Agent - Creates structure")
    print("3. ✍️  Writer Agent - Writes content")
    print("4. 🔎 Reviewer Agent - Provides feedback")
    print("="*80)
    
    # Get user input
    topic = input("\nEnter your research topic: ").strip()
    
    if not topic:
        print("❌ No topic provided. Exiting.")
        return
    
    # Initialize state
    initial_state = {
        "topic": topic,
        "research_notes": [],
        "outline": "",
        "draft_content": "",
        "review_feedback": "",
        "final_output": "",
        "current_step": "start"
    }
    
    # Create and run workflow
    print(f"\n🚀 Starting multi-agent workflow for topic: '{topic}'")
    print("-"*80)
    
    app = create_workflow()
    
    # Execute the workflow
    final_state = app.invoke(initial_state)
    
    # Display results
    print("\n" + "="*80)
    print("✅ WORKFLOW COMPLETE!")
    print("="*80)
    print(final_state["final_output"])
    
    # Save to file
    output_filename = f"research_output_{topic.replace(' ', '_')[:30]}.txt"
    with open(output_filename, "w", encoding="utf-8") as f:
        f.write(final_state["final_output"])
    
    print(f"\n💾 Output saved to: {output_filename}")
    print("\n" + "="*80)


if __name__ == "__main__":
    main()
