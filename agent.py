import os
import operator
from typing import Annotated, List, TypedDict, Literal
from dotenv import load_dotenv

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# Optional LLM support (works with OpenAI key, falls back cleanly if absent)
try:
    from langchain_openai import ChatOpenAI
except ImportError:
    ChatOpenAI = None


# ---------------------------------------------------------------------------
# 1. Tools (2 distinct retrieval mechanisms with source metadata)
# ---------------------------------------------------------------------------

MOCK_WEB_INDEX = {
    "langgraph": [
        {
            "title": "LangGraph Stateful Multi-Actor Applications",
            "url": "https://docs.langchain.com/oss/python/langgraph/overview",
            "snippet": "LangGraph models agent workflows as cyclic graphs with typed shared state, conditional edges, and built-in checkpointing.",
        },
        {
            "title": "Persistence and Memory in LangGraph",
            "url": "https://docs.langchain.com/oss/python/langgraph/persistence",
            "snippet": "Checkpointers like MemorySaver and SqliteSaver persist graph state per thread_id across multi-turn sessions.",
        },
    ],
    "rag": [
        {
            "title": "Retrieval-Augmented Generation Evaluation Patterns",
            "url": "https://example.org/research/rag-eval-2026",
            "snippet": "Effective research agents separate query planning, multi-source retrieval, and grounded citation synthesis.",
        }
    ],
}

INTERNAL_DOCS = {
    "architecture_guidelines": {
        "source": "internal://engineering/agent-standards-v2.md",
        "content": "All research agents must cap retry loops at <= 2 iterations, attach verifiable source URIs to every claim, and degrade gracefully when external APIs fail.",
    },
    "deployment_checklist": {
        "source": "internal://ops/production-readiness.md",
        "content": "Use thread-scoped checkpointing for conversational continuity and log tool execution traces for auditability.",
    },
}

GREETINGS = {
    "hi",
    "hello",
    "hey",
    "yo",
    "good morning",
    "good afternoon",
    "good evening",
}


@tool
def web_search_sim(query: str) -> List[dict]:
    """Search external web sources for a research query and return titled snippets with URLs."""
    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")
    if "trigger_error" in query.lower():
        raise ConnectionError("Simulated upstream search timeout.")

    q_lower = query.lower()
    matches = []
    for keyword, entries in MOCK_WEB_INDEX.items():
        if keyword in q_lower:
            matches.extend(entries)

    if not matches:
        matches.append(
            {
                "title": f"General Overview: {query.strip()}",
                "url": f"https://search.example.com/topic?q={query.strip().replace(' ', '+')}",
                "snippet": f"Structured summary covering core concepts, trade-offs, and practical applications of {query.strip()}.",
            }
        )
    return matches


@tool
def internal_doc_lookup(topic: str) -> List[dict]:
    """Retrieve internal engineering and operational reference documents matching a topic."""
    if not topic or not topic.strip():
        return []

    t_lower = topic.lower()
    results = []
    for key, doc in INTERNAL_DOCS.items():
        if any(word in t_lower for word in ["agent", "langgraph", "architecture", "memory", "state", "error", "research"]):
            results.append({"title": key, "url": doc["source"], "snippet": doc["content"]})
    return results


TOOLS_BY_NAME = {
    "web_search_sim": web_search_sim,
    "internal_doc_lookup": internal_doc_lookup,
}


# ---------------------------------------------------------------------------
# 2. Graph State Schema
# ---------------------------------------------------------------------------

class ResearchState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    research_topic: str
    sub_queries: List[str]
    findings: Annotated[List[dict], operator.add]
    sources: Annotated[List[str], operator.add]
    retry_count: int
    error: str
    direct_reply: str


# ---------------------------------------------------------------------------
# 3. Graph Nodes
# ---------------------------------------------------------------------------

def planner_node(state: ResearchState) -> dict:
    """Extracts the latest user turn, handles greetings directly, or builds sub-queries."""
    last_user_msg = ""
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            last_user_msg = msg.content.strip()
            break

    if not last_user_msg:
        return {"error": "Empty user prompt received.", "sub_queries": [], "direct_reply": ""}

    cleaned = last_user_msg.lower().rstrip("!.?")
    if cleaned in GREETINGS:
        return {
            "direct_reply": "Hello! What topic would you like me to research today?",
            "sub_queries": [],
            "error": "",
        }

    # Carry forward prior topic context on follow-up turns
    prior_topic = state.get("research_topic", "")
    active_topic = (
        f"{prior_topic} — Follow-up: {last_user_msg}"
        if prior_topic and len(last_user_msg.split()) < 8
        else last_user_msg
    )

    sub_queries = [
        last_user_msg,
        f"{last_user_msg} architecture best practices",
    ]

    return {
        "research_topic": active_topic,
        "sub_queries": sub_queries,
        "retry_count": 0,
        "error": "",
        "direct_reply": "",
    }


def researcher_node(state: ResearchState) -> dict:
    """Executes tool calls across web_search_sim and internal_doc_lookup with error handling."""
    queries = state.get("sub_queries", [])
    retry_count = state.get("retry_count", 0)
    collected_findings = []
    collected_sources = []

    try:
        # Call Tool 1: Simulated Web Search
        primary_q = queries[0] if retry_count == 0 else f"{queries[0]} detailed guide"
        web_results = TOOLS_BY_NAME["web_search_sim"].invoke({"query": primary_q})
        for item in web_results:
            collected_findings.append(item)
            if item["url"] not in collected_sources:
                collected_sources.append(item["url"])

        # Call Tool 2: Internal Document Retrieval
        doc_results = TOOLS_BY_NAME["internal_doc_lookup"].invoke({"topic": primary_q})
        for doc in doc_results:
            collected_findings.append(doc)
            if doc["url"] not in collected_sources:
                collected_sources.append(doc["url"])

        return {
            "findings": collected_findings,
            "sources": collected_sources,
            "retry_count": retry_count + 1,
            "error": "",
        }
    except Exception as exc:
        return {
            "error": f"Tool execution failed: {exc}",
            "retry_count": retry_count + 1,
        }


def responder_node(state: ResearchState) -> dict:
    """Returns a direct greeting if set, or synthesizes grounded findings with citations."""
    if state.get("direct_reply"):
        return {"messages": [AIMessage(content=state["direct_reply"])]}

    topic = state.get("research_topic", "Unknown Topic")
    findings = state.get("findings", [])
    unique_sources = list(dict.fromkeys(state.get("sources", [])))

    # Use OpenAI LLM if configured; otherwise produce deterministic grounded synthesis
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key and ChatOpenAI is not None:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        evidence_block = "\n".join(
            f"- [{f['title']}]({f['url']}): {f['snippet']}" for f in findings[-6:]
        )
        prompt = (
            f"You are a research assistant. Answer the user's request grounded ONLY in the evidence below.\n"
            f"Topic/Context: {topic}\n\nEvidence:\n{evidence_block}\n\n"
            f"Provide a clear answer followed by a 'Sources:' bullet list."
        )
        ai_reply = llm.invoke(prompt).content
    else:
        bullets = "\n".join(
            f"- **{f['title']}**: {f['snippet']}" for f in findings[-4:]
        )
        source_lines = "\n".join(f"- {src}" for src in unique_sources)
        ai_reply = (
            f"### Research Summary: {topic}\n\n"
            f"{bullets}\n\n"
            f"**Sources:**\n{source_lines}"
        )

    return {"messages": [AIMessage(content=ai_reply)]}


def fallback_node(state: ResearchState) -> dict:
    """Handles tool or input errors gracefully without terminating the session."""
    err = state.get("error", "Unknown error")
    msg = (
        f"I encountered a recoverable issue while researching your request ({err}). "
        f"Please refine your query or try again—your previous session state remains intact."
    )
    return {"messages": [AIMessage(content=msg)], "error": ""}


# ---------------------------------------------------------------------------
# 4. Conditional Routing Functions
# ---------------------------------------------------------------------------

def route_after_planner(state: ResearchState) -> Literal["researcher", "responder", "fallback"]:
    if state.get("error"):
        return "fallback"
    if state.get("direct_reply"):
        return "responder"
    if not state.get("sub_queries"):
        return "fallback"
    return "researcher"


def route_after_researcher(state: ResearchState) -> Literal["researcher", "responder", "fallback"]:
    if state.get("error"):
        return "fallback"
    # Retry once if fewer than 2 findings were retrieved
    if len(state.get("findings", [])) < 2 and state.get("retry_count", 0) < 2:
        return "researcher"
    return "responder"


# ---------------------------------------------------------------------------
# 5. Build & Compile Graph
# ---------------------------------------------------------------------------

def build_research_graph():
    builder = StateGraph(ResearchState)

    builder.add_node("planner", planner_node)
    builder.add_node("researcher", researcher_node)
    builder.add_node("responder", responder_node)
    builder.add_node("fallback", fallback_node)

    builder.add_edge(START, "planner")
    builder.add_conditional_edges(
        "planner",
        route_after_planner,
        {
            "researcher": "researcher",
            "responder": "responder",
            "fallback": "fallback",
        },
    )
    builder.add_conditional_edges(
        "researcher",
        route_after_researcher,
        {
            "researcher": "researcher",
            "responder": "responder",
            "fallback": "fallback",
        },
    )
    builder.add_edge("responder", END)
    builder.add_edge("fallback", END)

    memory = MemorySaver()
    return builder.compile(checkpointer=memory)


# ---------------------------------------------------------------------------
# 6. Interactive Session Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app = build_research_graph()
    config = {"configurable": {"thread_id": "interactive-session-01"}}

    print("Research Assistant ready. Type 'exit' to quit.")
    while True:
        user_text = input("\nYou: ").strip()
        if user_text.lower() in {"exit", "quit"}:
            break
        result = app.invoke({"messages": [HumanMessage(content=user_text)]}, config=config)
        print("\n" + result["messages"][-1].content)
        print(f"\n[State Check] Total accumulated findings in thread: {len(result['findings'])}")