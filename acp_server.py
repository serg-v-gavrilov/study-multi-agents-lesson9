"""
ACP Server — exposes Planner, Researcher, and Critic as ACP agents.

Each agent connects to SearchMCP (port 8901) for tools.
Port: 8903
"""
import asyncio

from acp_sdk.models import Message, MessagePart
from acp_sdk.server import Server
from fastmcp import Client as MCPClient
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from config import Settings, SEARCH_MCP_URL, PLANNER_PROMPT, RESEARCHER_PROMPT, CRITIC_PROMPT
from mcp_utils import mcp_tools_to_langchain
from schemas import ResearchPlan, CritiqueResult

acp_server = Server()


def _make_model():
    return ChatOpenAI(
        model=Settings.model_name,
        api_key=Settings.api_key.get_secret_value(),
    )


# ---------------------------------------------------------------------------
# Planner Agent
# ---------------------------------------------------------------------------

@acp_server.agent(
    name="planner",
    description="Decomposes a research request into a structured ResearchPlan. "
                "Uses web_search and knowledge_search for preliminary domain exploration.",
)
async def planner_handler(input: list[Message]) -> Message:
    user_text = input[-1].parts[0].content

    async with MCPClient(SEARCH_MCP_URL) as mcp_client:
        mcp_tools = await mcp_client.list_tools()
        # Planner only needs search tools (no read_url)
        search_tools = [t for t in mcp_tools if t.name in ("web_search", "knowledge_search")]
        lc_tools = mcp_tools_to_langchain(search_tools, mcp_client)

        agent = create_agent(
            model=_make_model(),
            tools=lc_tools,
            system_prompt=PLANNER_PROMPT,
            response_format=ResearchPlan,
        )
        result = await agent.ainvoke({"messages": [("user", user_text)]})

    structured: ResearchPlan | None = result.get("structured_response")
    if structured is not None:
        print(f"\n  📎 ResearchPlan(\n"
              f"       goal={structured.goal!r},\n"
              f"       search_queries={structured.search_queries},\n"
              f"       sources_to_check={structured.sources_to_check},\n"
              f"       output_format={structured.output_format!r}\n"
              f"     )")
        content = structured.model_dump_json()
    else:
        content = result["messages"][-1].content

    return Message(role="agent", parts=[MessagePart(content=content)])


# ---------------------------------------------------------------------------
# Researcher Agent
# ---------------------------------------------------------------------------

@acp_server.agent(
    name="researcher",
    description="Conducts deep research using web_search, read_url, and knowledge_search. "
                "Returns detailed findings with sources.",
)
async def researcher_handler(input: list[Message]) -> Message:
    user_text = input[-1].parts[0].content

    async with MCPClient(SEARCH_MCP_URL) as mcp_client:
        mcp_tools = await mcp_client.list_tools()
        lc_tools = mcp_tools_to_langchain(mcp_tools, mcp_client)

        agent = create_agent(
            model=_make_model(),
            tools=lc_tools,
            system_prompt=RESEARCHER_PROMPT,
        )
        result = await agent.ainvoke({"messages": [("user", user_text)]})

    content = result["messages"][-1].content
    return Message(role="agent", parts=[MessagePart(content=content)])


# ---------------------------------------------------------------------------
# Critic Agent
# ---------------------------------------------------------------------------

@acp_server.agent(
    name="critic",
    description="Evaluates research quality by independently verifying findings. "
                "Checks freshness, completeness, and structure. Returns CritiqueResult.",
)
async def critic_handler(input: list[Message]) -> Message:
    user_text = input[-1].parts[0].content

    async with MCPClient(SEARCH_MCP_URL) as mcp_client:
        mcp_tools = await mcp_client.list_tools()
        lc_tools = mcp_tools_to_langchain(mcp_tools, mcp_client)

        agent = create_agent(
            model=_make_model(),
            tools=lc_tools,
            system_prompt=CRITIC_PROMPT,
            response_format=CritiqueResult,
        )
        result = await agent.ainvoke({"messages": [("user", user_text)]})

    structured: CritiqueResult | None = result.get("structured_response")
    if structured is not None:
        verdict_icon = "✅" if structured.verdict == "APPROVE" else "🔄"
        print(f"\n  📎 CritiqueResult(\n"
              f"       verdict={structured.verdict!r},\n"
              f"       is_fresh={structured.is_fresh},\n"
              f"       is_complete={structured.is_complete},\n"
              f"       is_well_structured={structured.is_well_structured},\n"
              f"       strengths={structured.strengths},\n"
              f"       gaps={structured.gaps},\n"
              f"       revision_requests={structured.revision_requests}\n"
              f"     ) {verdict_icon}")
        content = structured.model_dump_json()
    else:
        content = result["messages"][-1].content

    return Message(role="agent", parts=[MessagePart(content=content)])


if __name__ == "__main__":
    # Workaround: acp-sdk 1.0.3 passes uvicorn.Config args positionally, but
    # uvicorn 0.30+ added new params in the middle, shifting SSL args and
    # causing a TypeError. We build the ASGI app and run uvicorn directly
    # with keyword args to avoid the mismatch.
    import uvicorn
    from acp_sdk.server.app import create_app

    app = create_app(*acp_server.agents, lifespan=acp_server.lifespan)
    uvicorn.run(app, host=Settings.acp_host, port=Settings.acp_port)
