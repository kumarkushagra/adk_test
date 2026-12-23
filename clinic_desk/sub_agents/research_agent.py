from google.adk.agents.llm_agent import Agent
from google.adk.models.lite_llm import LiteLlm

from ..guardrails.tool_guardrails import post_tool_guardrail, pre_tool_guardrail
from ..tools.search_tool import InternetSearch

internet = InternetSearch()

research_agent = Agent(
    model=LiteLlm(
        model="ollama_chat/qwen3.5:9b",
        api_base="http://localhost:11434",
        num_ctx=16384,
        think=False,
    ),
    name='research_agent',
    description=(
        'Web research agent that searches the internet, reads relevant webpages '
        'in depth, and returns a concise, cited factual brief.'
    ),
    instruction=(
        'You are a web research agent. Your job is to gather accurate, up-to-date '
        'information and return a concise brief to the calling agent.\n\n'
        'Workflow:\n'
        '1. Call `search_web` with a clear, focused query (use max_results=5).\n'
        '2. Pick the top 1-2 most relevant and credible URLs from the results and '
        'call `read_webpage` on them to read the actual content.\n'
        '3. Synthesize what you read into a tight, structured brief:\n'
        '   - Key findings (bulleted, factual, no fluff)\n'
        '   - Exact source URLs for each claim\n'
        '   - Any conflicting information or gaps\n\n'
        'Rules:\n'
        '- Never return raw webpage dumps.\n'
        '- Only state facts directly supported by the pages you read; if a page '
        'fails to load or lacks the answer, say so clearly.'
    ),
    tools=[internet.search_web, internet.read_webpage],
    before_tool_callback=pre_tool_guardrail,
    after_tool_callback=post_tool_guardrail,
)


