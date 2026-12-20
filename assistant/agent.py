from google.adk.agents.llm_agent import Agent
from .triton_llm import TritonQwenLlm

root_agent = Agent(
    model=TritonQwenLlm(model='qwen'),
    name='root_agent',
    description='A helpful assistant for user questions.',
    instruction='Answer user questions to the best of your knowledge',
)