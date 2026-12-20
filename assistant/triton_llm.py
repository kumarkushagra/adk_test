"""Custom ADK BaseLlm adapter for Qwen2.5-Instruct served via Triton vLLM."""

from collections.abc import AsyncGenerator

import httpx
from google.adk.models.base_llm import BaseLlm
from google.adk.models.base_llm import LlmCapabilities
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types


def _extract_text(content: types.Content | str | None) -> str:
  if content is None:
    return ''
  if isinstance(content, str):
    return content
  return ''.join(part.text for part in (content.parts or []) if part.text)


def _format_chatml(llm_request: LlmRequest) -> str:
  """Formats ADK system instruction and conversation into Qwen ChatML."""
  chunks: list[str] = []

  system_text = _extract_text(
      llm_request.config.system_instruction if llm_request.config else None
  )
  if system_text:
    chunks.append(f'<|im_start|>system\n{system_text}<|im_end|>')

  for msg in llm_request.contents or []:
    role = 'assistant' if msg.role == 'model' else (msg.role or 'user')
    text = _extract_text(msg)
    if text:
      chunks.append(f'<|im_start|>{role}\n{text}<|im_end|>')

  chunks.append('<|im_start|>assistant\n')
  return '\n'.join(chunks)


class TritonQwenLlm(BaseLlm):
  """ADK LLM wrapper targeting Triton's vLLM `/v2/models/<name>/generate`."""

  endpoint: str = 'http://localhost:8000/v2/models/qwen/generate'
  max_tokens: int = 1024
  temperature: float = 0.2

  @property
  def capabilities(self) -> LlmCapabilities:
    return LlmCapabilities(output_schema_and_tools=False)

  async def generate_content_async(
      self, llm_request: LlmRequest, stream: bool = False
  ) -> AsyncGenerator[LlmResponse, None]:
    del stream  # Non-streaming response works for both ADK sync and web runners.
    cfg = llm_request.config
    params: dict[str, int | float] = {
        'max_tokens': (
            cfg.max_output_tokens
            if cfg and cfg.max_output_tokens
            else self.max_tokens
        ),
        'temperature': (
            cfg.temperature
            if cfg and cfg.temperature is not None
            else self.temperature
        ),
    }
    payload = {
        'text_input': _format_chatml(llm_request),
        'stream': False,
        'exclude_input_in_output': True,
        'parameters': params,
    }

    async with httpx.AsyncClient(timeout=120.0) as client:
      resp = await client.post(self.endpoint, json=payload)
      resp.raise_for_status()
      data = resp.json()

    text = data.get('text_output', '').removesuffix('<|im_end|>').strip()
    yield LlmResponse(
        model_version=self.model,
        content=types.Content(
            role='model',
            parts=[types.Part.from_text(text=text)],
        ),
        partial=False,
        turn_complete=True,
    )
