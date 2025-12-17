from __future__ import annotations
import os, json
from typing import List, Dict, Any, Optional
from openai import OpenAI
import httpx

ChatMessage = Dict[str, str]
ToolSpec = Dict[str, Any]

class ModelGateway:
    """
    Normalizes chat() across providers.
    Default: OpenAI (tool calling). HF/Ollama are best-effort text only.
    """
    def __init__(self):
        self.provider = os.getenv("PROVIDER", "openai").lower()
        self.openai_model = os.getenv("OPENAI_MODEL", "gpt-4o")
        self.hf_model = os.getenv("HF_MODEL", "")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "")
        self._oai = OpenAI()

    def chat(self, messages: List[ChatMessage], tools: Optional[List[ToolSpec]] = None,
             tool_choice: Optional[str] = None, temperature: float = 0.2,
             max_tokens: int = 700) -> Dict[str, Any]:
        if self.provider == "openai":
            kwargs = dict(model=self.openai_model, messages=messages,
                          temperature=temperature, max_tokens=max_tokens)
            if tools:
                kwargs["tools"] = tools
                if tool_choice:
                    kwargs["tool_choice"] = tool_choice
            return self._oai.chat.completions.create(**kwargs).model_dump()

        if self.provider == "hf":
            payload = {
                "inputs": self._format_hf_prompt(messages, tools),
                "parameters": {"max_new_tokens": max_tokens, "temperature": temperature}
            }
            r = httpx.post(
                f"https://api-inference.huggingface.co/models/{self.hf_model}",
                headers={"Authorization": f"Bearer {os.getenv('HF_API_TOKEN','')}",
                         "Content-Type": "application/json"},
                json=payload, timeout=60
            )
            txt = r.json()
            content = txt[0]["generated_text"] if isinstance(txt, list) else str(txt)
            return {"choices":[{"message":{"role":"assistant","content":content}}]}

        if self.provider == "ollama":
            body = {"model": self.ollama_model, "stream": False, "messages": messages}
            r = httpx.post("http://localhost:11434/api/chat", json=body, timeout=120)
            data = r.json()
            content = data.get("message",{}).get("content","")
            return {"choices":[{"message":{"role":"assistant","content":content}}]}

        raise ValueError(f"Unknown provider: {self.provider}")

    def _format_hf_prompt(self, messages, tools):
        out = []
        for m in messages:
            out.append(f"[{m.get('role','user').upper()}]: {m.get('content','')}")
        if tools:
            out.append("\n[TOOLS AVAILABLE]: " +
                       json.dumps([t.get("function",{}).get("name") for t in tools]))
        return "\n".join(out)
