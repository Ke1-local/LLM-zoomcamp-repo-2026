import time
from dataclasses import dataclass, field
from datetime import datetime

from rag_helper import RAGBase

@dataclass
class LLMCallRecord:
    model: str
    prompt: str
    instructions: str
    answer: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    response_time: float
    cost: float
    timestamp: datetime = field(default_factory=datetime.now)

def calculate_cost(model, usage):
    cost = 0
    if "claude-haiku-4-5-20251001" in model:
        cost = (usage.input_tokens * 1.00 + usage.output_tokens * 5.00) / 1_000_000
    return cost

class RAGWithMetrics(RAGBase):
     
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_call: LLMCallRecord = None
        
    def llm(self, prompt):
        start_time = time.time()
        response = self._call_llm(prompt)
        response_time = time.time() - start_time
        self._log_response(prompt, response, response_time)
        return response

    def _call_llm(self, prompt):
        input_messages = [
            {"role": "user", "content": prompt}
        ]
        response = self.llm_client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=self.instructions,
            messages=input_messages
        )
        return response

    def _log_response(self, prompt, response, response_time):
        usage = response.usage
        cost = calculate_cost(self.model, usage)
        answer = "".join(b.text for b in response.content if b.type == "text")

        call_record = LLMCallRecord(
            model=self.model,
            prompt=prompt,
            instructions=self.instructions,
            answer=answer,
            prompt_tokens=usage.input_tokens,
            completion_tokens=usage.output_tokens,
            total_tokens=usage.input_tokens + usage.output_tokens,
            response_time=response_time,
            cost=cost,
        )
    
        # print(call_record)
        print(
            f"[{call_record.model}] "
            f"{call_record.prompt_tokens} in / {call_record.completion_tokens} out, "
            f"{call_record.response_time:.2f}s, ${call_record.cost:.6f}"
        )
        self.last_call = call_record
        self.last_call = call_record