"""Local SLM answer generator (Qwen/Qwen2.5-1.5B-Instruct, greedy decoding, 48-token cap)."""

import time
from typing import Sequence, Tuple


class LocalSLMGenerator:
    """Fixed short-answer generator over top-K retrieved paragraphs."""

    SYSTEM_PROMPT = (
        "Answer the multi-hop question concisely using only the provided context paragraphs. "
        "Output only the short answer phrase without explanation."
    )

    def __init__(self, model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"):
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto" if self.device == "cuda" else None,
        )
        self.model.eval()

    def generate(
        self,
        question: str,
        passages: Sequence[str],
        max_new_tokens: int = 48,
    ) -> Tuple[str, float, int]:
        import torch  # type: ignore

        context = "\n\n".join(f"[{i+1}] {p}" for i, p in enumerate(passages))
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([prompt], return_tensors="pt").to(self.device)
        prompt_tokens = int(inputs.input_ids.shape[1])

        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        gen_ids = out[0][prompt_tokens:]
        answer = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return answer, elapsed_ms, prompt_tokens
