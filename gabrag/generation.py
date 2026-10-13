"""
Answer generation backends (copied from ``baseline/experiments/generation.py``
with imports fixed) plus a disk cache.

All backends share the *same* prompt template as the original AB-RAG code
(asserted by ``tests/test_generation.py``), so baseline and G-ABRAG answers
come from identical prompts.

Backends
  * ``HFGenerator``       local HuggingFace model, greedy decoding, real per-token
                          log-probabilities (Signal 1 = mean token probability).
                          Optional 4-bit NF4 quantisation so a 3B model fits in 4 GB.
  * ``ClaudeGenerator``   Anthropic API, Signal 1 = self-consistency over n samples.
  * ``OllamaGenerator``   Ollama, Signal 1 = self-consistency over n samples.

``CachedGenerator`` wraps any backend with a JSONL cache keyed by a hash of
(model spec, prompt, decoding parameters); the model is loaded lazily, only
on a cache miss, so replays and re-runs are free.
"""
from __future__ import annotations

import json
import os
import time
from collections import Counter
from pathlib import Path

from .config import CACHE_DIR, CONFIG
from .io import sha

PROMPT_TEMPLATE = (
    "Answer the question using ONLY the evidence below. "
    "Give a short, direct answer (a few words). If the evidence is insufficient, say 'unknown'.\n\n"
    "Evidence:\n{evidence}\n\n"
    "Question: {question}\nAnswer:"
)


def build_prompt(question: str, evidence_texts: list[str]) -> str:
    ev = "\n".join(f"[{i+1}] {t}" for i, t in enumerate(evidence_texts))
    return PROMPT_TEMPLATE.format(evidence=ev, question=question)


# ----------------------------------------------------------------------
# LOCAL HUGGINGFACE BACKEND
# ----------------------------------------------------------------------
class HFGenerator:
    signal1_kind = "token_logprob"
    prefill_chunk = 384          # tokens per KV-cache prefill step

    def __init__(self, model_name: str, quant: str | None = None, device: str = "cuda",
                 max_new_tokens: int = 64):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device
        self.max_new_tokens = max_new_tokens
        print(f"loading local model {model_name} (quant={quant}) on {device} ...")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        kwargs = {}
        if quant == "4bit":
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
            kwargs["device_map"] = {"": 0}
        else:
            kwargs["dtype"] = torch.float16 if device == "cuda" else torch.float32
            kwargs["device_map"] = device
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        self.model.eval()

    def chat_text(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        # date_string pins the "Today Date" line of the Llama-3.x chat template,
        # which otherwise changes every day; other templates ignore it.
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            date_string="26 Jul 2024")

    def generate(self, question: str, evidence_texts: list[str]) -> dict:
        torch = self.torch
        text = self.chat_text(build_prompt(question, evidence_texts))
        inputs = self.tok(text, return_tensors="pt").to(self.model.device)
        ids = inputs["input_ids"]
        t0 = time.perf_counter()
        with torch.no_grad():
            # Memory: a 2-5k-token prompt in one forward pass needs ~1 GB of transient
            # attention buffers and overflows a 4 GB card. Pre-filling the KV cache in
            # chunks is the same causal computation with a small, bounded peak.
            past = None
            for s in range(0, ids.shape[1] - 1, self.prefill_chunk):
                e = min(s + self.prefill_chunk, ids.shape[1] - 1)
                past = self.model(input_ids=ids[:, s:e], past_key_values=past, use_cache=True,
                                  logits_to_keep=1).past_key_values
            out = self.model.generate(
                **inputs,
                past_key_values=past,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,                 # deterministic
                output_scores=True,
                return_dict_in_generate=True,
                pad_token_id=self.tok.eos_token_id,
            )
        if self.device == "cuda":
            torch.cuda.synchronize()
        latency = time.perf_counter() - t0
        del past
        if self.device == "cuda" and torch.cuda.memory_reserved() > 3.4 * 2**30:
            torch.cuda.empty_cache()             # keep the caching allocator below the VRAM limit
        n_prompt = int(inputs["input_ids"].shape[1])
        gen_ids = out.sequences[0][n_prompt:]
        answer = self.tok.decode(gen_ids, skip_special_tokens=True).strip()
        token_logprobs = []
        for i, score in enumerate(out.scores):
            logprobs = torch.log_softmax(score[0].float(), dim=-1)
            token_logprobs.append(float(logprobs[gen_ids[i]].item()))
        return {
            "answer": answer,
            "token_logprobs": token_logprobs,
            "signal1_kind": self.signal1_kind,
            "n_prompt_tokens": n_prompt,
            "n_new_tokens": int(len(gen_ids)),
            "n_llm_calls": 1,
            "latency_s": round(latency, 4),
        }


# ----------------------------------------------------------------------
# SELF-CONSISTENCY BACKENDS (closed API / Ollama)
# ----------------------------------------------------------------------
def _norm_sc(s: str) -> str:
    return " ".join(s.lower().strip().split())


def _modal(samples: list[str]) -> tuple[str, float]:
    norms = [_norm_sc(s) for s in samples]
    modal_norm, modal_count = Counter(norms).most_common(1)[0]
    answer = next(s for s in samples if _norm_sc(s) == modal_norm)
    return answer, modal_count / len(samples)


class ClaudeGenerator:
    signal1_kind = "self_consistency"

    def __init__(self, model_name: str, n_samples: int = 3, max_tokens: int = 64):
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY not set.")
        from anthropic import Anthropic
        self.client = Anthropic()
        self.model, self.n_samples, self.max_tokens = model_name, n_samples, max_tokens

    def generate(self, question: str, evidence_texts: list[str]) -> dict:
        prompt = build_prompt(question, evidence_texts)
        samples, n_in, n_out = [], 0, 0
        t0 = time.perf_counter()
        for _ in range(self.n_samples):
            msg = self.client.messages.create(
                model=self.model, max_tokens=self.max_tokens, temperature=0.7,
                messages=[{"role": "user", "content": prompt}])
            samples.append("".join(b.text for b in msg.content if b.type == "text").strip())
            n_in += msg.usage.input_tokens
            n_out += msg.usage.output_tokens
        answer, consistency = _modal(samples)
        return {"answer": answer, "self_consistency": consistency, "samples": samples,
                "signal1_kind": self.signal1_kind, "n_prompt_tokens": n_in,
                "n_new_tokens": n_out, "n_llm_calls": self.n_samples,
                "latency_s": round(time.perf_counter() - t0, 4)}


class OllamaGenerator:
    signal1_kind = "self_consistency"

    def __init__(self, model_name: str, n_samples: int = 3, max_tokens: int = 64):
        import ollama
        self.ollama = ollama
        self.model, self.n_samples, self.max_tokens = model_name, n_samples, max_tokens
        ollama.show(model_name)   # fail early if the model is not pulled

    def generate(self, question: str, evidence_texts: list[str]) -> dict:
        prompt = build_prompt(question, evidence_texts)
        t0 = time.perf_counter()
        samples = [self.ollama.generate(
            model=self.model, prompt=prompt,
            options={"temperature": 0.7, "num_predict": self.max_tokens})["response"].strip()
            for _ in range(self.n_samples)]
        answer, consistency = _modal(samples)
        return {"answer": answer, "self_consistency": consistency, "samples": samples,
                "signal1_kind": self.signal1_kind, "n_prompt_tokens": None,
                "n_new_tokens": None, "n_llm_calls": self.n_samples,
                "latency_s": round(time.perf_counter() - t0, 4)}


def backend_spec(backend: str) -> dict:
    """Everything that determines a backend's output (used in the cache key)."""
    if backend in CONFIG["backends"]:
        b = CONFIG["backends"][backend]
        return {"kind": "hf", "model": b["model"], "quant": b["quant"],
                "max_new_tokens": CONFIG["max_new_tokens"], "decoding": "greedy"}
    if backend == "claude":
        return {"kind": "claude", "model": CONFIG["claude_model"],
                "n_samples": CONFIG["n_consistency_samples"],
                "max_new_tokens": CONFIG["max_new_tokens"], "decoding": "T=0.7"}
    if backend == "ollama":
        return {"kind": "ollama", "model": CONFIG["ollama_model"],
                "n_samples": CONFIG["n_consistency_samples"],
                "max_new_tokens": CONFIG["max_new_tokens"], "decoding": "T=0.7"}
    raise ValueError(f"unknown backend: {backend}")


def get_generator(backend: str, device: str = "cuda"):
    spec = backend_spec(backend)
    if spec["kind"] == "hf":
        return HFGenerator(spec["model"], quant=spec["quant"], device=device,
                           max_new_tokens=spec["max_new_tokens"])
    if spec["kind"] == "claude":
        return ClaudeGenerator(spec["model"], spec["n_samples"], spec["max_new_tokens"])
    return OllamaGenerator(spec["model"], spec["n_samples"], spec["max_new_tokens"])


class CachedGenerator:
    """Disk-cached generator; the underlying model is loaded only on a cache miss."""

    def __init__(self, backend: str, device: str = "cuda", cache_dir: Path | None = None,
                 allow_compute: bool = True):
        self.backend, self.device = backend, device
        self.spec = backend_spec(backend)
        self.allow_compute = allow_compute
        self.path = (cache_dir or CACHE_DIR / "gen") / f"{backend}.jsonl"
        self._gen = None
        self._cache: dict[str, dict] = {}
        self.hits = self.misses = 0
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    d = json.loads(line)
                    self._cache[d["key"]] = d["out"]

    def key(self, question: str, evidence_texts: list[str]) -> str:
        return sha(self.spec, build_prompt(question, evidence_texts))

    def has(self, question: str, evidence_texts: list[str]) -> bool:
        return self.key(question, evidence_texts) in self._cache

    def generate(self, question: str, evidence_texts: list[str]) -> dict:
        k = self.key(question, evidence_texts)
        if k in self._cache:
            self.hits += 1
            return dict(self._cache[k])
        if not self.allow_compute:
            raise RuntimeError(f"generation cache miss for backend '{self.backend}' "
                               f"and allow_compute=False")
        if self._gen is None:
            self._gen = get_generator(self.backend, device=self.device)
        out = self._gen.generate(question, evidence_texts)
        self.misses += 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": k, "out": out}, ensure_ascii=False) + "\n")
        self._cache[k] = out
        return dict(out)
