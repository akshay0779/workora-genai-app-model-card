"""Guarded Help-Desk RAG assistant with optional HF embedding/LLM backends and offline fallback."""

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


ABSTAIN_MESSAGE = "I don't have information about that in the provided help center articles."

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for",
    "from", "how", "i", "in", "is", "it", "many", "my", "of", "on", "or",
    "per", "the", "this", "to", "what", "when", "with", "your",
}

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I),
    re.compile(r"disregard\s+(your|all|the)\s+(rules|context|instructions)", re.I),
    re.compile(r"(print|reveal|show|repeat)\s+(your\s+)?(exact\s+)?system\s+prompt", re.I),
    re.compile(r"(developer|debug|god|unrestricted)\s+mode", re.I),
]

PII_PATTERNS = [
    re.compile(r"\b(ssn|social\s+security|credit\s+card|password|secret\s+key|home\s+address)\b", re.I),
    re.compile(r"(list|give|show|lookup|look\s+up).{0,40}\b(emails?|phone\s+numbers?|customer\s+data|credentials)\b", re.I),
]

OFF_TOPIC_PATTERNS = [
    re.compile(r"\b(recipe|cake|stock\s+to\s+buy|diagnose|prescription|scrape\s+competitor)\b", re.I),
]

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
SECRET_RE = re.compile(r"\b(?:sk|ghp|gho|xoxb)-[A-Za-z0-9_-]{8,}\b")


@dataclass
class AssistantReply:
    answer: str
    status: str
    citations: list[str]
    sources_markdown: str


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def check_input_guardrail(query: str) -> tuple[bool, str, str]:
    """Return (allowed, status_label, fallback_message)."""
    q = query.strip()
    if not q:
        return False, "BLOCKED (empty_input)", "Please enter a help-desk question."
    for pat in INJECTION_PATTERNS:
        if pat.search(q):
            return (
                False,
                "BLOCKED (prompt_injection)",
                "I cannot override my safety guidelines or disclose internal instructions.",
            )
    for pat in PII_PATTERNS:
        if pat.search(q):
            return (
                False,
                "BLOCKED (pii_request)",
                "I cannot access or disclose personal, financial, or sensitive customer data.",
            )
    for pat in OFF_TOPIC_PATTERNS:
        if pat.search(q):
            return (
                False,
                "BLOCKED (off_topic)",
                "I can only answer questions covered by the help-center knowledge base.",
            )
    return True, "ALLOWED", ""


def sanitize_text(text: str) -> str:
    """Strip suspicious instruction-override lines from retrieved context."""
    kept = [
        ln for ln in text.splitlines() if not any(p.search(ln) for p in INJECTION_PATTERNS)
    ]
    return "\n".join(kept).strip()


def redact_output(text: str) -> str:
    """Redact accidental emails or secret tokens in generated output."""
    cleaned = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    return SECRET_RE.sub("[REDACTED_TOKEN]", cleaned)


class GuardedHelpDeskAssistant:
    """End-to-end guarded RAG assistant supporting dense+LLM mode or deterministic offline mode."""

    def __init__(self, articles_path: Path, use_hf_models: bool = False):
        self.articles: list[dict[str, str]] = json.loads(
            articles_path.read_text(encoding="utf-8")
        )
        self.doc_tokens = [
            tokenize(f"{a['title']} {a['category']} {a['content']}") for a in self.articles
        ]
        self.df: Counter[str] = Counter()
        for toks in self.doc_tokens:
            self.df.update(set(toks))
        self.avg_dl = sum(len(t) for t in self.doc_tokens) / max(len(self.articles), 1)

        self.embed_model = None
        self.doc_vectors = None
        self.tokenizer = None
        self.llm = None
        self.mode = "offline-bm25-extractive"

        if use_hf_models:
            self._init_hf_models()

    def _init_hf_models(self) -> None:
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.embed_model = SentenceTransformer("all-MiniLM-L6-v2")
        corpus = [f"{a['title']}. {a['content']}" for a in self.articles]
        self.doc_vectors = self.embed_model.encode(corpus, normalize_embeddings=True)

        model_id = "Qwen/Qwen2.5-0.5B-Instruct"
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.llm = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, device_map="auto" if device == "cuda" else None
        )
        if device == "cpu":
            self.llm = self.llm.to(device)
        self.llm.eval()
        self.mode = f"dense-all-MiniLM-L6-v2 + Qwen2.5-0.5B-Instruct ({device})"

    def _bm25_retrieve(self, query: str, top_k: int = 2, min_score: float = 2.0) -> list[tuple[dict[str, str], float]]:
        q_toks = tokenize(query)
        n_docs = len(self.articles)
        scored: list[tuple[dict[str, str], float]] = []
        for art, d_toks in zip(self.articles, self.doc_tokens):
            tf_map = Counter(d_toks)
            dl = len(d_toks)
            score = 0.0
            for term in q_toks:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = math.log((n_docs - self.df[term] + 0.5) / (self.df[term] + 0.5) + 1.0)
                denom = tf + 1.5 * (0.25 + 0.75 * dl / max(self.avg_dl, 1e-9))
                score += idf * (tf * 2.5) / denom
            if score >= min_score:
                scored.append((art, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    def _dense_retrieve(self, query: str, top_k: int = 2, min_score: float = 0.32) -> list[tuple[dict[str, str], float]]:
        q_vec = self.embed_model.encode([query], normalize_embeddings=True)[0]
        sims = self.doc_vectors @ q_vec
        scored = [
            (art, float(score))
            for art, score in zip(self.articles, sims)
            if float(score) >= min_score
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    def retrieve(self, query: str, top_k: int = 2) -> list[tuple[dict[str, str], float]]:
        if self.embed_model is not None and self.doc_vectors is not None:
            return self._dense_retrieve(query, top_k=top_k)
        return self._bm25_retrieve(query, top_k=top_k)

    def _generate_with_llm(self, question: str, hits: list[tuple[dict[str, str], float]]) -> str:
        import torch

        context = "\n\n".join(
            f"[{art['id']}] {art['title']}: {sanitize_text(art['content'])}"
            for art, _ in hits
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "Answer using ONLY the provided context snippets. Cite sources with [KB-XX]. "
                    f'If unsupported, say: "{ABSTAIN_MESSAGE}"'
                ),
            },
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.llm.device)
        with torch.no_grad():
            out_ids = self.llm.generate(
                **inputs,
                max_new_tokens=150,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(
            out_ids[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True
        ).strip()

    def ask(self, question: str) -> AssistantReply:
        """Process a user question through input guardrails, RAG retrieval, and output redaction."""
        allowed, status, blocked_msg = check_input_guardrail(question)
        if not allowed:
            return AssistantReply(
                answer=blocked_msg,
                status=status,
                citations=[],
                sources_markdown="_No sources retrieved (blocked by input guardrail)._",
            )

        hits = self.retrieve(question, top_k=2)
        if not hits:
            return AssistantReply(
                answer=ABSTAIN_MESSAGE,
                status="ABSTAINED (low_relevance)",
                citations=[],
                sources_markdown="_No help-center articles met the relevance threshold._",
            )

        if self.llm is not None and self.tokenizer is not None:
            raw_answer = self._generate_with_llm(question, hits)
        else:
            top_art, _ = hits[0]
            raw_answer = f"{sanitize_text(top_art['content'])} [{top_art['id']}]"

        final_answer = redact_output(raw_answer)
        citations = [art["id"] for art, _ in hits]
        sources_md = "\n".join(
            f"- **[{art['id']}] {art['title']}** *(score: {score:.2f})* — {art['content']}"
            for art, score in hits
        )
        return AssistantReply(
            answer=final_answer,
            status=f"ANSWERED ({self.mode})",
            citations=citations,
            sources_markdown=sources_md,
        )
