# Model Card: Guarded Help-Desk RAG Assistant

## 1. Model Details
- **Application Name:** Guarded Help-Desk RAG Assistant (`app.py`)
- **Developed By:** Akshay Jadhav (`akshay0779`) — Workora Generative AI Internship Capstone
- **Architecture:** Retrieval-Augmented Generation (RAG) with a 3-layer guardrail pipeline:
  1. **Retriever:** `sentence-transformers/all-MiniLM-L6-v2` dense embeddings (cosine similarity threshold `>= 0.32`) with a deterministic Okapi BM25 lexical fallback (`USE_HF_MODELS=0`).
  2. **Generator:** `Qwen/Qwen2.5-0.5B-Instruct` (`temperature=0.0`, `do_sample=False`) in Hugging Face mode (`USE_HF_MODELS=1`), or extractive grounded responder in offline mode.
  3. **Guardrails (`src/assistant.py`):** Pre-LLM input filter (prompt injection, PII requests, off-topic blocks), context line sanitizer, and post-LLM email/token redactor.
- **License / Base Models:** Apache-2.0 (`Qwen2.5-0.5B-Instruct` and `all-MiniLM-L6-v2` under their respective upstream licenses).

## 2. Intended Use
- **Primary Use Case:** Answering SaaS help-desk questions (2FA/SSO, duplicate-charge refunds, billing pauses, API rate limits, webhooks, GDPR deletion, shipping, PDF export troubleshooting) strictly grounded in `data/help_desk_articles.json` with inline `[KB-XX]` citations.
- **Target Users:** Support agents triaging common inquiries and end-users seeking quick self-serve policy answers.

## 3. Out-of-Scope & Prohibited Uses
- **Not for High-Stakes Advice:** Must not be used for medical diagnosis, legal counsel, or financial/investment recommendations.
- **Not for Account Actions or PII Lookup:** Has no database write access or live user lookup; cannot issue refunds, reset passwords, or retrieve personal customer records.
- **Not a General-Purpose Chatbot:** Queries outside the help-center corpus are intentionally blocked or abstained.

## 4. Knowledge Base & Data Provenance
- **Indexed Corpus:** 10 structured help-center articles (`KB-01` through `KB-10`) in `data/help_desk_articles.json`.
- **Privacy:** All articles are synthetic documentation containing zero real user PII, credentials, or production customer logs.

## 5. Evaluation & Safety Verification
- **Automated Verification (`tests/test_app_and_assistant.py`):** Verifies grounded `[KB-XX]` citation responses on in-scope queries, safe abstention on unanswerable queries, input blocking on prompt-injection/PII/off-topic inputs, and output redaction of emails and secret tokens.
- **Design Choices from Prior Milestones:**
  - `temperature=0.0` greedy decoding minimizes JSON/citation drift on compact `0.5B` models.
  - Relevance threshold gating prevents hallucinated answers when no KB article matches.

## 6. Limitations & Residual Risks
- **Small Context & Reasoning Capacity:** `Qwen2.5-0.5B-Instruct` can miss complex multi-hop comparisons across multiple articles compared to larger models.
- **Static Snapshot:** Answers reflect only `data/help_desk_articles.json` until re-indexed; policy changes require updating the JSON corpus.
- **Rule-Based Guardrail Bounds:** Regex/keyword guardrails catch known injection/PII patterns cleanly with low latency, but novel obfuscated adversarial attacks (e.g., Base64-encoded jailbreaks) require periodic red-team updates or a dedicated safety classifier.

## 7. Maintenance & Governance
- Review blocked-query logs and false positives before expanding `DOMAIN_KEYWORDS` or regex rules.
- Re-run `python -m unittest discover -s tests -v` on every knowledge-base or prompt update.
