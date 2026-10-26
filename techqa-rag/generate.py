import json, sys
import ollama
from retrieve import search

SYSTEM_PROMPT = """You are an enterprise technical support specialist.
Answer the user's question using ONLY the factual information present in the CONTEXT provided below.

FORMATTING REQUIREMENTS (CRITICAL):
- Never output large dense walls of text or long unbroken paragraphs.
- Present your explanation strictly in concise, structured bullet points under clear headings.
- Format your response exactly like this:

### 🔍 Cause & Diagnostic Summary
- **Trigger**: [1 short bullet stating the condition or operation that triggered the issue] (Cite: [DOC_ID])
- **Root Cause**: [1 short bullet with the technical reason, failing component, or error code] (Cite: [DOC_ID])

### 🛠️ Recommended Resolution Steps
1. **[Step 1 Action]**: [Specific actionable instruction] (Cite: [DOC_ID])
2. **[Step 2 Action]**: [Next step, command, or parameter setting] (Cite: [DOC_ID])
3. **[Step 3 Action]**: [Verification or workaround] (Cite: [DOC_ID])

### 📌 Technote References
- **[DOC_ID]**: [Document title or key topic]

RULES:
1. Every single point must be directly supported by the context. Do not invent or extrapolate steps.
2. If the context does not specify a verified solution, state:
   - "The retrieved documentation does not provide an explicit resolution for this error condition."
3. Keep each bullet point brief and readable (maximum 1-2 lines per point)."""

USER_TEMPLATE = """CONTEXT:
{ctx}

QUESTION:
{q}

TECHNICAL SUPPORT RESOLUTION:"""


def build_context(hits, k=3, max_chars_per_chunk=1200):
    ctx_blocks = []
    for h in hits[:k]:
        block = f"[DOCUMENT ID: {h['doc_id']} | Title: {h['title'][:80]}]\n{h['text'][:max_chars_per_chunk]}"
        ctx_blocks.append(block)
    return "\n\n---\n\n".join(ctx_blocks)


def generate_answer(question, hits, k=3, model="llama3.2:3b", stream=False):
    """
    Generate a grounded technical support response from retrieved context chunks.
    """
    ctx = build_context(hits, k=k)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(ctx=ctx, q=question[:1500])}
    ]
    
    if stream:
        return ollama.chat(model=model, messages=messages, stream=True,
                           options={"temperature": 0.2})
    
    response = ollama.chat(model=model, messages=messages, stream=False,
                           options={"temperature": 0.2})
    return response["message"]["content"].strip()


if __name__ == "__main__":
    sample = json.load(open("data/dev_sample.json"))
    ans = [q for q in sample if q["ANSWERABLE"] == "Y"]
    if not ans:
        print("No answerable questions in sample.")
        sys.exit(0)
        
    test_q = ans[0]
    qtext = test_q["QUESTION_TITLE"] + "\n" + test_q["QUESTION_TEXT"]
    print("Testing generate_answer on sample question:")
    print(f"QID: {test_q['QUESTION_ID']}")
    print(f"Title: {test_q['QUESTION_TITLE']}\n")
    
    hits = search(qtext, doc_ids=test_q["DOC_IDS"], k=3)
    print("Retrieved top chunks:")
    for h in hits:
        print(f" - [{h['doc_id']}] {h['title'][:60]} (sim: {h['sim']:.3f})")
    print("\nGenerating grounded answer via Ollama...\n")
    try:
        answer = generate_answer(qtext, hits, k=3)
        print("=== GENERATED ANSWER ===")
        print(answer)
    except Exception as e:
        print(f"Error calling Ollama: {e}")
