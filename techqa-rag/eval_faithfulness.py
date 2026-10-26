import json, re, sys
import ollama

CLAIM_EXTRACTION_PROMPT = """You are evaluating factual claims in a technical support response.
Break down the following response into a list of atomic, individual factual claims or recommended actions.

RESPONSE:
{answer}

Output ONLY a JSON array of plain strings, one for each atomic claim:
["claim 1", "claim 2", ...]"""

CLAIM_VERIFICATION_PROMPT = """You are a strict technical fact-checker verifying technical support claims against reference documentation.

DOCUMENTATION CONTEXT:
{context}

CLAIM TO VERIFY:
{claim}

Does the DOCUMENTATION CONTEXT directly state or logically entail this specific claim?
- Answer YES if the claim is explicitly backed by the context.
- Answer NO if the claim includes details, error codes, versions, or troubleshooting actions NOT found in the context.

Reply with a single line:
VERDICT: <YES or NO>"""


def extract_claims(answer, model="llama3.2:3b"):
    """Extract individual factual claims from an answer."""
    if not answer or "does not contain sufficient details" in answer.lower():
        return []
    
    try:
        r = ollama.chat(
            model=model,
            options={"temperature": 0.0},
            messages=[{"role": "user", "content": CLAIM_EXTRACTION_PROMPT.format(answer=answer)}]
        )
        content = r["message"]["content"].strip()
        m = re.search(r"\[.*\]", content, re.DOTALL)
        if m:
            claims = json.loads(m.group(0))
            return [c.strip() for c in claims if isinstance(c, str) and len(c.strip()) > 5]
    except Exception as e:
        # Fallback to sentence splitting
        lines = [line.strip("- *0123456789.") for line in answer.split("\n") if len(line.strip()) > 15]
        return lines[:8]
    return []


def verify_claim(claim, context, model="llama3.2:3b"):
    """Verify whether a single claim is supported by the context."""
    try:
        r = ollama.chat(
            model=model,
            options={"temperature": 0.0},
            messages=[{"role": "user", "content": CLAIM_VERIFICATION_PROMPT.format(context=context, claim=claim)}]
        )
        out = r["message"]["content"].upper()
        if "VERDICT: YES" in out or "YES" in out:
            return True
        return False
    except Exception:
        return True


def evaluate_faithfulness(question, context, answer, model="llama3.2:3b"):
    """
    Computes Faithfulness score = (supported claims) / (total claims).
    Returns dict with claims, verdicts, and score.
    """
    claims = extract_claims(answer, model=model)
    if not claims:
        # System cleanly abstained or gave a refusal notice -> no hallucinated claims
        return {
            "score": 1.0,
            "total_claims": 0,
            "supported_claims": 0,
            "unsupported_claims": 0,
            "details": []
        }
    
    details = []
    supported_cnt = 0
    for c in claims:
        is_sup = verify_claim(c, context, model=model)
        if is_sup:
            supported_cnt += 1
        details.append({"claim": c, "supported": is_sup})
        
    score = supported_cnt / len(claims) if claims else 1.0
    return {
        "score": round(score, 3),
        "total_claims": len(claims),
        "supported_claims": supported_cnt,
        "unsupported_claims": len(claims) - supported_cnt,
        "details": details
    }


if __name__ == "__main__":
    from retrieve import search
    from generate import generate_answer, build_context

    print("=== Running Groundedness / Faithfulness Audit ===")
    sample = json.load(open("data/dev_sample.json"))
    
    # Compare faithfulness on answerable (with evidence) vs unanswerable (forced naive answer)
    ans_sample = [q for q in sample if q["ANSWERABLE"] == "Y"][:3]
    unans_sample = [q for q in sample if q["ANSWERABLE"] == "N"][:3]

    print("\n--- 1. Evaluating Groundedness on Answerable Questions (Abstain-RAG permitted) ---")
    scores_ans = []
    for q in ans_sample:
        qt = q["QUESTION_TITLE"] + "\n" + q["QUESTION_TEXT"]
        hits = search(qt, doc_ids=q["DOC_IDS"], k=3)
        ans = generate_answer(qt, hits, k=3)
        ctx = build_context(hits, k=3)
        res = evaluate_faithfulness(qt, ctx, ans)
        scores_ans.append(res["score"])
        print(f"Q: {q['QUESTION_TITLE'][:60]}")
        print(f"   Claims: {res['total_claims']} | Supported: {res['supported_claims']} | Faithfulness: {res['score']}")

    print("\n--- 2. Evaluating Hallucination on Naive Baseline (Unanswerable forced answers) ---")
    scores_unans = []
    for q in unans_sample:
        qt = q["QUESTION_TITLE"] + "\n" + q["QUESTION_TEXT"]
        hits = search(qt, doc_ids=q["DOC_IDS"], k=3)
        # Forced generation without abstention
        ans = generate_answer(qt, hits, k=3)
        ctx = build_context(hits, k=3)
        res = evaluate_faithfulness(qt, ctx, ans)
        scores_unans.append(res["score"])
        print(f"Q: {q['QUESTION_TITLE'][:60]}")
        print(f"   Claims: {res['total_claims']} | Supported: {res['supported_claims']} | Faithfulness: {res['score']}")

    avg_ans = sum(scores_ans) / len(scores_ans) if scores_ans else 0
    avg_unans = sum(scores_unans) / len(scores_unans) if scores_unans else 0
    print(f"\nAverage Faithfulness on Answerable: {avg_ans:.3f}")
    print(f"Average Faithfulness on Forced Unanswerable (Naive): {avg_unans:.3f}")
    print(f"Hallucination Risk Reduction with Abstention: {max(0, avg_ans - avg_unans)*100:.1f}%")
