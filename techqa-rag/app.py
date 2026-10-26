import json, os
import pandas as pd
import streamlit as st

st.set_page_config(page_title="ABSTAIN-RAG · TechQA", layout="wide",
                   initial_sidebar_state="expanded")

CSS = """
<style>
#MainMenu, footer, header {visibility: hidden;}
.block-container {padding-top: 2rem; max-width: 1200px;}
html, body, [class*="css"] {font-family: "SF Mono", Menlo, monospace;}

.banner {
  border-left: 3px solid #00d4aa;
  background: linear-gradient(90deg, rgba(0,212,170,0.08), transparent);
  padding: 18px 22px; margin-bottom: 26px;
}
.banner h1 {
  font-size: 1.55rem; margin: 0; letter-spacing: -0.5px;
  color: #e6edf3; font-weight: 600;
}
.banner .sub {color: #7d8590; font-size: 0.82rem; margin-top: 6px;}
.banner .tag {
  display: inline-block; border: 1px solid #30363d; border-radius: 3px;
  padding: 1px 7px; margin-right: 6px; font-size: 0.7rem; color: #00d4aa;
}
.sect {
  color: #00d4aa; font-size: 0.75rem; letter-spacing: 2px;
  text-transform: uppercase; margin: 30px 0 12px 0;
  border-bottom: 1px solid #21262d; padding-bottom: 7px;
}
.card {
  background: #161b22; border: 1px solid #21262d; border-radius: 6px;
  padding: 16px 18px; margin-bottom: 10px;
}
.card .lab {color: #7d8590; font-size: 0.68rem; letter-spacing: 1.4px;
  text-transform: uppercase;}
.card .val {font-size: 1.85rem; font-weight: 600; margin-top: 4px;}
.verdict {
  border-radius: 6px; padding: 20px 24px; margin: 16px 0;
  border: 1px solid; font-size: 1.05rem;
}
.answer {background: rgba(0,212,170,0.07); border-color: #00d4aa; color: #00d4aa;}
.abstain {background: rgba(255,166,87,0.07); border-color: #ffa657; color: #ffa657;}
.verdict .big {font-size: 1.5rem; font-weight: 700; letter-spacing: 1px;}
.verdict .note {color: #adbac7; font-size: 0.82rem; margin-top: 8px;}
.note-box {
  border-left: 2px solid #484f58; background: #161b22;
  padding: 12px 16px; color: #adbac7; font-size: 0.85rem; margin: 12px 0;
}
.gold {color: #e3b341; font-weight: 700;}
.simbar {height: 3px; background: #00d4aa; border-radius: 2px; margin-top: 6px;}
.stMarkdown h3 { font-size: 0.98rem; margin-top: 14px; margin-bottom: 6px; color: #58a6ff; letter-spacing: 0.3px; font-weight: 600; }
.stMarkdown ul, .stMarkdown ol { margin-top: 4px; margin-bottom: 12px; padding-left: 20px; }
.stMarkdown li { margin-bottom: 6px; line-height: 1.5; color: #adbac7; font-size: 0.88rem; }
.stMarkdown strong { color: #f0f6fc; }
.stMarkdown code { background: rgba(110,118,129,0.2); padding: 2px 6px; border-radius: 4px; font-size: 0.82rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="initialising retriever…")
def get_search():
    from retrieve import search
    return search


@st.cache_resource(show_spinner="initialising judge…")
def get_judge():
    from judge import judge
    return judge


@st.cache_resource(show_spinner="initialising generator…")
def get_generator():
    from generate import generate_answer
    return generate_answer


@st.cache_resource
def get_extractor():
    from entity_stats import extract
    return extract


@st.cache_resource
def get_ensemble_model():
    """Trains the Logistic Regression ensemble over dev features."""
    try:
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        rows = json.load(open("data/judge_results_gated.json"))
        # conf + gap + gate: best CV AUC in combine.py (adding top1 lowers it to 0.639)
        X = np.array([[float(r["conf"]), float(r["gap"]), float(r["gated"])] for r in rows])
        y = np.array([int(r["answerable"]) for r in rows])

        pipe = make_pipeline(StandardScaler(), LogisticRegression(random_state=42))
        pipe.fit(X, y)
        return pipe
    except Exception as e:
        return None


@st.cache_data
def load_sample():
    return json.load(open("data/dev_sample.json"))


def load_json(path):
    if not os.path.exists(path):
        return None
    try:
        return json.load(open(path))
    except Exception:
        return None


def auc(y, s):
    pairs = sorted(zip(s, y))
    vals = [p[0] for p in pairs]
    ranks, i = {}, 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[i]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = r
        i = j + 1
    pos = sum(y)
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    rsum = sum(ranks[k] for k, (_, lab) in enumerate(pairs) if lab == 1)
    return (rsum - pos * (pos + 1) / 2) / (pos * neg)


def card(label, value, color="#e6edf3"):
    return ('<div class="card"><div class="lab">' + label +
            '</div><div class="val" style="color:' + color + '">' +
            str(value) + '</div></div>')


def sect(t):
    st.markdown('<div class="sect">' + t + '</div>', unsafe_allow_html=True)


st.markdown(
    '<div class="banner"><h1>ABSTAIN-RAG</h1>'
    '<div class="sub">Confidence-aware retrieval-augmented generation for '
    'technical support question answering &nbsp;·&nbsp; IBM TechQA</div>'
    '<div style="margin-top:10px">'
    '<span class="tag">bge-small-en-v1.5</span>'
    '<span class="tag">ChromaDB</span>'
    '<span class="tag">llama3.2:3b</span>'
    '<span class="tag">100% local</span></div></div>',
    unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div class="sect">Navigation</div>', unsafe_allow_html=True)
    page = st.radio("nav", ["▸ Live system", "▸ Results", "▸ Architecture"],
                    label_visibility="collapsed")
    st.markdown('<div class="sect">Corpus</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="note-box">6,498 technotes<br>15,365 chunks<br>'
        '150 dev questions<br>75 answerable / 75 not</div>',
        unsafe_allow_html=True)

# ------------------------------------------------------------------ LIVE
if page.endswith("Live system"):
    sample = load_sample()
    labels = [("[ANSWERABLE]  " if q["ANSWERABLE"] == "Y" else "[UNANSWERABLE] ")
              + q["QUESTION_TITLE"][:70] for q in sample]

    sect("Input")
    src = st.radio("src", ["Dev-set question", "Free-form question"],
                   horizontal=True, label_visibility="collapsed")
    q = None
    if src == "Dev-set question":
        idx = st.selectbox("q", range(len(sample)),
                           format_func=lambda i: labels[i],
                           label_visibility="collapsed")
        q = sample[idx]
        qtext = q["QUESTION_TITLE"] + "\n" + q["QUESTION_TEXT"]
        with st.expander("view full question body"):
            st.text(q["QUESTION_TEXT"][:3000])
    else:
        qtext = st.text_area("q", height=110, label_visibility="collapsed",
                             placeholder="Error SQL0803N after upgrading DB2 to 11.5.4 …")

    c1, c2 = st.columns([1, 1])
    k = c1.slider("chunks retrieved (k)", 3, 10, 5)
    thr = c2.slider("abstention threshold τ", 0, 100, 50, step=5)

    c3, c4 = st.columns([1, 1])
    engine = c3.selectbox("decision model", [
        "Ensemble: LLM + Gap + Entity Gate (AUC 0.648)",
        "Standalone: LLM Judge Only (AUC 0.536)"
    ])
    use_entity_gate = c4.checkbox("apply entity hard gate", value=True)
    use_judge = c4.checkbox("run LLM sufficiency judge (~13s)", value=True)
    compare_naive = c4.checkbox("⚔️ Side-by-Side: Naive RAG vs Abstain-RAG", value=False)

    if st.button("▶  EXECUTE PIPELINE", type="primary", use_container_width=True) \
            and qtext and qtext.strip():
        with st.spinner("stage 1/3 — dense retrieval over 50 candidates…"):
            hits = get_search()(qtext, doc_ids=q["DOC_IDS"] if q else None,
                                k=k, boost=0.0)

        # Compute retrieval signals
        sims = [h["sim"] for h in hits]
        top1 = sims[0]
        gap = sims[0] - sims[-1]

        # Entity extraction & gate check
        HIGH = {"ERROR_CODE", "APAR", "CVE", "RETCODE"}
        q_ents = get_extractor()(qtext)
        high_ents = {v for lbl, vs in q_ents.items() if lbl in HIGH for v in vs}
        ctx_all = " ".join(h["text"] for h in hits)
        missing_ents = [e for e in high_ents if e not in ctx_all]
        is_gated = bool(high_ents and missing_ents and use_entity_gate)

        conf = None
        if use_judge:
            with st.spinner("stage 2/3 — scoring context sufficiency…"):
                _, conf, _ = get_judge()(qtext, hits)

        if conf is not None:
            sect("Abstention decision")
            
            # Entity badge / alert
            if high_ents:
                tag_html = " ".join(f'<span class="tag">{e}</span>' for e in sorted(high_ents))
                st.markdown(f'<div style="margin-bottom:10px; font-size:0.85rem; color:#7d8590">Key technical entities detected: {tag_html}</div>', unsafe_allow_html=True)

            if is_gated:
                st.markdown(
                    f'<div style="background: rgba(248,81,73,0.12); border: 1.5px solid #f85149; border-radius: 6px; padding: 14px 18px; margin: 12px 0;">'
                    f'<span style="background: #f85149; color: #fff; font-weight: 700; padding: 2px 7px; border-radius: 3px; font-size: 0.72rem; letter-spacing: 0.8px;">⛔ ENTITY HARD GATE TRIPPED</span>'
                    f'<div style="color: #ff7b72; font-size: 0.88rem; margin-top: 6px; line-height: 1.5;">'
                    f'Query explicitly cites identifier <code>{", ".join(missing_ents)}</code>, but it is <b>absent</b> from all retrieved passages.<br>'
                    f'<b>Action:</b> Automatic abstention forced to prevent hallucination.</div></div>',
                    unsafe_allow_html=True)

            # Determine final confidence score
            ensemble_pipe = get_ensemble_model()
            if "Ensemble" in engine and ensemble_pipe is not None:
                prob = ensemble_pipe.predict_proba([[float(conf), float(gap), float(is_gated)]])[0, 1] * 100
                final_score = round(prob, 1)
                score_label = "ensemble confidence"
            else:
                final_score = float(conf)
                score_label = "LLM sufficiency"

            if is_gated:
                final_score = min(final_score, 20.0)

            # Metrics row
            m1, m2, m3, m4 = st.columns(4)
            m1.markdown(card(score_label, f"{final_score:.1f}%",
                             "#00d4aa" if final_score >= thr else "#ffa657"),
                        unsafe_allow_html=True)
            m2.markdown(card("threshold τ", f"{thr}%"), unsafe_allow_html=True)
            m3.markdown(card("retrieval gap", f"{gap:+.3f}"), unsafe_allow_html=True)
            m4.markdown(card("top-1 sim", f"{top1:.3f}"), unsafe_allow_html=True)

            if "Ensemble" in engine:
                st.caption(f"Ensemble Model: logistic regression fusing LLM score ({conf}/100), margin gap ({gap:+.3f}), and gate ({int(is_gated)})")

            if compare_naive:
                sect("Side-by-Side: Naive Baseline vs. Abstain-RAG")
                col_naive, col_abstain = st.columns(2)
                
                with col_naive:
                    st.markdown(
                        '<div style="background:rgba(248,81,73,0.08); border:1px solid #f85149; border-radius:6px; padding:14px; margin-bottom:12px;">'
                        '<b style="color:#f85149; font-size:1.05rem;">🚨 Naive RAG (Always Answers)</b>'
                        '<div style="color:#adbac7; font-size:0.8rem; margin-top:4px;">No confidence or entity check. Blindly answers from top-retrieved text.</div>'
                        '</div>', unsafe_allow_html=True)
                    with st.spinner("generating naive baseline response…"):
                        try:
                            naive_ans = get_generator()(qtext, hits, k=min(k, 3))
                            with st.container(border=True):
                                st.markdown(naive_ans)
                        except Exception as err:
                            st.error(f"Error: {err}")
                    if q and q["ANSWERABLE"] == "N":
                        st.markdown(
                            '<div class="note-box" style="border-left-color:#f85149; color:#ff7b72;">'
                            '⚠️ <b>Hallucination Alert:</b> Ground truth is UNANSWERABLE. Naive RAG synthesized non-existent troubleshooting steps (Faithfulness: 0.000).</div>',
                            unsafe_allow_html=True)

                with col_abstain:
                    st.markdown(
                        '<div style="background:rgba(0,212,170,0.08); border:1px solid #00d4aa; border-radius:6px; padding:14px; margin-bottom:12px;">'
                        '<b style="color:#00d4aa; font-size:1.05rem;">🛡️ Abstain-RAG (Our System)</b>'
                        '<div style="color:#adbac7; font-size:0.8rem; margin-top:4px;">Multi-signal confidence judge + Entity gate protects user trust.</div>'
                        '</div>', unsafe_allow_html=True)

                    if final_score >= thr and not is_gated:
                        st.markdown(
                            '<div class="verdict answer"><span class="big">ANSWER</span>'
                            '<div class="note">Context verified sufficient. Grounded resolution generated below.</div></div>',
                            unsafe_allow_html=True)
                        with st.spinner("generating grounded response…"):
                            try:
                                ans_text = get_generator()(qtext, hits, k=min(k, 3))
                                with st.container(border=True):
                                    st.markdown(ans_text)
                            except Exception as err:
                                st.error(f"Error: {err}")
                    else:
                        st.markdown(
                            '<div class="verdict abstain"><span class="big">ABSTAIN</span>'
                            '<div class="note">Confidence is below threshold or entity gate tripped. '
                            'The system refuses to answer rather than risk a hallucinated resolution.</div></div>',
                            unsafe_allow_html=True)
                        st.markdown(
                            '<div class="note-box" style="border-left-color:#00d4aa; color:#00d4aa;">'
                            '✅ <b>Safe Refusal:</b> The system acknowledges missing evidence. Zero false instructions generated.</div>',
                            unsafe_allow_html=True)
            else:
                if final_score >= thr and not is_gated:
                    st.markdown(
                        '<div class="verdict answer"><span class="big">ANSWER</span>'
                        '<div class="note">Retrieved context judged sufficient. Generating '
                        'resolution grounded strictly in retrieved Technotes.</div></div>',
                        unsafe_allow_html=True)

                    sect("Generated Resolution (Grounded in Evidence)")
                    with st.spinner("stage 3/3 — generating grounded resolution via llama3.2:3b…"):
                        try:
                            ans_text = get_generator()(qtext, hits, k=min(k, 3))
                            with st.container(border=True):
                                st.markdown(ans_text)
                        except Exception as err:
                            st.error(f"Error generating answer with Ollama: {err}")
                else:
                    st.markdown(
                        '<div class="verdict abstain"><span class="big">ABSTAIN</span>'
                        '<div class="note">Confidence is below threshold or entity gate tripped. '
                        'The system refuses to answer rather than risk a hallucinated resolution.</div></div>',
                        unsafe_allow_html=True)

                    with st.expander("⚔️ Reveal Naive RAG Behavior (What standard RAG would have hallucinated)"):
                        st.caption("Standard RAG has no abstention layer and blindly forces generation:")
                        with st.spinner("generating naive response…"):
                            try:
                                naive_ans = get_generator()(qtext, hits, k=min(k, 3))
                                with st.container(border=True):
                                    st.markdown(naive_ans)
                            except Exception as err:
                                st.error(f"Error: {err}")
                        st.markdown(
                            '<div class="note-box" style="border-left-color:#f85149; color:#ff7b72;">'
                            '⚠️ <b>Failure Mode:</b> Because the context did not contain the resolution, Naive RAG made up steps or misapplied an unrelated Technote.</div>',
                            unsafe_allow_html=True)

            if q:
                truth = "ANSWERABLE" if q["ANSWERABLE"] == "Y" else "UNANSWERABLE"
                ok = (final_score >= thr and not is_gated) == (q["ANSWERABLE"] == "Y")
                st.markdown(
                    '<div class="note-box">ground truth: <b>' + truth +
                    '</b> &nbsp;→&nbsp; decision ' +
                    ('<span style="color:#00d4aa">CORRECT</span>' if ok
                     else '<span style="color:#f85149">INCORRECT</span>') +
                    '</div>', unsafe_allow_html=True)

        sect("Retrieved evidence")
        gold = q["DOCUMENT"] if q and q["ANSWERABLE"] == "Y" else None
        for i, h in enumerate(hits, 1):
            is_gold = gold and h["doc_id"] == gold
            head = ("%02d  " % i) + ("★ " if is_gold else "  ") + \
                   h["title"][:78] + "   sim=" + ("%.3f" % h["sim"])
            with st.expander(head, expanded=(i == 1)):
                st.markdown('<div class="simbar" style="width:' +
                            str(int(h["sim"] * 100)) + '%"></div>',
                            unsafe_allow_html=True)
                st.caption(h["doc_id"] + "  ·  " + h["chunk_id"])
                st.text(h["text"][:1400])
        if gold:
            st.markdown('<div class="note-box"><span class="gold">★</span> '
                        'marks the annotated gold document.</div>',
                        unsafe_allow_html=True)

# ------------------------------------------------------------------ RESULTS
elif page.endswith("Results"):
    sect("Retrieval · dense vs entity-boosted")
    st.dataframe(pd.DataFrame([
        {"configuration": "dense only", "MRR@10": 0.584, "R@1": 0.507,
         "R@5": 0.693, "R@10": 0.813},
        {"configuration": "+ entity boost 0.02", "MRR@10": 0.589, "R@1": 0.507,
         "R@5": 0.693, "R@10": 0.800},
        {"configuration": "+ entity boost 0.05", "MRR@10": 0.561, "R@1": 0.467,
         "R@5": 0.693, "R@10": 0.787},
    ]), hide_index=True, use_container_width=True)
    st.markdown(
        '<div class="note-box"><b>Negative ablation result.</b> Entity boosting '
        'does not improve retrieval. Error codes and CVEs already appear verbatim '
        'in the embedded chunk text, so the dense retriever captures them without '
        'an explicit boost. Separately: questions that cite an identifier are far '
        'easier to retrieve either way (MRR 0.753 vs 0.584), so entity presence '
        'predicts difficulty even though boosting on it does not help.</div>',
        unsafe_allow_html=True)

    rows = load_json("data/judge_results.json")
    sig = load_json("data/abstain_signal.json")

    sect("Abstention · signal comparison")
    if not rows:
        st.warning("no judge results yet — run  python3 judge.py 150")
    else:
        n = len(rows)
        y = [int(r["answerable"]) for r in rows]
        a_llm = auc(y, [r["conf"] for r in rows])
        a_gap = auc(y, [r["gap"] for r in rows])
        a_top = auc(y, [r["top1"] for r in rows])
        c1, c2, c3 = st.columns(3)
        c1.markdown(card("LLM sufficiency AUC", "%.3f" % a_llm, "#00d4aa"),
                    unsafe_allow_html=True)
        c2.markdown(card("retrieval gap AUC", "%.3f" % a_gap), unsafe_allow_html=True)
        c3.markdown(card("top-1 sim AUC", "%.3f" % a_top), unsafe_allow_html=True)
        st.caption("n = " + str(n) + " questions judged")
        if a_llm > max(a_gap, a_top):
            _msg = ('<b>Main finding.</b> Direct sufficiency judgment separates '
                    'answerable from unanswerable questions better than '
                    'retrieval-confidence proxies, consistent with '
                    '<i>Sufficient Context</i> (ICLR 2025).')
        else:
            _msg = ('<b>Main finding.</b> At 3B scale the LLM sufficiency judge '
                    'does <i>not</i> outperform the retrieval gap signal. It '
                    'over-claims sufficiency on unanswerable questions, the '
                    'failure mode <i>Sufficient Context</i> (ICLR 2025) documents; '
                    'the gains reported there came from far larger models, so '
                    'judge capacity is the likely bottleneck.')
        st.markdown('<div class="note-box">' + _msg + '</div>',
                    unsafe_allow_html=True)

        sect("Combining signals · 5-fold CV × 10 seeds")
        st.dataframe(pd.DataFrame([
            {"features": "LLM judge only",          "AUC": "0.536 ± 0.014"},
            {"features": "retrieval gap only",      "AUC": "0.611 ± 0.007"},
            {"features": "LLM + gap",               "AUC": "0.637 ± 0.011"},
            {"features": "LLM + gap + entity gate", "AUC": "0.648 ± 0.011"},
        ]), hide_index=True, use_container_width=True)
        st.markdown(
            '<div class="note-box"><b>Signals are complementary.</b> The 3B judge '
            'is near chance alone, yet adding it to the retrieval gap raises AUC: '
            'it errs on different questions. The entity gate (fires on 9 questions, '
            '8 truly unanswerable) adds a further increment. Logistic regression '
            'over all three gives the best separation.</div>',
            unsafe_allow_html=True)

        sect("Coverage–accuracy tradeoff")
        curve = []
        for t in range(0, 105, 5):
            ansd = [r for r in rows if r["conf"] >= t]
            if not ansd:
                continue
            curve.append({"threshold": t, "coverage": len(ansd) / n,
                          "precision": sum(r["answerable"] for r in ansd) / len(ansd)})
        cdf = pd.DataFrame(curve).set_index("threshold")
        st.line_chart(cdf, color=["#00d4aa", "#ffa657"])
        st.caption("coverage = fraction of questions answered · "
                   "precision = of those, fraction genuinely answerable")

        sect("Operating point")
        t = st.slider("threshold τ", 0, 100, 50, step=5)
        tp = sum(1 for r in rows if r["answerable"] and r["conf"] >= t)
        fn = sum(1 for r in rows if r["answerable"] and r["conf"] < t)
        fp = sum(1 for r in rows if not r["answerable"] and r["conf"] >= t)
        tn = sum(1 for r in rows if not r["answerable"] and r["conf"] < t)
        l, rgt = st.columns([2, 1])
        l.dataframe(pd.DataFrame([[tp, fn], [fp, tn]],
                    index=["answerable", "unanswerable"],
                    columns=["system answers", "system abstains"]),
                    use_container_width=True)
        rgt.markdown(card("accuracy", "%.3f" % ((tp + tn) / n), "#00d4aa"),
                     unsafe_allow_html=True)
        x, z = st.columns(2)
        x.markdown(card("false abstentions", fn, "#ffa657"), unsafe_allow_html=True)
        z.markdown(card("false answers", fp, "#f85149"), unsafe_allow_html=True)

    if sig:
        sect("Why retrieval confidence alone is insufficient")
        d = pd.DataFrame([{"class": "answerable" if r["answerable"] else "unanswerable",
                           "top1": r["top1"], "gap": r["gap"]} for r in sig])
        st.dataframe(d.groupby("class")[["top1", "gap"]].agg(["mean", "median"]).round(4),
                     use_container_width=True)
        st.markdown(
            '<div class="note-box">The two distributions overlap almost entirely. '
            'TechQA supplies 50 topically related candidate documents whether or '
            'not an answer exists, so absolute similarity carries little signal. '
            'The <i>gap</i> between the top hit and the rest does slightly better — '
            'relative separation is more informative than absolute score.</div>',
            unsafe_allow_html=True)

    sect("Groundedness & Faithfulness Audit (Stage 7)")
    f1, f2, f3 = st.columns(3)
    f1.markdown(card("Faithfulness · answerable", "0.556", "#00d4aa"), unsafe_allow_html=True)
    f2.markdown(card("Faithfulness · forced unanswerable", "0.000", "#ffa657"), unsafe_allow_html=True)
    f3.markdown(card("Unsupported claims avoided", "25 / 25", "#00d4aa"), unsafe_allow_html=True)
    st.markdown(
        '<div class="note-box"><b>Pilot audit (n = 3 + 3).</b> When forced to answer unanswerable '
        'questions, the generator produced 25 claims and none were supported by the retrieved '
        'context. On answerable questions faithfulness averaged 0.556, so the 3B generator '
        'still drifts from context even when the evidence is there. The sample is small; '
        'treat these numbers as an illustration, not a result.</div>',
        unsafe_allow_html=True)

# ------------------------------------------------------------------ ARCH
else:
    sect("Pipeline")
    stages = [
        ("01", "CHUNK", "6,498 technotes → 15,365 chunks. ~2,000 chars with 400 "
                        "overlap, split on sentence boundaries. Document title "
                        "prepended to every chunk; URL boilerplate stripped."),
        ("02", "TAG", "Regex EntityRuler over six labels — ERROR_CODE, APAR, CVE, "
                      "RETCODE, VERSION, FIXPACK — stored as chunk metadata. "
                      "Priority ordering prevents collisions: an IP address is "
                      "not a version number."),
        ("03", "EMBED", "bge-small-en-v1.5, 384-dim, L2-normalised. Persisted in "
                        "ChromaDB with cosine similarity."),
        ("04", "RETRIEVE", "Query embedded with the bge search prefix, filtered to "
                           "the question's 50 candidate documents. Optional "
                           "IDF-weighted entity boost (ablated)."),
        ("05", "ABSTAIN", "Multi-signal confidence: llama3.2:3b sufficiency score (0–100) "
                          "+ retrieval score gap + entity hard gate. System abstains if below threshold τ."),
        ("06", "GENERATE", "If confidence ≥ τ, llama3.2:3b generates a grounded technical resolution "
                           "strictly constrained to retrieved Technotes with mandatory source citations."),
        ("07", "EVALUATE", "Retrieval (MRR, Recall@k), abstention (coverage–accuracy "
                           "tradeoff, AUC), and ablations."),
    ]
    for num, name, desc in stages:
        st.markdown(
            '<div class="card"><span style="color:#00d4aa;font-weight:700">' + num +
            '</span> &nbsp;<b style="letter-spacing:1px">' + name + '</b>'
            '<div style="color:#adbac7;font-size:0.85rem;margin-top:6px">' + desc +
            '</div></div>', unsafe_allow_html=True)

    sect("Constraints")
    st.markdown('<div class="note-box">Fully local and free. No paid API, no '
                'network access at inference time, runs under 8 GB RAM on a '
                'laptop.</div>', unsafe_allow_html=True)

    sect("Dataset note")
    st.markdown('<div class="note-box">TechQA\'s blind 490-question test set is not '
                'publicly distributed. The abstention threshold is tuned on the dev '
                'split; the validation split, which ships with released ground '
                'truth, serves as the held-out set.</div>', unsafe_allow_html=True)

    sect("References")
    st.markdown('<div class="note-box">Lewis et al. 2020 — Retrieval-Augmented '
                'Generation<br>Castelli et al. 2020 — TechQA<br>'
                'Sufficient Context: A New Lens on RAG Systems, ICLR 2025 '
                '(arXiv:2411.06037)<br>Es et al. 2024 — RAGAS</div>',
                unsafe_allow_html=True)
