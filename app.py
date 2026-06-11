import streamlit as st
import plotly.graph_objects as go
from detector import FinancialHallucinationDetector

st.set_page_config(page_title="Financial Hallucination Detector", page_icon="🔍", layout="wide")

EXAMPLES = [
    {"company": "Apple Inc. (FY2022 10-K)",
     "context": "Apple Inc. reported total net sales of $394.3 billion for fiscal year 2022, compared to $365.8 billion in fiscal year 2021, representing an increase of 7.8%. iPhone revenue was $205.5 billion, Mac revenue was $40.2 billion, and Services revenue reached $78.1 billion. Net income was $99.8 billion and diluted EPS was $6.11.",
     "gold": "Apple total net sales were $394.3 billion in FY2022, up 7.8%. Services revenue was $78.1 billion and net income was $99.8 billion with EPS of $6.11.",
     "hallucinated": "Apple revenues hit $400 billion in FY2022, up 15% year-over-year. iPhone generated $250 billion. Net income was $99.8 billion with EPS of $6.11."},
    {"company": "Microsoft Corp. (FY2023 10-K)",
     "context": "Microsoft reported total revenue of $211.9 billion for fiscal year 2023, up 7% from $198.3 billion in fiscal year 2022. Intelligent Cloud revenue was $87.9 billion. Net income was $72.4 billion, up 20% year-over-year.",
     "gold": "Microsoft FY2023 revenue was $211.9 billion, up 7%. Intelligent Cloud brought in $87.9 billion. Net income rose 20% to $72.4 billion.",
     "hallucinated": "Microsoft posted revenues of $220 billion in FY2023, growing 12% annually. Azure alone generated $100 billion. Net income was $72.4 billion, up 20%."},
    {"company": "JPMorgan Chase (FY2023)",
     "context": "JPMorgan Chase reported full-year 2023 net income of $49.6 billion, or $16.23 per share, compared with $37.7 billion in 2022. Net revenue was $158.1 billion, up 23% year-over-year. Return on equity was 17%.",
     "gold": "JPMorgan 2023 net income was $49.6 billion ($16.23 EPS), up from $37.7 billion in 2022. Net revenue rose 23% to $158.1 billion.",
     "hallucinated": "JPMorgan posted record net income of $55 billion in 2023 with EPS of $18.00. Revenue climbed 30% to $165 billion. ROE improved to 21%."},
]

@st.cache_resource(show_spinner=False)
def load_detector():
    return FinancialHallucinationDetector()

def gauge(score):
    color = "red" if score > 0.5 else "orange" if score > 0.3 else "green"
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=round(score * 100, 1),
        number={"suffix": "%"},
        title={"text": "Hallucination Risk"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
               "steps": [{"range": [0, 30], "color": "#d4edda"},
                         {"range": [30, 60], "color": "#fff3cd"},
                         {"range": [60, 100], "color": "#f8d7da"}]}))
    fig.update_layout(height=220, margin=dict(l=10, r=10, t=40, b=10))
    return fig

def pie_chart(n_hallucinated, n_supported, n_unverifiable):
    fig = go.Figure(go.Pie(
        labels=["Hallucinated", "Supported", "Unverifiable"],
        values=[n_hallucinated, n_supported, n_unverifiable],
        marker=dict(colors=["#dc3545", "#28a745", "#ffc107"]),
        textinfo="percent+label"
    ))
    fig.update_layout(title="Claim Breakdown", height=220, margin=dict(l=10, r=10, t=40, b=10))
    return fig

def show_results(results, agg):
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Hallucination Score", f"{agg['overall_hallucination_score']:.0%}")
    m2.metric("Claims Analysed", agg["n_claims"])
    m3.metric("🔴 Hallucinated", agg["n_hallucinated"])
    m4.metric("🟢 Supported", agg["n_supported"])
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(gauge(agg["overall_hallucination_score"]), use_container_width=True)
    with c2:
        n_unverifiable = agg["n_claims"] - agg["n_supported"] - agg["n_hallucinated"]
        st.plotly_chart(pie_chart(agg["n_hallucinated"], agg["n_supported"], n_unverifiable), use_container_width=True)
    st.subheader("Claim-by-Claim Analysis")
    for i, r in enumerate(results, 1):
        bg = "#fdecea" if r["label"] == "HALLUCINATED" else "#edf7ed" if r["label"] == "SUPPORTED" else "#fff8e1"
        emoji = "🔴" if r["label"] == "HALLUCINATED" else "🟢" if r["label"] == "SUPPORTED" else "🟡"
        with st.expander(f"{emoji} {r['label']} — Claim {i}", expanded=(r["label"] == "HALLUCINATED")):
            st.markdown(f"<div style='background:{bg};padding:10px;border-radius:6px'><b>{r['claim']}</b></div>", unsafe_allow_html=True)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Hallucination", f"{r['hallucination_score']:.0%}")
            c2.metric("Entailment", f"{r['entailment']:.0%}")
            c3.metric("Contradiction", f"{r['contradiction']:.0%}")
            c4.metric("Number Match", f"{r['numerical']:.0%}")

st.title("🔍 Financial LLM Hallucination Detector")
st.caption("Detects factual inconsistencies in LLM-generated financial text using NLI, numerical consistency, and semantic similarity.")

with st.spinner("Loading models (first run: ~1 min)..."):
    detector = load_detector()
st.success("Models ready.", icon="✅")

tab1, tab2 = st.tabs(["🔬 Analyse Text", "📂 Examples"])

with tab1:
    st.subheader("Paste your own financial text")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**📄 Source Document (ground truth)**")
        src = st.text_area("", height=220, placeholder="Paste original 10-K, earnings release...", key="src")
    with c2:
        st.markdown("**🤖 LLM-Generated Text**")
        gen = st.text_area("", height=220, placeholder="Paste AI-generated summary to check...", key="gen")
    if st.button("🔍 Detect Hallucinations", type="primary", disabled=not (src and gen)):
        with st.spinner("Analysing..."):
            results = detector.analyze(gen, src)
            agg = detector.aggregate_scores(results)
        show_results(results, agg)

with tab2:
    st.subheader("Pre-loaded Examples")
    chosen = st.selectbox("Select example", range(len(EXAMPLES)), format_func=lambda i: EXAMPLES[i]["company"])
    ex = EXAMPLES[chosen]
    with st.expander("📄 Source Context", expanded=True):
        st.info(ex["context"])
    mode = st.radio("Answer to test:", ["✅ Gold (correct) answer", "❌ Hallucinated answer"], horizontal=True)
    answer = ex["gold"] if "Gold" in mode else ex["hallucinated"]
    st.markdown(f"**Selected:** {answer}")
    if st.button("▶ Run Analysis", type="primary"):
        with st.spinner("Analysing..."):
            results = detector.analyze(answer, ex["context"])
            agg = detector.aggregate_scores(results)
        show_results(results, agg)
