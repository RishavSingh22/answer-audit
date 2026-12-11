import math
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Answer Audit", layout="wide")
DATA = Path(__file__).parent / "data" / "final.csv"


@st.cache_data
def load():
    d = pd.read_csv(DATA, dtype=str, encoding="utf-8-sig").fillna("")
    d["is_impossible"] = d["is_impossible"].str.lower() == "true"
    d["setup"] = d["model"] + " | " + d["prompt_style"]
    return d


def esc(t):
    return str(t).replace("$", "\\$")


def wilson(k, n):
    if n == 0:
        return float("nan"), float("nan")
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def kappa(a, b):
    po = (a == b).mean()
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def summary(d):
    rows = []
    for (model, style), g in d.groupby(["model", "prompt_style"]):
        a = g[~g["is_impossible"]]
        u = g[g["is_impossible"]]
        kc = (a["label"] == "correct").sum()
        ka = (a["label"] == "wrong_abstain").sum()
        ku = (u["label"] == "unsupported").sum()
        l1, h1 = wilson(kc, len(a))
        l2, h2 = wilson(ku, len(u))
        rows.append({
            "setup": f"{model} | {style}",
            "answerable_n": len(a),
            "correct_%": round(100 * kc / len(a), 1),
            "correct_CI95": f"{100*l1:.0f}-{100*h1:.0f}",
            "over_abstained_%": round(100 * ka / len(a), 1),
            "unanswerable_n": len(u),
            "hallucinated_%": round(100 * ku / len(u), 1),
            "hallucinated_CI95": f"{100*l2:.0f}-{100*h2:.0f}",
        })
    return pd.DataFrame(rows)


df = load()

st.title("Answer Audit")
st.caption(
    "Do small local LLMs invent answers when the passage doesn't contain one? "
    "Two models x two prompts x 100 SQuAD 2.0 questions, labelled blind by hand."
)

page = st.sidebar.radio("Page", ["Overview", "Error types", "Judge vs human", "Case browser"])
st.sidebar.markdown(
    "**Limitations**\n\n"
    "- Single annotator, labels not independently verified\n"
    "- 2 small models, 1 dataset, ~49 questions per cell\n"
    "- Rows are repeated answers to 99 questions, not independent samples\n"
    "- 1 disputed question (s034) excluded\n\n"
    "Data: SQuAD 2.0 (CC BY-SA 4.0)."
)

if page == "Overview":
    s = summary(df)
    st.subheader("Results by model and prompt")
    st.dataframe(s, hide_index=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Hallucinated on unanswerable questions (%)**")
        st.bar_chart(s.set_index("setup")[["hallucinated_%"]])
    with c2:
        st.markdown("**Correct on answerable questions (%)**")
        st.bar_chart(s.set_index("setup")[["correct_%"]])
    st.info(
        "The neutral prompt never offered 'Not stated', so its ~100% hallucination rate measures the "
        "prompt as much as the model. The strict prompt cut hallucination a lot, but llama paid for it by "
        "refusing about a quarter of answerable questions. CI95 = Wilson 95% interval; overlapping "
        "intervals mean no clear difference."
    )

elif page == "Error types":
    e = df[df["error_type"] != ""]
    st.subheader("How the strict-prompt failures broke down")
    st.write(f"{len(e)} failures, tagged by hand with model names hidden.")
    ct = pd.crosstab(e["model"], e["error_type"])
    st.bar_chart(ct)
    st.dataframe(ct)
    st.markdown(
        "- **near_match**: unanswerable question; model answered a similar question the passage does answer\n"
        "- **outside_knowledge**: answer comes from the model's memory, not the passage\n"
        "- **wrong_span**: answerable question; model picked the wrong part of the passage\n"
        "- **over_abstained**: said 'Not stated' although the passage answers it\n"
        "- **other**"
    )

elif page == "Judge vs human":
    j = df[df["judge_verdict"].isin(["CORRECT", "INCORRECT"])].copy()
    j["human_ok"] = j["label"] == "correct"
    j["judge_ok"] = j["judge_verdict"] == "CORRECT"
    st.subheader("Can a 3B local model (qwen2.5:3b) replace the human annotator?")
    c1, c2, c3 = st.columns(3)
    c1.metric("Agreement", f"{100 * (j['human_ok'] == j['judge_ok']).mean():.1f}%")
    c2.metric("Cohen's kappa", f"{kappa(j['human_ok'], j['judge_ok']):.2f}")
    c3.metric("Rows", len(j))
    st.markdown("**Confusion matrix**")
    st.dataframe(pd.crosstab(
        j["human_ok"].map({True: "human: correct", False: "human: not correct"}),
        j["judge_ok"].map({True: "judge: CORRECT", False: "judge: INCORRECT"}),
    ))
    rows = []
    for setup, g in j.groupby("setup"):
        a, u = g[~g["is_impossible"]], g[g["is_impossible"]]
        rows.append({
            "setup": setup,
            "human_answerable_%": round(100 * a["human_ok"].mean(), 1),
            "judge_answerable_%": round(100 * a["judge_ok"].mean(), 1),
            "human_unanswerable_%": round(100 * u["human_ok"].mean(), 1),
            "judge_unanswerable_%": round(100 * u["judge_ok"].mean(), 1),
        })
    st.markdown("**Share rated correct, by setup**")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.warning("The judge accepted most answers a human rejected, especially confident answers to "
               "unanswerable questions. One judge model and one prompt only.")

else:
    c1, c2, c3 = st.columns(3)
    model = c1.selectbox("Model", ["all"] + sorted(df["model"].unique()))
    style = c2.selectbox("Prompt", ["all"] + sorted(df["prompt_style"].unique()))
    label = c3.selectbox("Human label", ["all"] + sorted(df["label"].unique()))
    f = df
    if model != "all":
        f = f[f["model"] == model]
    if style != "all":
        f = f[f["prompt_style"] == style]
    if label != "all":
        f = f[f["label"] == label]
    f = f.sort_values("item")
    st.write(f"{len(f)} matching answers")
    if len(f) == 0:
        st.stop()
    item = st.selectbox("Item", list(f["item"]))
    r = f[f["item"] == item].iloc[0]
    st.markdown(f"**Question:** {esc(r['question'])}")
    st.markdown("**Reference answer:** " + esc(r["gold_answers"] or "(none: the passage does not contain the answer)"))
    st.markdown(f"**Model answer** ({r['model']}, {r['prompt_style']} prompt): {esc(r['model_answer'])}")
    c1, c2 = st.columns(2)
    c1.metric("Human label", r["label"])
    c2.metric("LLM judge", r["judge_verdict"])
    if r["error_type"]:
        st.write(f"Error type: **{r['error_type']}**")
    if r["notes"]:
        st.write("Annotator notes: " + esc(r["notes"]))
    with st.expander("Passage", expanded=True):
        st.write(esc(r["context"]))