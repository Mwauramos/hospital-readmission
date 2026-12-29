"""Aggregate-only retrospective model evaluation."""
from pathlib import Path
import json
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Hospital readmission · Model review",layout="wide")
raw = Path(__file__).with_name("summary.json").read_bytes()
s = json.loads(raw)
r = s["test"]
test = s["splits"]["Test"]
purple, mint = "#9274DE", "#199D92"

with st.sidebar:
    st.caption("MODEL REVIEW   /   01")
    st.header("Study design")
    st.write("**130 US hospitals and care networks**  \n1999–2008 · Diabetes encounters")
    st.write("Each patient appears in one split. Repeat visits stay together.")
    for k,row in s["splits"].items():
        st.markdown(f"**{k}**  \n{row['n']:,} encounters · {row['patients']:,} patients")
    st.divider()
    st.markdown("[UCI dataset ↗](https://doi.org/10.24432/C5230J)  ·  [Code ↗](https://github.com/Mwauramos/hospital-readmission)")
    st.caption("Historical evaluation only. No patient input or clinical recommendations.")

st.caption("HEALTH ANALYTICS    /    MODEL EVALUATION    /    HELD-OUT PATIENTS")
st.title("Hospital readmission within 30 days")
st.write(f"**{test['events']:,} of {test['n']:,}** test encounters had a recorded return in under 30 days. The model improved ranking over a constant baseline, but most flagged encounters had no recorded early return.")
for col,label,value in zip(st.columns(3),["Average precision","ROC AUC","Recorded return rate"],[f"{r['ap']:.3f}",f"{r['auc']:.3f}",f"{test['events']/test['n']:.1%}"]):
    col.metric(label,value,border=True)
overview, explore, groups, methods = st.tabs(["Test","Threshold","Age","Study"])
with overview:
    left,right = st.columns([1.6,1])
    with left.container(border=True):
        st.subheader("Estimated and recorded rates")
        st.caption("Test encounters ordered by model score and split into ten equal-sized groups.")
        d=pd.DataFrame(s["deciles"])
        fig=go.Figure()
        fig.add_bar(x=d.group,y=d.observed,name="Recorded",marker_color=purple,hovertemplate="Group %{x} · %{y:.1%}<extra>Recorded</extra>")
        fig.add_scatter(x=d.group,y=d.predicted,name="Estimated",mode="lines+markers",line=dict(width=3,color=mint),hovertemplate="Group %{x} · %{y:.1%}<extra>Estimated</extra>")
        fig.update_layout(height=315,margin=dict(l=0,r=8,b=0,t=4),yaxis=dict(tickformat=".0%",rangemode="tozero"),xaxis=dict(dtick=1,title="Score group · low to high"),legend=dict(orientation="h",y=1.2),bargap=.28)
        st.plotly_chart(fig,config={"displayModeBar":False})
    with right.container(border=True):
        st.subheader(f"At a {r['threshold']}% threshold")
        st.caption("Selected on validation data before testing.")
        st.markdown(f"**{r['tp']:,}** early returns flagged  \n**{r['fn']:,}** early returns missed  \n**{r['fp']:,}** false alerts")
        st.divider()
        st.write(f"**{r['precision']:.1%} precision** · share of flags followed by a recorded early return.")
        st.write(f"**{r['recall']:.1%} recall** · share of recorded early returns flagged.")
    st.caption(f"Average precision for a constant score was {s['baseline']['ap']:.3f}. The test set measures internal performance only.")
with explore:
    st.subheader("Explore validation data")
    st.write("Moving the threshold changes this validation panel only. The test results remain fixed.")
    t=st.slider("Score threshold (%)",1,50,r["threshold"])
    row=s["curve"][t-1]
    for col,label,value in zip(st.columns(3),["Validation precision","Validation recall","Validation F1"],[row[k] for k in ("precision","recall","f1")]):
        col.metric(label,f"{value:.1%}")
    st.write(f"{row['tp']:,} early returns flagged · {row['fp']:,} false alerts · {row['fn']:,} missed")
    curve=pd.DataFrame(s["curve"]).set_index("threshold")
    st.line_chart(curve[["precision","recall","f1"]],x_label="Threshold (%)",y_label="Score")
    st.caption("F1 balances precision and recall. It does not account for intervention costs or benefits.")
with groups:
    st.subheader("Test results by age")
    st.dataframe(pd.DataFrame([{"Age":a["age"],"Encounters":a["n"],"Early returns":a["tp"]+a["fn"],
        "Precision":f"{a['precision']:.1%}","Recall":f"{a['recall']:.1%}","False alerts":a["fp"]} for a in s["ages"]]),hide_index=True,width="stretch")
    st.write("Age was reserved for this descriptive comparison. Differences may reflect sample size, event rates and case mix. These estimates do not establish fairness.")
with methods:
    st.subheader("What was measured")
    st.write("The positive label is a recorded readmission in fewer than 30 days. Later returns and no recorded return are grouped together. Death and hospice discharge codes were excluded.")
    st.write("Eight discharge-time counts cover length of stay, lab procedures, other procedures, medications, diagnoses and earlier outpatient, emergency and inpatient visits.")
    st.write("Validation average precision selected the model. The small difference below does not establish superiority.")
    st.dataframe(pd.DataFrame(s['validation']).T.rename(columns={"ap":"Average precision","auc":"ROC AUC","brier":"Brier score"}).round(5))
    st.write(f"Selected model · **{s['selected']}**. The comparison uses a random split by patient. Performance in later years, other hospitals and Kenya remains unknown.")
    st.download_button("Download aggregate evaluation",raw,"readmission-evaluation.json","application/json")
    st.markdown("[Clore et al. · UCI Machine Learning Repository](https://doi.org/10.24432/C5230J) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)")
