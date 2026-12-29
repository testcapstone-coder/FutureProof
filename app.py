"""FutureProof AI. Launch with: streamlit run app.py --server.address=127.0.0.1"""
import streamlit as st
import pandas as pd
from runtime import load_assets, search_roles, assess, scenarios, role_skills, compare, plan

st.set_page_config(page_title="FutureProof AI",page_icon="🧭",layout="wide")
st.title("FutureProof AI")
st.caption("A task-based career planning prototype. US occupation research is used as a starting point.")
st.info("Exposure estimates describe potential task change. The timing scenarios depend on assumptions. Neither is a job-loss forecast.")
@st.cache_resource
def assets():
    return load_assets()
try:
    a=assets()
except Exception as e:
    st.error(f"Cannot load the exported project: {e}")
    st.stop()

catalog=a["catalog"].set_index("code")
def role_name(code):
    return f"{catalog.loc[code,'title']} ({code})"
st.header("1. Confirm your occupation")
title=st.text_input("Current position", "Project manager")
if not title.strip():
    st.stop()
suggestions=search_roles(a,title)
st.dataframe(suggestions,hide_index=True,use_container_width=True)
codes=list(dict.fromkeys(suggestions.code.tolist()+catalog.index.tolist()))
current=st.selectbox("Select the occupation that describes your work",codes,index=None,
                     format_func=role_name,placeholder="Confirm one of the suggestions or search the full catalogue")
if current is None:
    st.stop()

ref=catalog.loc[current]
st.metric("Published occupational exposure",f"{100*ref.exposure:.1f} / 100")
if pd.isna(ref.observed_exposure):
    st.caption("Observed Claude usage data for this occupation group are missing.")
else:
    st.caption(f"Anthropic observed exposure for broader group {ref.usage_group}: {float(ref.observed_exposure):.3f}. This is separate contextual evidence.")

st.header("2. Describe a typical work week")
df=a["tasks"].query("code == @current")[["task_id","task"]].copy()
example={21473:16,21470:12,21463:8,21472:4}
df["hours"]=df.task_id.map(example).fillna(0.0) if current=="13-1082.00" else 0.0
if current=="13-1082.00":
    st.caption("The table starts with a fictional example. Edit the hours to match your own week.")
else:
    st.caption("Add weekly hours for each relevant task. Add a row if your task is missing.")
table=st.data_editor(df[["task","hours"]].reset_index(drop=True),
    key=f"tasks_{current}",num_rows="dynamic",hide_index=True,use_container_width=True,
    column_config={"task":st.column_config.TextColumn("Task description",required=True),
                   "hours":st.column_config.NumberColumn("Weekly hours",min_value=0.0,max_value=168.0,
                                                        step=0.5,required=True)})
table=table.dropna(subset=["task","hours"])
work=list(zip(table.task.tolist(),table.hours.tolist()))
if table.empty or table.hours.sum()<=0:
    st.warning("Enter positive hours for at least one task to continue.")
    st.stop()
try:
    scored,weighted=assess(a,current,work)
except ValueError as e:
    st.warning(str(e))
    st.stop()
st.metric("Personal task exposure",f"{100*weighted:.1f} / 100")
st.caption("Published task scores are flagged as Reference. Custom descriptions use the selected model.")
shown=scored.assign(exposure=(100*scored.score).round(1))[["task","hours","exposure","source"]]
st.dataframe(shown,hide_index=True,use_container_width=True)

st.header("3. Explore the timing")
st.caption("Choose assumed adoption on tasks that meet the exposure threshold. The default threshold is 50/100.")
threshold=st.slider("Exposure threshold",0,100,50,5)/100
cols=st.columns(3)
uptake=[cols[i].slider(f"In {m} months (%)",0,100,v,5)/100 for i,(m,v) in enumerate(zip([12,36,60],[25,50,75]))]
scenario=scenarios(scored,adoption=tuple(uptake),threshold=threshold)
st.dataframe(scenario.assign(assumed_uptake=(100*scenario.assumed_uptake).round(0)).rename(
    columns={"assumed_uptake":"assumed uptake (%)","weekly_hours_with_AI":"weekly hours involving AI"}),
    hide_index=True,use_container_width=True)
st.caption("These are hours of work potentially involving AI under the entered assumptions. They are not hours lost or saved.")

st.header("4. Explore alternative careers")
skill_options=sorted(a["skills"].skill.unique())
st.caption("Tick only skills you can demonstrate. Review evidence of proficiency and necessary credentials independently.")
confirmed=st.multiselect("Skills you confirm",skill_options,key=f"skills_{current}")
if not confirmed:
    st.stop()
default_codes=["15-1299.09","13-1111.00","11-3131.00","15-1211.00"]
default_codes=[c for c in default_codes if c in catalog.index and c!=current] if current=="13-1082.00" else []
shortlist=st.multiselect("Roles to compare (leave empty to search all roles)",
                        [c for c in catalog.index if c!=current],default=default_codes,
                        format_func=role_name,key=f"shortlist_{current}")
weight=st.slider("Weight given to overlap with confirmed skills (%)",0,100,80,5)/100
ranking=compare(a,current,confirmed,shortlist or None,weight)
st.caption("The remaining weight favours lower occupational exposure. Local demand, pay, credentials and experience are outside the score.")
st.dataframe(ranking.assign(exposure=(100*ranking.exposure).round(1),rank_score=ranking.rank_score.round(1)).head(30),
             hide_index=True,use_container_width=True)
target=st.selectbox("Which of these roles would you like to explore?",ranking.code.tolist(),
                    index=None,format_func=role_name,key=f"target_{current}")
if target is None:
    st.stop()
chosen=ranking[ranking.code==target].iloc[0]
st.header("5. Build a learning roadmap")
hours=st.number_input("Hours available for learning per week",1,60,5)
location=st.text_input("Job market",value="Singapore")
roadmap=plan(chosen,hours,location.strip() or "your local market")
st.write(f"Skills to verify: {', '.join(chosen.skills_to_check) or 'None from the ten leading skill categories'}")
st.dataframe(roadmap,hide_index=True,use_container_width=True,
             column_config={"url":st.column_config.LinkColumn("Learning resource")})
st.download_button("Download my learning plan",roadmap.to_csv(index=False).encode("utf-8"),
                   file_name="my_learning_plan.csv",mime="text/csv")
st.caption("This prototype does not determine eligibility or guarantee a career outcome. Check job requirements with employers and career advisers.")
