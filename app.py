"""FutureProof AI — usability release V5.1.

Drop-in interface for the existing occupation, exposure and career runtime.
Timing results are read from the validated offline export. No model or data
changes, no new training, and no fabricated timing assumptions.
"""
import html
import inspect
import json
import hashlib
import math
import re
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from runtime import load_assets, search_roles, assess, role_skills, compare, LEARN

st.set_page_config(page_title="FutureProof AI", page_icon="🧭", layout="wide", initial_sidebar_state="collapsed")

STYLE = """
<style>
:root {
 --paper:#F6F7F4; --white:#FFFFFF; --ink:#183B35; --muted:#4C625D;
 --accent:#146C59; --mint:#E5F1EA; --edge:#DCE5DF;
 --copper:#98531E; --cream:#F5EDE3;
}
[data-testid="stAppViewContainer"] {background:var(--paper);}
[data-testid="stHeader"] {background:rgba(246,247,244,.97);}
[data-testid="stMainBlockContainer"], .block-container {max-width:1160px; padding:4rem 2rem 3.5rem;}
h1,h2,h3,h4 {color:var(--ink);letter-spacing:-.025em;}
[data-testid="stVerticalBlockBorderWrapper"] {border-color:var(--edge)!important;border-radius:14px!important;background:white;}
[data-testid="stExpander"] details {border-color:var(--edge);border-radius:10px;background:#fff;}
.stButton button,.stDownloadButton button,[data-testid="stLinkButton"] a {border-radius:9px;font-weight:650;min-height:44px;white-space:normal;}
.stButton button[kind="secondary"],.stDownloadButton button {border-color:#BFCFC5;color:var(--ink);background:white;}
button:focus-visible, a:focus-visible, input:focus-visible, textarea:focus-visible {outline:3px solid #2A826A!important;outline-offset:3px!important;}
.fp-brand {display:flex;align-items:center;gap:10px;margin:.25rem 0 .65rem;}
.fp-mark {display:flex;align-items:center;justify-content:center;background:var(--ink);color:#EEF8F0;width:38px;height:38px;border-radius:11px;font-size:20px;font-weight:800;}
.fp-wordmark {color:var(--ink);font-size:21px;font-weight:760;letter-spacing:-.5px;line-height:1.1;}
.fp-mast {font-size:12px;color:var(--muted);margin-top:2px;}
.fp-step-status {display:flex;align-items:center;justify-content:space-between;gap:12px;color:var(--muted);font-size:13px;line-height:1.5;}
.fp-profile {background:var(--mint);border:1px solid #D4E5D9;color:var(--ink);padding:.7rem .9rem;border-radius:10px;margin:.2rem 0 .65rem;font-size:14px;line-height:1.5;overflow-wrap:anywhere;}
.fp-profile strong {font-weight:700;}
.fp-heading {margin:.5rem 0 .45rem;}
.fp-heading h1 {font-size:clamp(28px,4vw,39px);line-height:1.14;letter-spacing:-1.25px;margin:0 0 .55rem;color:var(--ink);}
.fp-heading p {font-size:16px;line-height:1.5;color:var(--muted);margin:0;max-width:850px;}
.fp-kpi {background:var(--white);border:1px solid var(--edge);border-radius:13px;padding:15px 17px;min-height:118px;}
.fp-kpi-label {color:var(--muted);font-size:13px;line-height:1.4;font-weight:650;}
.fp-kpi-number {font-size:31px;font-weight:760;letter-spacing:-1.2px;color:var(--ink);line-height:1.1;margin:.4rem 0 .25rem;overflow-wrap:anywhere;}
.fp-kpi-sub {color:var(--muted);font-size:13px;line-height:1.4;}
.fp-callout {border-left:4px solid var(--accent);background:var(--mint);border-radius:0 10px 10px 0;padding:.8rem .9rem;color:var(--ink);line-height:1.5;font-size:14px;}
.fp-callout.warm {border-color:var(--copper);background:var(--cream);}
.fp-mini {color:var(--muted);font-size:13px;line-height:1.45;}
.fp-role {font-size:19px;line-height:1.28;letter-spacing:-.3px;font-weight:750;color:var(--ink);margin:0 0 .45rem;overflow-wrap:anywhere;}
.fp-role-meta {display:flex;justify-content:space-between;align-items:center;gap:10px;margin:.3rem 0 .25rem;flex-wrap:wrap;}
.fp-role-fit {font-size:30px;font-weight:750;letter-spacing:-1px;color:var(--ink);}
.fp-role-fit span {font-size:13px;color:var(--muted);letter-spacing:0;font-weight:600;}
.fp-tag {font-size:12px;font-weight:650;padding:5px 8px;border-radius:6px;}
.fp-tag.good {background:var(--mint);color:#1D6145;}
.fp-tag.neutral {background:var(--cream);color:#7B491F;}
.fp-meter {height:6px;background:#E6ECE7;border-radius:6px;overflow:hidden;margin:.25rem 0 .65rem;}
.fp-meter>div {height:100%;background:var(--accent);border-radius:6px;}
.fp-role-stats {display:grid;grid-template-columns:1fr 1fr;gap:12px;border-top:1px solid var(--edge);padding:.65rem 0 .15rem;}
.fp-role-stats b {font-size:17px;display:block;color:var(--ink);}
.fp-role-stats span {font-size:13px;display:block;color:var(--muted);line-height:1.35;}
.fp-gap {font-size:13px;color:var(--muted);line-height:1.4;margin:.55rem 0 0;overflow-wrap:anywhere;}
.fp-search-guide {padding:.85rem 0;border-bottom:1px solid var(--edge);}
.fp-search-guide:last-child {border-bottom:0;}
.fp-search-guide b {color:var(--ink);font-size:15px;display:block;margin-bottom:.2rem;}
.fp-bar-label span {min-width:0;overflow-wrap:anywhere;}
.fp-bar-item {padding:.55rem 0;border-bottom:1px solid #EDF1ED;}
.fp-bar-label {color:var(--ink);display:flex;align-items:flex-start;gap:12px;justify-content:space-between;font-size:14px;line-height:1.45;}
.fp-bar-label b {white-space:nowrap;font-variant-numeric:tabular-nums;}
.fp-bar-track {height:7px;border-radius:8px;background:#E7EEE8;margin:.4rem 0 .2rem;overflow:hidden;}
.fp-bar-track>div {height:100%;border-radius:8px;}
.fp-timeline-meta {color:var(--accent);font-size:13px;font-weight:700;line-height:1.4;margin:.1rem 0 .2rem;}
.fp-timeline-title {font-size:18px;font-weight:730;line-height:1.3;color:var(--ink);}
.fp-footer {color:var(--muted);font-size:12px;line-height:1.5;border-top:1px solid var(--edge);padding-top:.8rem;margin-top:1.6rem;}
@media(max-width:700px) {
 [data-testid="stMainBlockContainer"],.block-container {padding:4rem 1rem 2.7rem;}
 .fp-heading h1 {font-size:29px;letter-spacing:-.75px;}
 .fp-heading p {font-size:15px;}
 .fp-kpi {min-height:0;padding:12px 14px;}
 .fp-kpi-number {font-size:27px;}
 .fp-step-status {flex-wrap:wrap;}
 .st-key-fp_navigation [data-testid="stHorizontalBlock"] {display:flex!important;flex-wrap:wrap!important;gap:8px!important;}
 .st-key-fp_navigation [data-testid="stColumn"] {flex:1 1 calc(50% - 8px)!important;min-width:0!important;}
}
</style>
"""
st.markdown(STYLE,unsafe_allow_html=True)

def esc(value): return html.escape(str(value),quote=True)
def rich(markup): st.markdown(markup,unsafe_allow_html=True)
def headline(title,description):
    rich(f'<section class="fp-heading"><h1>{esc(title)}</h1><p>{esc(description)}</p></section>')
def kpi(label,value,detail=""):
    rich(f'<div class="fp-kpi"><div class="fp-kpi-label">{esc(label)}</div><div class="fp-kpi-number">{esc(value)}</div><div class="fp-kpi-sub">{esc(detail)}</div></div>')
def meter(value):
    return f'<div class="fp-meter"><div style="width:{min(100,max(0,float(value))):.2f}%"></div></div>'
def callout(text,warm=False):
    rich(f'<div class="fp-callout{" warm" if warm else ""}">{esc(text)}</div>')
def score_label(value):
    return f"{100*float(value):.1f}/100" if pd.notna(value) and np.isfinite(float(value)) else "Unavailable"
def norm_task(text):return re.sub(r"[^a-z0-9]+"," ",str(text).lower()).strip()
def button(label,key,*,type="secondary",callback=None,args=(),disabled=False):
    return st.button(label,key=key,type=type,on_click=callback,args=args,disabled=disabled,width="stretch")

@st.cache_resource(show_spinner="Loading occupation profiles and exposure models…")
def get_assets():
    return load_assets()

try:
    a=get_assets()
    cat=a["catalog"].set_index("code")
except Exception:
    st.error("FutureProof could not load the occupation data. Reload the page; if the problem persists, contact the app owner.")
    st.caption("The underlying model, data, or report files may be missing. No estimate has been generated.")
    st.stop()

@st.cache_data(show_spinner=False)
def matches(query):return search_roles(get_assets(),query)
title_counts=cat["title"].value_counts()
def role_label(code):
    title=str(cat.loc[code,"title"])
    return f"{title} · {code}" if title_counts.get(title,0)>1 else title

def suggested_week(assets, role_code, total_hours=40):
    """Construct a starting week from distinct reference tasks.

    The prepared data contains task descriptions and AI exposure scores, but
    no observed hours-per-task. Divide the assumed work week evenly. Never use
    AI exposure itself as a proxy for the amount of time spent on a task.
    """
    tasks = assets["tasks"]
    frame = (tasks.loc[tasks.code.eq(role_code) & tasks.key.str.len().ge(4), ["task_id", "task", "key"]]
             .sort_values("task_id").drop_duplicates("key")
             .reset_index(drop=True))
    if frame.empty:
        raise ValueError("No reference tasks are available for this occupation.")
    # Allocate whole tenths of an hour and preserve the exact weekly total.
    ticks, remainder = divmod(round(total_hours * 10), len(frame))
    frame["hours"] = [(ticks + int(i < remainder)) / 10 for i in range(len(frame))]
    return frame[["task", "hours"]]


def recommended_careers(assets, role_code, profile_skills, lower_exposure_only=False):
    """Rank across the occupation catalogue using a transparent heuristic.

    Skill overlap: 50%; occupational relatedness: 30%; lower exposure: 20%.
    Relatedness blends the selected title similarity measure with broad SOC
    job-family membership. It is a proxy for transition proximity.
    """
    ranks = compare(assets, role_code, profile_skills, shortlist=None, weight=1.0)
    occupations = assets["catalog"].reset_index(drop=True)
    i = int(occupations.index[occupations.code.eq(role_code)][0])
    lexical = (assets["index"][i] @ assets["index"].T).toarray().ravel()
    mix = float(assets["ti"]["mix"])
    if mix:
        dense = assets["dense"]
        similarity = (1 - mix) * lexical + mix * (dense @ dense[i])
    else:
        similarity = lexical
    same_family = occupations.code.str[:2].eq(role_code[:2]).to_numpy(dtype=float)
    relatedness = 0.8 * np.clip(similarity, 0, 1) + 0.2 * same_family
    ranks["relatedness"] = ranks.code.map(dict(zip(occupations.code, relatedness)))
    ranks["skill_overlap"] = ranks.match_count / ranks.skills_reviewed
    ranks["fit"] = 100 * (0.50 * ranks.skill_overlap
                          + 0.30 * ranks.relatedness
                          + 0.20 * (1 - ranks.exposure))
    current_exposure = float(occupations.loc[i, "exposure"])
    ranks["change"] = 100 * (ranks.exposure - current_exposure)
    if lower_exposure_only:
        ranks = ranks.loc[ranks.exposure < current_exposure]
    return ranks.sort_values(["fit", "role", "code"], ascending=[False, True, True]).reset_index(drop=True)


def transition_roadmap(assets, role, hours_per_week, location):
    """Build an initial plan across the skill categories still to verify.

    Group related gaps around the curated resources in runtime.LEARN.
    Learning allocations are adjustable planning estimates, not completion
    times or guarantees of occupational qualification.
    """
    steps = [
        ("Validate the destination", 5,
         f"Review three {location} job descriptions for {role['role']}. "
         "Check entry requirements, pay, credentials, prerequisites and experience.",
         "Vacancy and requirements review", ""),
        ("Speak to a practitioner", 2,
         "Arrange an informational interview. Confirm which skills matter most "
         "and which experience, certificates or licences are expected.",
         "Informational interview", ""),
    ]
    groups = {}
    for skill in role["skills_to_check"]:
        item = next(((name, url, exercise) for skills, name, url, exercise in LEARN if skill in skills), None)
        if item is None:
            item = ("OpenLearn course directory", "https://www.open.edu/openlearn/",
                    f"Find role-specific training in {skill.lower()} and complete a practical exercise.")
        groups.setdefault(item, []).append(skill)
    for (resource, link, exercise), skills in groups.items():
        steps.append(("Build / verify " + ", ".join(skills), float(5 * len(skills)),
                      exercise + " Show evidence of the listed skills and assess any remaining gap.",
                      resource, link))
    target_tasks = (assets["tasks"].loc[assets["tasks"].code.eq(role["code"]), ["task_id", "task", "key"]]
                    .sort_values("task_id").drop_duplicates("key").task.head(2).tolist())
    practical = ("Create a small project that simulates one of these target-role tasks: "
                 + " / ".join(target_tasks)) if target_tasks else "Create a small project that simulates a task from a real target-role job description."
    steps.extend([
        ("Build relevant experience", 10, practical + " Record your approach, outcomes and feedback.", "Portfolio or project at work", ""),
        ("Validate readiness", 5, "Ask a practitioner to review your work, identify outstanding requirements and revise your learning priorities.", "Feedback and credential check", ""),
        ("Prepare the transition", 3, "Update your CV and LinkedIn with demonstrable skills. If entry requirements are met, begin targeted applications; otherwise plan further training.", "Career action plan", ""),
    ])
    elapsed = 0.0
    rows = []
    for focus, hours, action, resource, url in steps:
        start = math.floor(elapsed / hours_per_week) + 1
        elapsed += hours
        end = math.ceil(elapsed / hours_per_week)
        rows.append({"weeks": str(start) if start == end else f"{start}–{end}",
                     "focus": focus, "hours": hours, "deliverable": action,
                     "resource": resource, "url": url})
    return pd.DataFrame(rows)

# ---- Session-local navigation and reversible profile changes ----------------
PAGES=["Occupation","AI exposure","Career options","Roadmap"]
S=st.session_state
def defaults(epoch=0):
    return {"page":"Occupation","epoch":epoch,"query":"","role":None,"week":None,
        "scored":None,"weighted":None,"week_kind":"Suggested","week_revision":0,
        "week_editing":False,"week_edit_base":None,"week_draft":None,"week_dirty":False,
        "previous_week":None,"skills":[],"skill_source":"Occupation profile","target":None,
        "pending_role":None,"reset_pending":False,"lower_only":False,"sort":"Best overall match",
        "career_query":"","career_limit":6,"hours":5,"location":"","notice":None,"completed":{}}
if "fp_ux_v5" not in S:
    S.fp_ux_v5=defaults()
    old=S.get("fp_state_v3")
    if old and old.get("role") in cat.index:
        for k in ("page","query","role","week","scored","weighted","week_kind","skills","skill_source","target","lower_only","hours","location"):
            if k in old: S.fp_ux_v5[k]=old[k]
state=S.fp_ux_v5
def wk(name):return f"ux5_{state['epoch']}_{name}"
def notice(message,kind="success"):state["notice"]=(kind,message)
def saved_hours():return float(state["week"].hours.sum()) if state["week"] is not None else 0.0
def go(page):
    if page not in PAGES or (page!="Occupation" and state["role"] is None) or (page=="Roadmap" and state["target"] is None):return
    if state["page"]=="AI exposure" and page!="AI exposure" and state["week_editing"] and state["week_draft"] is not None:
        state["week_edit_base"]=state["week_draft"].copy()
        state["week_revision"]+=1
    state["page"]=page


def reset_scroll_on_navigation():
    """Reset only on step changes. Keep filters, forms and other reruns in place."""
    previous = S.get("_fp_visible_step")
    current = state["page"]
    S["_fp_visible_step"] = current
    if previous is None or previous == current:
        return
    # A distinct marker also makes consecutive transitions execute if Streamlit
    # reuses a component at the same location. No user-entered text enters JS.
    S["_fp_scroll_id"] = int(S.get("_fp_scroll_id", 0)) + 1
    script = """<script>
    (() => {
        const doc = FP_DOCUMENT;
        const view = doc.defaultView;
        const top = () => {
            const main = doc.querySelector('[data-testid="stMain"]') ||
                         doc.querySelector('section.main');
            if (main) main.scrollTo({top: 0, left: 0, behavior: 'instant'});
            if (doc.scrollingElement) doc.scrollingElement.scrollTop = 0;
        };
        // The outgoing button can briefly retain focus during the rerender.
        // Move keyboard focus to the new heading without scrolling it into view.
        view.requestAnimationFrame(() => {
            const title = doc.querySelector('.fp-heading h1');
            if (title) {
                title.setAttribute('tabindex', '-1');
                title.focus({preventScroll: true});
            }
            top();
            view.requestAnimationFrame(top);
        });
    })();
    </script>"""
    script += f'<!-- transition {S["_fp_scroll_id"]} -->'
    if "unsafe_allow_javascript" in inspect.signature(st.html).parameters:
        st.html(script.replace("FP_DOCUMENT", "document"), unsafe_allow_javascript=True)
    else:
        # Older supported Streamlit versions render HTML in an iframe.
        from streamlit.components.v1 import html as component_html
        component_html(script.replace("FP_DOCUMENT", "window.parent.document"),
                       height=0, scrolling=False)

def choose_target(code):
    state["target"]=code
    go("Roadmap")

def empty_week():return pd.DataFrame({"task":pd.Series(dtype="str"),"hours":pd.Series(dtype="float64")})
def commit_role(code):
    """Commit atomically. A missing reference workload does not block exploration."""
    if code not in cat.index:
        notice("This occupation is not available. Choose another match.","warning");return
    missing=False
    try:
        frame=suggested_week(a,code,40)
        scored,weighted=assess(a,code,list(zip(frame.task,frame.hours)))
    except Exception:
        frame=empty_week();scored=None;weighted=None;missing=True
    try:skills=list(role_skills(a,code))
    except Exception:skills=[]
    state.update(role=code,week=frame,scored=scored,weighted=weighted,
        week_kind="No workload yet" if missing else "Suggested",
        week_revision=state["week_revision"]+1,week_editing=False,week_edit_base=None,week_draft=None,
        week_dirty=False,previous_week=None,skills=skills,skill_source="Occupation profile",
        target=None,pending_role=None,lower_only=False,sort="Best overall match",career_query="",
        career_limit=6,completed={})
    # Old role-specific widget values should not affect a newly selected role.
    for key in (wk("lower"),wk("sort"),wk("career_query")):S.pop(key,None)
    go("AI exposure")
    if missing:notice("No suggested work week could be prepared for this occupation. You can add tasks or continue with the published occupation data.","info")
    else:notice("Occupation confirmed. A suggested work week is ready.")
def request_role(code):
    if state["role"]==code:
        state["pending_role"]=None;go("AI exposure")
    elif state["role"] is not None:state["pending_role"]=code
    else:commit_role(code)
def cancel_switch():state["pending_role"]=None
def start_over():state["reset_pending"]=True
def cancel_reset():state["reset_pending"]=False
def do_reset():
    e=state["epoch"]+1;state.clear();state.update(defaults(e))
    notice("New career assessment started.")

def open_week_editor():
    base=state["week"].copy() if state["week"] is not None else empty_week()
    state.update(week_editing=True,week_edit_base=base,week_draft=base.copy(),week_dirty=False,week_revision=state["week_revision"]+1)
def discard_week():
    state.update(week_editing=False,week_edit_base=None,week_draft=None,week_dirty=False,week_revision=state["week_revision"]+1)
    notice("Draft discarded. Your saved work week is unchanged.","info")
def stage_suggested(hours):
    try:
        frame=suggested_week(a,state["role"],hours)
        state.update(week_edit_base=frame,week_draft=frame.copy(),week_dirty=True,week_revision=state["week_revision"]+1)
        notice("Suggested tasks loaded into the draft. Apply changes to save.","info")
    except Exception:notice("No reference tasks are available. Add your own tasks in the editor.","warning")
def undo_week():
    prior=state["previous_week"]
    if prior:
        state.update(prior);state["previous_week"]=None
        state.update(week_editing=False,week_edit_base=None,week_draft=None,week_dirty=False,week_revision=state["week_revision"]+1)
        notice("Previous work week restored.")

def validate_week(draft):
    """Validate before invoking inference; return clean frame, total and message."""
    draft=draft.dropna(how="all").copy()
    if draft.empty:return draft,0.0,"Add at least one task with time assigned."
    vals=pd.to_numeric(draft["hours"],errors="coerce")
    total=float(vals.fillna(0).sum())
    if draft["task"].isna().any() or (draft["task"].astype(str).str.strip()=="").any() or vals.isna().any():
        return draft,total,"Complete each task and its hours, or remove the unfinished row."
    if not np.isfinite(vals).all() or (vals<0).any() or (vals>168).any():
        return draft,total,"Enter finite hours between 0 and 168 for every task."
    if not 0<total<=168:return draft,total,"Assign more than zero and no more than 168 total hours per week."
    positive=draft.loc[vals>0,"task"].map(norm_task)
    if (positive.str.len()<4).any():return draft,total,"Use descriptive task names for all tasks with time assigned."
    if positive.duplicated().any():return draft,total,"Combine duplicate tasks into one row."
    draft["hours"]=vals.astype(float)
    draft["task"]=draft["task"].astype(str).str.strip()
    return draft.reset_index(drop=True),total,None

def save_workweek(draft):
    clean,total,error=validate_week(draft)
    if error:notice(error,"warning");return
    try:
        with st.spinner("Updating your task exposure scores…"):
            scored,weighted=assess(a,state["role"],list(zip(clean.task,clean.hours)))
        state["previous_week"]={k:state[k] for k in ("week","scored","weighted","week_kind")}
        state.update(week=clean,scored=scored,weighted=weighted,week_kind="Personalized",
                     week_editing=False,week_edit_base=None,week_draft=None,week_dirty=False,
                     week_revision=state["week_revision"]+1)
        notice("Workload saved. Task exposure has been recalculated.")
        st.rerun()
    except (ValueError,TypeError):
        st.warning("The work week could not be scored. Review task names and hours, then try again. The saved week was kept.")
    except Exception:
        st.error("The exposure model is temporarily unavailable. Your saved work week is unchanged; try again later or continue.")

# ---- Persistent progress and help --------------------------------------------
if state["page"] not in PAGES or (state["role"] is None and state["page"]!="Occupation"):state["page"]="Occupation"
if state["page"]=="Roadmap" and (state["target"] is None or state["target"] not in cat.index):state["page"]="Career options"

brandcol,resetcol=st.columns([3,1],gap="medium")
with brandcol:
    rich('<div class="fp-brand"><div class="fp-mark" aria-hidden="true">F</div><div><div class="fp-wordmark">FutureProof AI</div><div class="fp-mast">Career planning in the age of AI</div></div></div>')
with resetcol:
    if state["role"] or state["query"]:
        button("Start over",wk("reset"),callback=start_over)
step=PAGES.index(state["page"])+1
accessible=4 if state["target"] else 3 if state["role"] else 1
rich(f'<div class="fp-step-status"><strong>Step {step} of 4 · {esc(state["page"])}</strong><span>{esc("Choose an occupation to unlock your assessment" if state["role"] is None else "Explore steps in any order" if state["target"] else "Choose a career to unlock the roadmap")}</span></div>')
st.progress(step/4)
with st.container(key="fp_navigation"):
    nav=st.columns(4,gap="small")
    for i,(col,page) in enumerate(zip(nav,PAGES),1):
        with col:
            button(f"{i}. {page}",wk(f"nav_{i}"),type="primary" if state["page"]==page else "secondary",
                   callback=go,args=(page,),disabled=i>accessible)
if state["role"]:
    workload=f"{saved_hours():g} hours/week · {state['week_kind'].lower()} work week" if state["week"] is not None and not state["week"].empty else "No personal workload yet"
    if state["week_dirty"]:workload+=" · unsaved draft"
    rich(f'<div class="fp-profile"><strong>{esc(role_label(state["role"]))}</strong> · {esc(workload)}</div>')
if state["reset_pending"]:
    with st.container(border=True):
        st.warning("Start a new assessment? This clears your occupation, workload edits, skill profile, chosen career and roadmap checklist for this session.")
        x,y=st.columns(2)
        with x:button("Keep assessment",wk("cancel_reset"),callback=cancel_reset)
        with y:button("Reset assessment",wk("do_reset"),type="primary",callback=do_reset)
if state["notice"]:
    kind,message=state.pop("notice")
    state["notice"]=None
    getattr(st,kind)(message)

# ---- 1. Occupation -----------------------------------------------------------
def occupation_page():
    headline("Start with your current role","Find the closest occupation. We will prepare your exposure assessment, career options and transition plan.")
    left,right=st.columns([1.55,1],gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Find your occupation")
            with st.form(wk("occupation_form"),border=False):
                q=st.text_input("Current job title",value=state["query"],placeholder="e.g. Project manager, accountant, data analyst",max_chars=150)
                find=st.form_submit_button("Find matches",type="primary",width="stretch")
            if find:
                state["query"]=q.strip()
                state["pending_role"]=None
                if not state["query"]:st.warning("Enter a job title to see suggested occupations.")
            selected=None
            if state["query"]:
                try:
                    with st.spinner("Finding related occupations…"):
                        result=matches(state["query"])
                    result=result[result.code.isin(cat.index)].drop_duplicates("code")
                except Exception:
                    st.warning("Occupation search is unavailable. Refine your title or browse the catalogue below.")
                    result=pd.DataFrame(columns=["code","title","matched_by"])
                if not result.empty:
                    codes=result.code.tolist()
                    reason=result.set_index("code").matched_by.to_dict()
                    selected=st.radio("Suggested matches",codes,
                        index=codes.index(state["role"]) if state["role"] in codes else None,
                        key=wk("match_"+hashlib.sha256(state["query"].encode()).hexdigest()[:10]),
                        format_func=lambda c:role_label(c)+( " · exact title or alias" if reason.get(c)=="Exact title or alias" else ""),
                        help="The suggestions are ranked by the occupation matcher. Select the role that best describes your work, not necessarily the first.")
                else:st.info("No suggested match was found. Browse the full occupation catalogue.")
            with st.expander("Browse all occupations",expanded=not bool(state["query"])):
                browse=st.selectbox("Search the occupation catalogue",cat.index.tolist(),index=None,
                    format_func=role_label,placeholder="Search by occupation title",key=wk("browse_current"))
                if browse:
                    description=cat.loc[browse].get("description","")
                    if pd.notna(description) and description:st.write(str(description))
                    button(f"Use {role_label(browse)}",wk("use_browse"),callback=request_role,args=(browse,),type="secondary")
            if selected:
                ref=cat.loc[selected]
                st.markdown(f"**{esc(role_label(selected))}**")
                desc=ref.get("description","")
                if pd.notna(desc) and desc:st.write(str(desc))
                st.caption(f"Occupation reference: {selected}")
                button("Continue with this occupation",wk("confirm_role"),type="primary",callback=request_role,args=(selected,))
            if state["pending_role"]:
                p=state["pending_role"]
                st.warning(f"Switch from {role_label(state['role'])} to {role_label(p)}? Your saved workload, skill profile and selected career will reset.")
                c1,c2=st.columns(2)
                with c1:button("Keep current role",wk("cancel_switch"),callback=cancel_switch)
                with c2:button("Switch occupation",wk("switch_role"),type="primary",callback=commit_role,args=(p,))
            if state["role"] and not state["pending_role"]:
                button("Return to saved assessment",wk("resume"),callback=go,args=("AI exposure",))
    with right:
        with st.container(border=True):
            st.subheader("What you'll get")
            rich('<div class="fp-search-guide"><b>AI exposure</b><span class="fp-mini">A task-level assessment and an evidence-based outlook where available.</span></div>'
                 '<div class="fp-search-guide"><b>Career options</b><span class="fp-mini">Compare transferable skills and occupational exposure.</span></div>'
                 '<div class="fp-search-guide"><b>Transition roadmap</b><span class="fp-mini">Plan practical next steps, learning and experience.</span></div>')
        st.caption("The occupation catalogue is U.S. O*NET based. Your local job title, requirements and pay may differ.")
        with st.expander("How is my occupation matched?"):
            st.write("The app compares your title to reference occupation names and aliases using the existing title matcher. Similar titles may have different responsibilities, so choose using the description.")

# ---- Timing model output: no inference or adoption assumptions --------------
TIMING_FILE=Path(__file__).resolve().parent/"reports"/"timing_forecasts.json"
@st.cache_data(show_spinner=False)
def read_timing_file(path,modified_ns):
    with open(path,encoding="utf-8") as f:p=json.load(f)
    if p.get("schema_version")!=1 or p.get("target")!="collaboration_bucket_automation_pct" or p.get("unit")!="percent" or p.get("status") not in {"ready","not_ready"}:
        raise ValueError("Unsupported forecast export.")
    return p

def timing_data(code):
    if not TIMING_FILE.is_file():return "missing",None
    try:
        p=read_timing_file(str(TIMING_FILE),TIMING_FILE.stat().st_mtime_ns)
        exp=p["experiment"]
        role=p["roles"].get(str(code))
        if role is None:return "unmatched",None
        as_of=pd.Timestamp(p["as_of"])
        hist=pd.DataFrame(role["history"],columns=["month","value"])
        hist["month"]=pd.to_datetime(hist["month"],errors="raise")
        hist["value"]=pd.to_numeric(hist["value"],errors="raise")
        if hist.empty or hist.month.isna().any() or hist.month.duplicated().any() or not hist.value.between(0,100).all() or (hist.month>as_of).any():
            raise ValueError("Invalid observation history.")
        hist=hist.sort_values("month").tail(18)
        fc=pd.DataFrame(role["forecasts"],columns=["month","horizon","p10","p50","p90"])
        fc["month"]=pd.to_datetime(fc.month,errors="raise")
        for c in ["horizon","p10","p50","p90"]:fc[c]=pd.to_numeric(fc[c],errors="raise")
        passed=p["status"]=="ready" and bool(exp.get("overall_gate_passed",False))
        fc=fc[fc.horizon.isin(exp.get("approved_horizons",[]))].sort_values("horizon") if passed else fc.iloc[0:0]
        if not fc.empty:
            if (not fc.horizon.isin(range(1,7)).all() or fc.horizon.duplicated().any() or fc.month.isna().any() or
                not all(fc[k].between(0,100).all() for k in ("p10","p50","p90")) or
                not (fc.p10<=fc.p50).all() or not (fc.p50<=fc.p90).all() or
                list(fc.month)!=[as_of+pd.DateOffset(months=int(h)) for h in fc.horizon]):
                raise ValueError("Invalid forecast values.")
        status="ready" if not fc.empty else "unapproved" if not passed else "history_only"
        return status,(as_of,hist,fc,exp,p.get("source",{}))
    except (OSError,ValueError,KeyError,TypeError,AttributeError,OverflowError):
        return "invalid",None

def timing_chart(hist,fc):
    base_x=alt.X("month:T",title=None,axis=alt.Axis(format="%b %y",labelAngle=-35,tickCount=6,labelColor="#4C625D"))
    base_y=alt.Y("value:Q",title="Automation share (%)",scale=alt.Scale(domain=[0,100]),axis=alt.Axis(gridColor="#E7EEE8",labelColor="#4C625D"))
    obs=alt.Chart(hist).mark_point(color="#146C59",filled=True,size=60,shape="circle").encode(
        x=base_x,y=base_y,tooltip=[alt.Tooltip("month:T",title="Observation",format="%B %Y"),alt.Tooltip("value:Q",title="Observed share (%)",format=".1f")])
    chart=obs
    if not fc.empty:
        intervals=alt.Chart(fc).mark_rule(color="#98531E",strokeWidth=2.3,opacity=.75).encode(x=base_x,
            y=alt.Y("p10:Q",title="Automation share (%)",scale=alt.Scale(domain=[0,100])),y2="p90:Q")
        points=alt.Chart(fc).mark_point(color="#98531E",filled=True,size=95,shape="diamond").encode(x=base_x,
            y=alt.Y("p50:Q",title="Automation share (%)",scale=alt.Scale(domain=[0,100])),
            tooltip=[alt.Tooltip("month:T",title="Forecast month",format="%B %Y"),
                alt.Tooltip("p50:Q",title="Median prediction (%)",format=".1f"),
                alt.Tooltip("p10:Q",title="Lower prediction (%)",format=".1f"),
                alt.Tooltip("p90:Q",title="Upper prediction (%)",format=".1f")])
        chart=obs+intervals+points
    return chart.properties(height=250).configure_view(stroke=None).configure_axis(labelFontSize=12,titleFontSize=12)

def render_timing(code):
    st.subheader("AI automation outlook")
    st.write("How frequently AI interactions related to this occupation are classified as automation, and how that may evolve.")
    callout("This is a forecast of Claude usage, not the percentage of your job that will be automated or the probability of losing it.")
    status,data=timing_data(code)
    if data is None:
        messages={
            "missing":("No forecast published yet","You can still review exposure and career options. Forecasts appear once validated results are published."),
            "unmatched":("No occupation-level timing data","This exact occupation has no matching published timing history. We will not substitute another occupation."),
            "invalid":("Timing data temporarily unavailable","The published results could not be read. You can continue to career options while the app owner resolves the export.")}
        title,description=messages[status]
        st.info(f"**{title}.** {description}")
        with st.expander("Why might a forecast be unavailable?"):
            st.write("An occupation needs at least 12 recent consecutive published monthly observations. The trained model must also pass the chronological evaluation. A missing forecast does not indicate zero exposure or low risk.")
        return
    as_of,hist,fc,exp,source=data
    last=hist.iloc[-1]
    metrics=st.columns(2,gap="medium")
    with metrics[0]:kpi(f"Last observation · {last['month']:%b %Y}",f"{last.value:.1f}%","Classified Claude automation share")
    with metrics[1]:
        if status=="ready":
            far=fc.iloc[-1];delta=far.p50-last.value
            kpi(f"Projection · {far['month']:%b %Y}",f"{far.p50:.1f}%",f"{delta:+.1f} percentage points vs last observation")
        else:kpi("Model forecast","Not available","No released prediction for this role")
    if status=="unapproved":
        st.info("**Historical data only.** The trained model did not qualify for release. No prediction is displayed.")
    elif status=="history_only":
        st.info("**Historical data only.** This occupation lacks enough recent published history for a released forecast.")
    elif status=="ready":
        far=fc.iloc[-1]
        st.caption(f"Latest released forecast range: {far.p10:.1f}%–{far.p90:.1f}% for {far['month']:%B %Y}. The range expresses model uncertainty, not a guaranteed outcome.")
    st.altair_chart(timing_chart(hist,fc),width="stretch",theme=None)
    st.caption("● Green circles: published observations.  ◆ Brown diamonds and vertical ranges: model projections." if not fc.empty else "● Green circles: published observations. Unpublished months are omitted, not zero.")
    st.caption(f"Source: Anthropic Economic Index, global Claude Chat/Cowork · data through {as_of:%B %Y}.")
    with st.expander("Forecast details and reliability",expanded=False):
        if not fc.empty:
            table=fc.assign(Month=fc.month.dt.strftime("%b %Y"),Prediction=fc.p50.map(lambda v:f"{v:.1f}%"),
                Range=[f"{r.p10:.1f}%–{r.p90:.1f}%" for r in fc.itertuples()])
            st.dataframe(table[["Month","Prediction","Range"]],hide_index=True,width="stretch")
            st.write(f"Released model: **{exp.get('selected_trained_model','Not recorded')}**")
            mae=exp.get("test_mae")
            if isinstance(mae,(int,float)) and np.isfinite(mae):st.write(f"Average absolute error on unseen test observations: **{mae:.2f} percentage points**.")
            coverage=exp.get("test_interval_coverage80")
            if isinstance(coverage,(int,float)) and np.isfinite(coverage):
                st.write(f"The nominal 80% prediction intervals covered {100*coverage:.1f}% of recorded test outcomes.")
            st.caption("The range is a nominal P10–P90 prediction interval; it is not an individual employment-risk estimate.")
        st.write("The model uses historical monthly Claude interactions classified as automation or augmentation. The denominator excludes unclassified interactions. Platform sampling and user mix can change; these are not economy-wide employment statistics.")
        st.markdown("[Source documentation](https://huggingface.co/datasets/Anthropic/EconomicIndex) · [Forecasting model](https://huggingface.co/amazon/chronos-2)")

# ---- 2. Exposure and optional workload --------------------------------------
def workload_editor(code):
    if not state["week_editing"]:
        row1,row2=st.columns([1,1],gap="small")
        with row1:button("Edit tasks or hours",wk("edit_week"),callback=open_week_editor)
        with row2:
            if state["previous_week"]:button("Undo last change",wk("undo_week"),callback=undo_week)
        return
    with st.container(border=True):
        st.subheader("Edit your work week")
        st.caption("Your draft does not change the saved assessment until you select Apply changes. Returning to this step preserves the draft.")
        l,r=st.columns([1,1],gap="medium")
        with l:
            total=st.number_input("Suggested weekly hours",1,168,max(1,min(168,round(saved_hours() or 40))),
                                  key=wk(f"suggest_hours_{code}"))
        with r:
            st.write("")
            button("Load suggested tasks",wk(f"stage_{code}"),callback=stage_suggested,args=(total,))
        base=state["week_edit_base"] if state["week_edit_base"] is not None else empty_week()
        draft=st.data_editor(base,key=wk(f"week_{code}_{state['week_revision']}"),hide_index=True,num_rows="dynamic",width="stretch",
            column_config={"task":st.column_config.TextColumn("Task or responsibility",required=True,width="large"),
                "hours":st.column_config.NumberColumn("Hours/week",min_value=0.0,max_value=168.0,step=.1,format="%.1f",required=True)})
        state["week_draft"]=draft.copy()
        state["week_dirty"]=not draft.reset_index(drop=True).equals(state["week"].reset_index(drop=True) if state["week"] is not None else empty_week())
        clean,total,error=validate_week(draft)
        if error:st.warning(f"Draft total: {total:g} hours/week. {error}")
        else:st.caption(f"Draft total: {total:g} hours/week · {int((clean.hours>0).sum())} tasks with time assigned")
        x,y=st.columns(2)
        with x:button("Discard draft",wk("discard_week"),callback=discard_week)
        with y:
            if button("Apply changes",wk("apply_week"),type="primary",disabled=bool(error)):
                save_workweek(draft)


def task_extremes(scored):
    """Return up to five distinct tasks from either end of the saved scores.

    Keep the same task out of opposite lists. A tie across the middle
    belongs on one side only. Full scores remain in the expanded table.
    """
    tasks = scored.loc[scored.hours.gt(0) & scored.score.notna()].copy()
    tasks = tasks.sort_values(["score", "hours", "task"],
                              ascending=[True, False, True]).reset_index(drop=True)
    if len(tasks) < 2 or tasks.score.nunique() == 1:
        return tasks.head(5), tasks.iloc[:0]
    # Pick the closest score break to the midpoint for a short work week.
    # Each list is limited to five, even for much larger task inventories.
    breaks = np.flatnonzero(tasks.score.to_numpy()[1:] != tasks.score.to_numpy()[:-1]) + 1
    cut = min(breaks, key=lambda n: abs(2 * n - len(tasks)))
    low = tasks.iloc[:cut].head(5)
    high = tasks.iloc[cut:].sort_values(["score", "hours", "task"],
                                       ascending=[False, False, True]).head(5)
    return high, low


def show_task_rows(rows):
    for row in rows.itertuples():
        score = min(100, max(0, float(row.score) * 100))
        color = "#98531E" if score >= 75 else "#146C59"
        rich(f'<div class="fp-bar-item"><div class="fp-bar-label">'
             f'<span>{esc(row.task)}</span><b>{score:.1f}/100</b></div>'
             f'<div class="fp-bar-track" aria-hidden="true">'
             f'<div style="width:{score:.2f}%;background:{color}"></div></div>'
             f'<span class="fp-mini">{row.hours:.1f} hours/week · {esc(row.source)}</span></div>')


def render_task_rankings(scored):
    high, low = task_extremes(scored)
    if high.empty:
        return
    if low.empty:
        # A single scored task or identical scores cannot support a comparison.
        with st.container(border=True):
            st.subheader("Task exposure")
            st.caption("Only one task has time assigned." if len(scored) == 1 else
                       "All assessed tasks have the same exposure score.")
            show_task_rows(high)
    else:
        most_column, least_column = st.columns(2, gap="medium")
        for column, title, rows, order in (
            (most_column, "Tasks most exposed to AI", high, "highest"),
            (least_column, "Tasks least exposed to AI", low, "lowest"),
        ):
            with column:
                with st.container(border=True):
                    st.subheader(title)
                    st.caption(f"Ranked from the {order} score in your work week.")
                    show_task_rows(rows)
    with st.expander("All task exposure scores"):
        full = scored.assign(exposure=(100 * scored.score).round(1)).sort_values(
            ["score", "hours"], ascending=[False, False])
        st.dataframe(full[["task", "hours", "exposure", "source"]], hide_index=True,
                     width="stretch", column_config={
                         "task": "Task",
                         "hours": st.column_config.NumberColumn("Hours/week", format="%.1f"),
                         "exposure": st.column_config.NumberColumn("Exposure /100", format="%.1f"),
                         "source": "Source"})
        st.caption("Hours reflect your saved work week. Scores estimate how much AI could change task execution.")

def exposure_page():
    code=state["role"];ref=cat.loc[code]
    headline("Understand your AI exposure",f"See how AI may change the work of a {role_label(code)}, then explore alternative careers.")
    left,right=st.columns([1.5,1],gap="medium")
    with left:callout("Exposure scores describe task susceptibility to AI. They are not percentages of jobs lost or replacement probabilities.")
    with right:button("Explore career options",wk("career_top"),type="primary",callback=go,args=("Career options",))
    c1,c2,c3=st.columns(3,gap="medium")
    with c1:kpi("Occupation exposure index",score_label(ref.get("exposure")),"Published reference · MIT-WAL")
    with c2:kpi("Your task exposure index",score_label(state["weighted"]),"Hours-weighted task estimate" if state["weighted"] is not None else "Add a workload to calculate")
    with c3:kpi("Saved weekly workload",f"{saved_hours():g} h" if state["week"] is not None and not state["week"].empty else "Not added",state["week_kind"]+" · "+str(len(state["scored"]) if state["scored"] is not None else 0)+" assessed tasks")
    # Workload is optional: the saved suggested assessment is usable as-is.
    with st.container(border=True):
        st.subheader("Your work week")
        if state["week"] is not None and not state["week"].empty:
            st.write(f"{saved_hours():g} hours across {int((state['week'].hours>0).sum())} tasks. "+("We started with equal time across reference tasks. You can keep this suggestion." if state["week_kind"]=="Suggested" else "Your personalized hours are being used."))
            with st.expander("See the saved task list"):
                st.dataframe(state["week"].rename(columns={"task":"Task","hours":"Hours/week"}),hide_index=True,width="stretch")
        else:st.write("No reference workload could be prepared. Add tasks if you want a personal score, or continue without it.")
        workload_editor(code)
    if state["scored"] is not None and not state["scored"].empty:
        render_task_rankings(state["scored"])
    with st.container(border=True):
        render_timing(code)
    with st.expander("How to interpret the evidence"):
        st.write("The published occupational index and the hours-weighted personal task index measure different things. The personal index uses reference task scores and the existing model for new descriptions. A score of 65/100 does not mean a 65% chance of redundancy.")
        observed=ref.get("observed_exposure")
        if pd.notna(observed):
            st.caption(f"Separate Anthropic observed-exposure context: {float(observed):.3f} for {ref.get('usage_group','its occupational group')}. This is not the monthly automation forecast.")
        else:st.caption("The separate Anthropic occupation-group exposure metric is unavailable for this role.")
        st.markdown("[O*NET occupation information](https://www.onetonline.org/) · [Anthropic data](https://huggingface.co/datasets/Anthropic/EconomicIndex)")
    l,r=st.columns(2)
    with l:button("Back to occupation",wk("exposure_back"),callback=go,args=("Occupation",))
    with r:button("Explore career options",wk("career_bottom"),type="primary",callback=go,args=("Career options",))

# ---- 3. Career alternatives --------------------------------------------------
def reset_skill_profile(code):
    state["skills"]=list(role_skills(a,code))
    state["skill_source"]="Occupation profile"
    S.pop(wk(f"skills_{code}"),None)
    notice("Typical occupation skills restored. Career matches have been refreshed.")
def clear_filters():
    state.update(lower_only=False,sort="Best overall match",career_query="",career_limit=6)
    for key,value in ((wk("lower"),False),(wk("sort"),"Best overall match"),(wk("career_query"),"")):S[key]=value

def career_page():
    code=state["role"]
    headline("Explore your next career","Compare alternatives using transferable skills, occupation similarity and published AI exposure. Select a role for its transition plan.")
    with st.container(border=True):
        st.subheader("Your comparison profile")
        left,right=st.columns([1.5,1],gap="medium")
        with left:
            st.write(f"**Current role:** {role_label(code)}")
            st.write(f"**Published exposure:** {score_label(cat.loc[code,'exposure'])}")
        with right:
            st.write(f"**Skills used:** {len(state['skills'])}")
            st.caption("Typical occupation skills, not verified personal skills" if state["skill_source"]=="Occupation profile" else "Your self-reported skills")
        with st.expander("Review or personalize skills (optional)",expanded=not bool(state["skills"])):
            opts=sorted(a["skills"].skill.dropna().unique().tolist())
            with st.form(wk(f"skills_form_{code}"),border=False):
                chosen=st.multiselect("Skills you can demonstrate",opts,
                    default=[s for s in state["skills"] if s in opts],key=wk(f"skills_{code}"))
                save=st.form_submit_button("Apply skill profile",type="primary")
            if save:
                if not chosen:st.warning("Select at least one skill to rank careers, or restore the occupation profile.")
                else:
                    state["skills"]=list(chosen);state["skill_source"]="Self-reported skills"
                    notice("Skill profile saved. Career results and the transition plan have been refreshed.")
                    st.rerun()
            button("Restore typical skills",wk("restore_skills"),callback=reset_skill_profile,args=(code,))
            st.caption("Changes affect career matching, not the exposure or timing forecast.")
    if not state["skills"]:
        st.info("Choose at least one skill in the profile section to generate matched alternatives. Your exposure assessment is still available.")
        button("Back to AI exposure",wk("career_no_skills"),callback=go,args=("AI exposure",))
        return
    st.subheader("Recommended alternatives")
    st.caption("Transition match is a relative ranking score, not a prediction of employment or hiring success.")
    try:
        with st.spinner("Comparing occupation profiles…"):
            all_ranks=recommended_careers(a,code,state["skills"],False)
    except Exception:
        st.warning("Career matching is currently unavailable. Review your skills or try again later.")
        button("Back to AI exposure",wk("career_error_back"),callback=go,args=("AI exposure",))
        return
    if all_ranks.empty:
        st.info("No comparable occupation is available for this profile.")
        button("Back to AI exposure",wk("career_empty_back"),callback=go,args=("AI exposure",))
        return
    with st.container(border=True):
        c1,c2=st.columns([1.3,1],gap="medium")
        with c1:
            query=st.text_input("Find a career in the results",value=state["career_query"],placeholder="Search role names",key=wk("career_query"))
        with c2:
            orders=["Best overall match","Lowest AI exposure","Most skills matched"]
            order=st.selectbox("Sort by",orders,index=orders.index(state["sort"]) if state["sort"] in orders else 0,key=wk("sort"))
        lower=st.checkbox("Only careers with lower AI exposure than my current role",value=state["lower_only"],key=wk("lower"))
    state.update(lower_only=lower,sort=order,career_query=query)
    ranking=all_ranks.copy()
    if lower:ranking=ranking[ranking["change"]<0]
    if query.strip():
        ranking=ranking[ranking.role.str.contains(query.strip(),case=False,regex=False,na=False) | ranking.code.str.contains(query.strip(),case=False,regex=False,na=False)]
    if order=="Lowest AI exposure":ranking=ranking.sort_values(["exposure","fit","role"],ascending=[True,False,True])
    elif order=="Most skills matched":ranking=ranking.sort_values(["skill_overlap","fit","role"],ascending=[False,False,True])
    else:ranking=ranking.sort_values(["fit","role"],ascending=[False,True])
    st.caption(f"{len(ranking)} of {len(all_ranks)} alternatives · sorted by {order.lower()}")
    if ranking.empty:
        st.info("No careers match both your search and filters. Clear filters to return to the recommendations.")
        x,y=st.columns(2)
        with x:button("Clear filters",wk("clear_empty"),type="primary",callback=clear_filters)
        with y:button("Back to AI exposure",wk("empty_back"),callback=go,args=("AI exposure",))
        return
    if lower or query.strip():
        button("Clear filters",wk("clear_filter"),callback=clear_filters)
    shown=ranking.head(state["career_limit"])
    for i in range(0,len(shown),2):
        cols=st.columns(2,gap="medium")
        for col,role in zip(cols,shown.iloc[i:i+2].itertuples()):
            with col:
                with st.container(border=True):
                    gap=list(role.skills_to_check)
                    diff=f"{abs(role.change):.1f} pts {'lower' if role.change<0 else 'higher'} than current" if abs(role.change)>=.05 else "Similar exposure"
                    css="good" if role.change<0 else "neutral"
                    rich(f'<div class="fp-role">{esc(role.role)}</div>'
                         f'<div class="fp-role-meta"><div class="fp-role-fit">{role.fit:.0f}<span> /100 match</span></div>'
                         f'<span class="fp-tag {css}">{esc(diff)}</span></div>'+meter(role.fit)+
                         f'<div class="fp-role-stats"><div><b>{role.match_count}/{role.skills_reviewed}</b><span>Leading skills matched</span></div>'
                         f'<div><b>{100*role.exposure:.1f}/100</b><span>AI exposure index</span></div></div>'
                         f'<div class="fp-gap"><strong>Skills to check:</strong> {esc(", ".join(gap[:2])+(" and "+str(len(gap)-2)+" more" if len(gap)>2 else "") if gap else "No broad skill gaps; verify role-specific requirements.")}</div>')
                    button(f"Plan move to {role.role}",wk(f"target_{role.code}"),type="secondary",callback=choose_target,args=(role.code,))
    if len(shown)<len(ranking):
        def show_more():state["career_limit"]+=6
        button(f"Show {min(6,len(ranking)-len(shown))} more careers",wk("more_roles"),callback=show_more)
    with st.expander("Compare all matching alternatives in a table"):
        tab=ranking[["role","match_count","skills_reviewed","exposure","fit","change"]].copy()
        tab.exposure=(100*tab.exposure).round(1);tab.fit=tab.fit.round(1);tab.change=tab.change.round(1)
        st.dataframe(tab.rename(columns={"role":"Occupation","match_count":"Matching skills","skills_reviewed":"Skills reviewed",
                     "exposure":"Exposure /100","fit":"Match /100","change":"Exposure change (pts)"}),hide_index=True,width="stretch")
        browse=st.selectbox("Select a career to plan",ranking.code.tolist(),index=None,format_func=role_label,
                    key=wk(f"browse_target_{code}"),placeholder="Choose an occupation")
        if browse:button(f"Plan move to {role_label(browse)}",wk("browse_plan"),type="primary",callback=choose_target,args=(browse,))
    with st.expander("How the match score works"):
        st.write("The unchanged ranking combines skill overlap (50%), occupation relatedness (30%) and lower exposure (20%). Relatedness uses the occupation matcher and broad job-family membership.")
        st.caption("It does not evaluate salary, local demand, licensing, education, prior experience or your chance of being hired. Check real job requirements before deciding.")
    button("Back to AI exposure",wk("career_back"),callback=go,args=("AI exposure",))

# ---- 4. Practical roadmap and session checklist -----------------------------
def update_completion(plan_id,stage_id,widget_key):
    completed=state["completed"].setdefault(plan_id,{})
    completed[stage_id]=bool(S[widget_key])

def roadmap_page():
    code,target=state["role"],state["target"]
    try:
        ranking=recommended_careers(a,code,state["skills"],False)
        found=ranking.loc[ranking.code.eq(target)]
        if found.empty:raise ValueError("Target unavailable")
        role=found.iloc[0]
    except Exception:
        st.warning("The selected career can no longer be matched with your profile. Select another career or review your skills.")
        button("Return to career options",wk("roadmap_unavailable"),callback=go,args=("Career options",),type="primary")
        return
    headline(f"Plan your move to {role['role']}","Use this initial transition plan to test the opportunity, build relevant skills and gather evidence of readiness.")
    c1,c2,c3=st.columns(3,gap="medium")
    with c1:kpi("Skills matched",f"{role.match_count}/{role.skills_reviewed}",state["skill_source"])
    with c2:kpi("Target exposure index",f"{100*role.exposure:.1f}/100",f"{role.change:+.1f} pts vs current occupation")
    with c3:kpi("Transition match",f"{role.fit:.0f}/100","Ranking score, not hiring probability")
    with st.container(border=True):
        st.subheader("Your plan settings")
        left,right=st.columns(2,gap="medium")
        with left:hours=st.number_input("Hours available per week",1,60,int(state["hours"]),key=wk("study_hours"))
        with right:location=st.text_input("Target job market (optional)",value=state["location"],placeholder="e.g. Singapore, Paris",max_chars=100,key=wk("market"))
        state["hours"]=int(hours);state["location"]=location
        if role.skills_to_check:st.write("**Skills to verify or develop:** "+", ".join(role.skills_to_check))
        else:st.write("Your broad skills overlap. Verify role-specific expertise, credentials and entry requirements.")
    market=location.strip() or "your local market"
    roadmap=transition_roadmap(a,role,hours,market)
    total=int(roadmap.hours.sum());duration=math.ceil(total/hours)
    plan_str=json.dumps([code,target,sorted(state["skills"]),market.casefold()],ensure_ascii=False)
    plan_id=hashlib.sha256(plan_str.encode()).hexdigest()[:14]
    completed=state["completed"].setdefault(plan_id,{})
    stages=[hashlib.sha256((str(i)+str(r.focus)).encode()).hexdigest()[:12] for i,r in enumerate(roadmap.itertuples())]
    done=sum(bool(completed.get(s,False)) for s in stages)
    st.subheader("Your transition plan")
    l,r=st.columns(2,gap="medium")
    with l:kpi("Estimated effort",f"{total}h","Planning, learning and experience-building")
    with r:kpi("Initial planning sprint",f"{duration} weeks",f"At {hours} hours per week")
    callout("This is an estimated planning sprint, not a predicted qualification date. Real training, credentials and hiring can take longer.")
    st.write(f"**{done} of {len(stages)} actions completed**")
    st.progress(done/max(1,len(stages)))
    next_idx=next((i for i,s in enumerate(stages) if not completed.get(s,False)),None)
    if next_idx is None:st.success("All checklist actions are marked complete. Verify readiness against real vacancies before applying.")
    else:
        item=roadmap.iloc[next_idx]
        callout(f"Next action · {item.focus}: {item.deliverable}")
    st.caption("The checklist is retained for this session. Download the plan to keep your progress outside the app.")
    export=roadmap.copy()
    export.insert(0,"current_occupation",role_label(code))
    export.insert(1,"target_occupation",str(role["role"]))
    export.insert(2,"target_market",market)
    export.insert(3,"hours_per_week",int(hours))
    export["completed"]=[bool(completed.get(s,False)) for s in stages]
    st.download_button("Download roadmap & progress (CSV)",export.to_csv(index=False).encode("utf-8"),file_name="futureproof_roadmap.csv",mime="text/csv",type="primary",width="stretch",key=wk("roadmap_download"))
    for i,(row,stage_id) in enumerate(zip(roadmap.itertuples(),stages)):
        with st.container(border=True):
            rich(f'<div class="fp-timeline-meta">Week {esc(row.weeks)} · {row.hours:g} hours estimated</div>'
                 f'<div class="fp-timeline-title">{esc(row.focus)}</div>')
            st.write(row.deliverable)
            if row.url:st.link_button(f"Open {row.resource}",row.url)
            else:st.caption(f"Deliverable: {row.resource}")
            widget_key=wk(f"done_{plan_id}_{stage_id}")
            st.checkbox(f"Mark action complete: {row.focus}",value=bool(completed.get(stage_id,False)),
                        key=widget_key,on_change=update_completion,args=(plan_id,stage_id,widget_key))
    st.caption("Before committing to a move, verify vacancies, local work authorization, credentials, experience, actual course costs and time requirements.")
    button("Compare other careers",wk("roadmap_back"),callback=go,args=("Career options",))

{"Occupation":occupation_page,"AI exposure":exposure_page,"Career options":career_page,"Roadmap":roadmap_page}[state["page"]]()
with st.expander("About FutureProof AI"):
    st.write("FutureProof supports career exploration using O*NET occupational profiles, MIT-WAL AI exposure scores, the existing task-exposure and occupation-matching models, and Anthropic Economic Index observations. Forecasts are released only after offline evaluation.")
    st.caption("This is decision support, not a job-loss prediction, personalized hiring recommendation or qualification guarantee. Your selections remain in the current session unless you download a roadmap.")
    st.markdown("[O*NET](https://www.onetonline.org/) · [Anthropic Economic Index](https://huggingface.co/datasets/Anthropic/EconomicIndex)")
rich('<footer class="fp-footer">FutureProof AI · Evidence-based career exploration</footer>')

# Run after the destination content has been sent to the browser.
reset_scroll_on_navigation()
