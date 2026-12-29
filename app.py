"""FutureProof AI | Version 4 — model-based timing
Drop-in Streamlit interface. Uses the existing exported runtime, data and
checkpoints plus offline forecasts. No new timing model training or downloads are introduced.
"""
import html
import json
from pathlib import Path
import altair as alt
import math
import numpy as np
import pandas as pd
import streamlit as st

from runtime import load_assets, search_roles, assess, role_skills, compare, LEARN

st.set_page_config(page_title="FutureProof AI", page_icon="🧭", layout="wide", initial_sidebar_state="collapsed")

# The page uses Streamlit's native controls. CSS sets the visual hierarchy and
# spacing; the matching .streamlit/config.toml sets the theme for widgets.
STYLE = """
<style>
:root {
    --paper: #F6F7F3; --white: #FFFFFF; --ink: #123D3A;
    --muted: #536964; --accent: #117B66; --mint: #E4F1E8;
    --edge: #DDE5DF; --warm: #AF6936;
}
[data-testid="stAppViewContainer"] {background:var(--paper);}
[data-testid="stHeader"] {background:rgba(246,247,243,.97);}
[data-testid="stMainBlockContainer"], .block-container {max-width:1160px;padding:2.4rem 2.2rem 4rem;}
h1,h2,h3,h4 {color:var(--ink);letter-spacing:-.035em;}
[data-testid="stVerticalBlockBorderWrapper"] {
    border-color:var(--edge)!important;border-radius:16px!important;background:white;
}
.stButton button, .stDownloadButton button, [data-testid="stLinkButton"] a {
    border-radius:10px;font-weight:600;min-height:42px;
}
.stButton button[kind="secondary"],.stDownloadButton button {border-color:#C9D7CF;color:var(--ink);background:#fff;}
[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input {border-radius:8px;}
[data-testid="stExpander"] details {border-color:var(--edge);border-radius:12px;background:#fff;}
.fp-brand {display:flex;align-items:center;gap:11px;margin-bottom:1.35rem;}
.fp-mark {display:flex;align-items:center;justify-content:center;background:var(--ink);
  color:#E6F4E9;width:36px;height:36px;border-radius:11px;font-size:19px;font-weight:800;}
.fp-wordmark {color:var(--ink);font-size:21px;font-weight:760;letter-spacing:-.6px;line-height:1.05;}
.fp-mast {font-size:12px;color:var(--muted);margin-top:4px;}
.fp-intro {margin:.6rem 0 1.25rem; padding:1.7rem 1.9rem;background:var(--ink);color:#fff;border-radius:16px;}
.fp-intro h1 {color:white;font-size:clamp(26px,4vw,40px);line-height:1.13;margin:0 0 .65rem;max-width:900px;}
.fp-intro p {font-size:16px;line-height:1.45;color:#D1E5DC;margin:.15rem 0;}
.fp-profile {font-size:13px;color:var(--muted);margin:.25rem 0 1.0rem;padding:.65rem .8rem;background:#EAF1EB;border-radius:9px;}
.fp-profile strong {color:var(--ink);}
.fp-kpi {background:#fff;border:1px solid var(--edge);border-radius:13px;padding:16px 19px;min-height:116px;}
.fp-kpi-label {color:var(--muted);font-size:13px;font-weight:600;line-height:1.3;}
.fp-kpi-number {font-size:34px;font-weight:750;letter-spacing:-1.5px;color:var(--ink);line-height:1.15;margin:.45rem 0 .25rem;}
.fp-kpi-sub {color:var(--muted);font-size:12px;line-height:1.35;}
.fp-mini {color:var(--muted);font-size:12px;line-height:1.4;}
.fp-rule {border-top:1px solid var(--edge);margin:1rem 0 .75rem;}
.fp-role {font-size:19px;line-height:1.25;letter-spacing:-.4px;font-weight:750;color:var(--ink);
    min-height:2.5em;margin:.1rem 0 .4rem;overflow-wrap:anywhere;}
.fp-role-meta {display:flex;justify-content:space-between;gap:.5rem;align-items:flex-end;margin:.55rem 0 .3rem;}
.fp-role-fit {font-size:31px;font-weight:760;letter-spacing:-1px;color:var(--ink);}
.fp-role-fit span {font-size:12px;color:var(--muted);letter-spacing:0;font-weight:600;}
.fp-tag {font-size:12px;font-weight:650;padding:5px 8px;border-radius:6px;white-space:normal;text-align:right;}
.fp-tag.good {background:#E4F1E8;color:#246449;}
.fp-tag.neutral {background:#F1EFE9;color:#805D3A;}
.fp-meter {height:7px;background:#EEF2EE;border-radius:8px;overflow:hidden;margin:.25rem 0 .9rem;}
.fp-meter>div {height:100%;background:var(--accent);border-radius:8px;}
.fp-role-stats {display:grid;grid-template-columns:1fr 1fr;gap:8px;border-top:1px solid var(--edge);padding:.65rem 0 .15rem;}
.fp-role-stats b {font-size:16px;display:block;color:var(--ink);}
.fp-role-stats span {font-size:12px;display:block;color:var(--muted);}
.fp-bars {padding:.3rem 0 .5rem;}
.fp-bar-item {padding:.60rem 0;border-bottom:1px solid #EDF1ED;}
.fp-bar-label {color:var(--ink);display:flex;align-items:flex-start;gap:10px;justify-content:space-between;font-size:14px;line-height:1.4;}
.fp-bar-label b {white-space:nowrap;}
.fp-bar-track {height:7px;border-radius:10px;background:#E8EDE9;margin:.36rem 0 .2rem;overflow:hidden;}
.fp-bar-track>div {height:100%;border-radius:10px;}
.fp-scenario-value {font-size:27px;font-weight:740;letter-spacing:-.9px;color:var(--ink);margin:.25rem 0;}
.fp-timeline-label {font-size:13px;font-weight:650;color:var(--accent);margin:0 0 .2rem;}
.fp-timeline-title {font-size:18px;font-weight:740;color:var(--ink);line-height:1.25;margin:.15rem 0 .55rem;}
.fp-footer {color:var(--muted);font-size:12px;line-height:1.55;border-top:1px solid var(--edge);padding-top:.8rem;margin-top:1.7rem;}
@media(max-width:700px) {
 [data-testid="stMainBlockContainer"],.block-container {padding:1.2rem 1rem 3rem;}
 .fp-intro {padding:1.15rem 1.05rem;}
 .fp-role {min-height:0;}
 .fp-kpi {min-height:0;padding:12px 14px;}
 .fp-kpi-number {font-size:28px;}
 .fp-role-meta {align-items:center;}
 .st-key-fp_navigation [data-testid="stHorizontalBlock"] {display:flex!important;flex-wrap:wrap!important;gap:8px!important;}
 .st-key-fp_navigation [data-testid="stColumn"] {flex:1 1 calc(50% - 8px)!important;min-width:0!important;}
}
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)

def esc(x):
    return html.escape(str(x), quote=True)

def rich(markup):
    st.markdown(markup, unsafe_allow_html=True)

def headline(title, description):
    rich(f'<section class="fp-intro"><h1>{esc(title)}</h1><p>{esc(description)}</p></section>')

def kpi(label, value, detail=""):
    rich(f'<div class="fp-kpi"><div class="fp-kpi-label">{esc(label)}</div>'
         f'<div class="fp-kpi-number">{esc(value)}</div><div class="fp-kpi-sub">{esc(detail)}</div></div>')

def meter(value, color="#117B66"):
    bounded = min(100.0, max(0.0, float(value)))
    return f'<div class="fp-meter"><div style="width:{bounded:.2f}%;background:{color}"></div></div>'

def short_role(title):
    # Full O*NET names remain available in the occupation picker and export.
    return str(title)

@st.cache_resource(show_spinner="Loading FutureProof models and occupation data…")
def get_assets():
    return load_assets()

try:
    a = get_assets()
except Exception as e:
    st.error("The existing FutureProof model or data files could not be loaded.")
    with st.expander("Technical details"):
        st.code(str(e))
    st.stop()
cat = a["catalog"].set_index("code")

@st.cache_data(show_spinner=False)
def matches(query):
    return search_roles(get_assets(), query)

def role_label(code):
    return f"{cat.loc[code, 'title']} · {code}"

def valid_hours(value):
    return math.isfinite(float(value)) and 0 < float(value) <= 168

# The recommendation and roadmap logic is imported into this file from the
# notebook 05 source export. Existing model/data artifacts are unchanged.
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

# ---------------------------------------------------------------------------
# Durable, session-local workflow state. Widget keys are separate so Streamlit
# can remove widgets when a page is hidden without losing profile decisions.
# ---------------------------------------------------------------------------
PAGES = ["Occupation", "AI exposure", "Career options", "Roadmap"]
S = st.session_state
if "fp_state_v3" not in S:
    S.fp_state_v3 = {
        "page": "Occupation", "query": "", "role": None, "week": None,
        "scored": None, "weighted": None, "week_kind": "Suggested",
        "week_revision": 0, "skills": None, "skill_source": "Occupation profile",
        "target": None, "lower_only": False, "hours": 5, "location": "Singapore",
    }
state = S.fp_state_v3

def go(page):
    if page != "Occupation" and state["role"] is None:
        return
    if page == "Roadmap" and state["target"] is None:
        return
    state["page"] = page

def choose_target(code):
    state["target"] = code
    go("Roadmap")

def choose_role(code):
    """Only reset the profile if the confirmed occupation changes."""
    if state["role"] != code:
        frame = suggested_week(a, code, 40)
        scored, weighted = assess(a, code, list(zip(frame.task, frame.hours)))
        state.update({"role": code, "week": frame, "scored": scored, "weighted": weighted,
                      "week_kind": "Suggested", "week_revision": state["week_revision"]+1,
                      "skills": role_skills(a, code), "skill_source": "Occupation profile",
                      "target": None, "lower_only": False})
    go("AI exposure")

def reset_week(total=40):
    frame = suggested_week(a,state["role"],total)
    scored, weighted = assess(a,state["role"],list(zip(frame.task,frame.hours)))
    state.update({"week":frame,"scored":scored,"weighted":weighted,
                  "week_kind":"Suggested","week_revision":state["week_revision"]+1})

def persist(key, widget_key):
    state[key] = S[widget_key]

# ---------------------------------------------------------------------------
# Header / navigation
# ---------------------------------------------------------------------------
rich('<div class="fp-brand"><div class="fp-mark">F</div><div><div class="fp-wordmark">FutureProof AI</div>'
     '<div class="fp-mast">Career planning in the age of AI</div></div></div>')
with st.container(key="fp_navigation"):
    nav = st.columns(4, gap="small")
    for col, page in zip(nav, PAGES):
        disabled = (page != "Occupation" and state["role"] is None) or (page == "Roadmap" and state["target"] is None)
        col.button(page, key=f"nav_{page}", disabled=disabled, on_click=go, args=(page,),
                   type="primary" if state["page"]==page else "secondary", width="stretch")
if state["role"] is not None:
    code = state["role"]
    rich(f'<div class="fp-profile"><strong>Current occupation</strong> &nbsp; {esc(cat.loc[code,"title"])}'
         f' &nbsp; · &nbsp; {state["week"].hours.sum():.1f} hours/week &nbsp; · &nbsp; '
         f'{esc(state["skill_source"])}</div>')

# ---------------------------------------------------------------------------
# 1. Occupation
# ---------------------------------------------------------------------------
def occupation_page():
    headline("Where are you in your career?",
             "Start with your role. We will suggest the work you do, estimate AI exposure and help you explore career moves.")
    left, right = st.columns([1.55,1], gap="large")
    with left:
        st.subheader("Find your occupation")
        with st.form("occupation_form", border=False):
            q = st.text_input("Current job title", value=state["query"],
                              placeholder="e.g. Project manager, accountant, data analyst")
            find = st.form_submit_button("Find occupation", type="primary", width="stretch")
        if find:
            state["query"] = q.strip()
        if state["query"]:
            try:
                result = matches(state["query"])
            except ValueError as error:
                st.warning(str(error))
                return
            options = list(dict.fromkeys(result.code.tolist()+cat.index.tolist()))
            existing = state["role"]
            default_index = options.index(existing) if existing in options else None
            st.caption("Select the occupation that best matches your actual work.")
            selected = st.selectbox("Occupation", options, index=default_index,
                                    format_func=role_label, placeholder="Choose a suggested role or search the catalogue",
                                    key="occupation_choice_"+state["query"])
            with st.expander("See the top occupation matches"):
                st.dataframe(result[["title","matched_by"]].rename(columns={"title":"Occupation","matched_by":"How it matched"}),
                             hide_index=True,width="stretch")
            if selected is not None:
                desc = cat.loc[selected].get("description","")
                if desc and pd.notna(desc):
                    st.caption(str(desc))
                st.button("Continue to AI exposure", type="primary", width="stretch",
                          key="confirm_occupation", on_click=choose_role, args=(selected,))
    with right:
        with st.container(border=True):
            st.subheader("What you will get")
            st.markdown("**AI exposure**")
            st.caption("A starting work week with task exposure and trained automation forecasts where validated data are available.")
            st.markdown("**Career options**")
            st.caption("A ranked shortlist based on transferable skills, occupational relatedness and lower exposure.")
            st.markdown("**A practical roadmap**")
            st.caption("A personalized starting plan with learning resources, experience-building and career actions.")
        st.caption("The catalogue uses U.S. O*NET occupations. Local roles, pay and qualifications may differ.")

# ---------------------------------------------------------------------------
# 2. AI exposure. No user intervention is required to compute the default.
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Timing forecasts are generated offline by notebook 07 in Google Colab.
# The app never trains or extrapolates this series and never asks for uptake.
# ---------------------------------------------------------------------------
TIMING_FILE = Path(__file__).resolve().parent / "reports" / "timing_forecasts.json"

@st.cache_data(show_spinner=False)
def read_timing_file(path, modified_ns):
    with open(path, encoding="utf-8") as f:
        obj = json.load(f)
    if (obj.get("schema_version") != 1 or
        obj.get("target") != "collaboration_bucket_automation_pct" or
        obj.get("unit") != "percent" or
        obj.get("status") not in {"ready", "not_ready"}):
        raise ValueError("Unsupported timing export schema.")
    return obj

def render_timing(code):
    st.subheader("AI automation outlook")
    st.caption("Forecast of the share of classified Claude interactions related to this occupation that involve automation.")
    if not TIMING_FILE.is_file():
        st.info("Model forecasts are not available yet. Run the timing notebooks in Google Colab and publish the forecast results.")
        return
    try:
        payload = read_timing_file(str(TIMING_FILE), TIMING_FILE.stat().st_mtime_ns)
        experiment = payload["experiment"]
        role = payload["roles"].get(str(code))
        if role is None:
            st.info("No published history matches this exact occupation. A timing forecast is unavailable.")
            return
        as_of = pd.Timestamp(payload["as_of"])
        history = pd.DataFrame(role["history"], columns=["month","value"])
        history["month"] = pd.to_datetime(history["month"], errors="raise")
        history["value"] = pd.to_numeric(history["value"], errors="raise")
        if history.empty or not history["value"].between(0,100).all() or (history["month"] > as_of).any():
            raise ValueError("Invalid history.")
        history = history.sort_values("month").tail(18)
        forecast = pd.DataFrame(role["forecasts"], columns=["month","horizon","p10","p50","p90"])
        forecast["month"] = pd.to_datetime(forecast["month"], errors="raise")
        for c in ["horizon","p10","p50","p90"]:
            forecast[c] = pd.to_numeric(forecast[c], errors="raise")
        if payload["status"] != "ready" or not experiment.get("overall_gate_passed", False):
            forecast = forecast.iloc[0:0]
        else:
            forecast = forecast[forecast["horizon"].isin(experiment["approved_horizons"])].sort_values("horizon")
        if not forecast.empty:
            expected_months = [as_of + pd.DateOffset(months=int(h)) for h in forecast["horizon"]]
            if (not forecast["horizon"].isin(range(1,7)).all() or
                not forecast["p10"].between(0,100).all() or
                not forecast["p50"].between(0,100).all() or
                not forecast["p90"].between(0,100).all() or
                not (forecast["p10"] <= forecast["p50"]).all() or
                not (forecast["p50"] <= forecast["p90"]).all() or
                forecast["horizon"].duplicated().any() or
                list(forecast["month"]) != expected_months):
                raise ValueError("Invalid forecast.")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        st.warning("The timing results could not be read. Replace the export with the original results from notebook 07.")
        return

    last = history.iloc[-1]
    st.metric(f"Last observed · {last['month']:%b %Y}", f"{last['value']:.1f}%")
    obs = alt.Chart(history).mark_point(color="#117B66", filled=True, size=54).encode(
        x=alt.X("month:T", title=None, axis=alt.Axis(format="%b %y", labelAngle=-45, tickCount=6)),
        y=alt.Y("value:Q", title="Automation share (%)", scale=alt.Scale(domain=[0,100])),
        tooltip=[alt.Tooltip("month:T", title="Observed month", format="%b %Y"),
                 alt.Tooltip("value:Q", title="Observed (%)", format=".1f")])
    chart = obs
    if not forecast.empty:
        rules = alt.Chart(forecast).mark_rule(color="#B96C37", strokeWidth=2, opacity=.70).encode(
            x=alt.X("month:T", title=None),
            y=alt.Y("p10:Q", title="Automation share (%)", scale=alt.Scale(domain=[0,100])),
            y2="p90:Q")
        points = alt.Chart(forecast).mark_point(color="#B96C37", filled=True, size=76).encode(
            x=alt.X("month:T", title=None),
            y=alt.Y("p50:Q", title="Automation share (%)", scale=alt.Scale(domain=[0,100])),
            tooltip=[alt.Tooltip("month:T", title="Forecast month", format="%b %Y"),
                     alt.Tooltip("p50:Q", title="Median (%)", format=".1f"),
                     alt.Tooltip("p10:Q", title="P10 (%)", format=".1f"),
                     alt.Tooltip("p90:Q", title="P90 (%)", format=".1f")])
        chart = obs + rules + points
    st.altair_chart(chart.properties(height=235), use_container_width=True)
    if forecast.empty:
        st.caption("Green points: published observations.")
        if payload["status"] == "not_ready" or not experiment.get("overall_gate_passed", False):
            st.info("The trained model did not qualify for release. Only observed data are shown.")
        else:
            st.info("This occupation has insufficient recent published history for a validated forecast.")
    else:
        st.caption("Green: observed · Copper: predicted median and nominal 80% prediction interval (P10–P90). Missing months are not zeros.")
        st.markdown("**Model forecasts**")
        table = forecast.copy()
        table["Month"] = table["month"].dt.strftime("%b %Y")
        table["Median"] = table["p50"].map(lambda v:f"{v:.1f}%")
        table["Prediction range"] = table.apply(lambda r:f"{r.p10:.1f}% – {r.p90:.1f}%",axis=1)
        st.dataframe(table[["Month","Median","Prediction range"]], hide_index=True, width="stretch")
        st.caption(f"Model: {experiment['selected_trained_model']} · Held-out MAE: {experiment['test_mae']:.2f} percentage points.")
    st.caption(f"Data through {as_of:%B %Y} · Global Claude Chat/Cowork, Anthropic Economic Index. "
               "Forecasts describe automation among classified AI interactions, not the share of workers replaced, "
               "hours saved, or the date your job will disappear. Changes in platform sampling may affect the series.")


def exposure_page():
    code = state["role"]
    reference = cat.loc[code]
    headline("How might AI change your work?",
             "See your task exposure and the model-predicted automation outlook. Personalize the workload or continue immediately.")

    st.subheader("Your exposure at a glance")
    col1,col2,col3=st.columns(3,gap="medium")
    with col1:
        kpi("Published occupational exposure",f"{100*reference.exposure:.1f}/100","MIT-WAL reference index")
    with col2:
        kpi("Estimated task exposure",f"{100*state['weighted']:.1f}/100",
            f"{state['week_kind']} work-week allocation")
    with col3:
        kpi("Weekly hours assessed",f"{state['scored'].hours.sum():.1f} h",f"{len(state['scored'])} tasks with positive hours")
    st.caption("Both exposure indices describe the potential for AI to change task execution. They are not probabilities of replacement.")

    st.subheader("Your weekly workload")
    st.write("We suggest a work week with the reference tasks for your selected role. The default uses a 40-hour week and equal time shares across distinct tasks.")
    with st.expander("Review and edit tasks or weekly hours",expanded=False):
        st.caption("Your proposed list is editable. Set irrelevant tasks to zero, remove them, or add your own. Changes apply only when saved.")
        base_hours=st.number_input("Hours in a suggested work week",min_value=1,max_value=168,
                                   value=max(1,min(168,round(float(state["week"].hours.sum())))),step=1,
                                   key=f"reset_total_{code}")
        st.button("Reset to suggested tasks", key="reset_week", on_click=reset_week, args=(base_hours,))
        with st.form("weekly_workload",border=False):
            draft=st.data_editor(state["week"],key=f"week_editor_{code}_{state['week_revision']}",
                                 hide_index=True,num_rows="dynamic",width="stretch",
                                 column_config={"task":st.column_config.TextColumn("Task",required=True),
                                    "hours":st.column_config.NumberColumn("Hours/week",min_value=0.0,max_value=168.0,step=0.1,format="%.1f",required=True)})
            save=st.form_submit_button("Apply workload",type="primary")
        if save:
            draft=draft.dropna(how="all")
            try:
                if draft.empty or draft[["task","hours"]].isna().any().any():
                    raise ValueError("Please complete every task row, or remove unfinished rows.")
                if not valid_hours(draft.hours.sum()):
                    raise ValueError("The total should be more than zero and no more than 168 hours per week.")
                scored,weighted=assess(a,code,list(zip(draft.task,draft.hours)))
                state.update({"week":draft.reset_index(drop=True),"scored":scored,"weighted":weighted,
                              "week_kind":"Personalized","week_revision":state["week_revision"]+1})
                st.rerun()
            except (ValueError,TypeError) as error:
                st.warning(str(error))

    first,second=st.columns([1.3,1],gap="large")
    with first:
        with st.container(border=True):
            st.subheader("Tasks with the greatest exposure")
            ranked=state["scored"].sort_values(["score","hours"],ascending=[False,False]).head(5)
            lines=[]
            for row in ranked.itertuples():
                score=min(100,max(0,float(row.score)*100))
                color="#B96C37" if score>=75 else "#117B66"
                lines.append(f'<div class="fp-bar-item"><div class="fp-bar-label"><span>{esc(row.task)}</span>'
                             f'<b>{score:.0f}/100</b></div><div class="fp-bar-track"><div style="width:{score:.2f}%;background:{color}"></div></div>'
                             f'<span class="fp-mini">{row.hours:.1f} hours/week · {esc(row.source)}</span></div>')
            rich('<div class="fp-bars">'+''.join(lines)+'</div>')
            with st.expander("See exposure scores for every task"):
                full=state["scored"].assign(exposure=(100*state["scored"].score).round(1)).sort_values("score",ascending=False)
                st.dataframe(full[["task","hours","exposure","source"]],hide_index=True,width="stretch",
                             column_config={"task":"Task","hours":st.column_config.NumberColumn("Hours/week",format="%.1f"),
                                            "exposure":st.column_config.NumberColumn("Exposure /100",format="%.1f"),"source":"Source"})
    with second:
        with st.container(border=True):
            render_timing(code)
    with st.expander("Data context"):
        if pd.isna(reference.observed_exposure):
            st.caption("Observed Claude exposure is unavailable for this occupation group.")
        else:
            st.write(f"Anthropic observed exposure: {float(reference.observed_exposure):.3f} for {reference.usage_group}.")
            st.caption("This is separate context from observed Claude activity, mapped to broader occupational groups.")
        st.caption("Reference task scores are used when available. Custom descriptions are scored with your selected exposure model or baseline.")
    back,next_=st.columns([1,1])
    back.button("Back to occupation",on_click=go,args=("Occupation",),key="back_exposure",width="stretch")
    next_.button("Explore alternative careers",type="primary",on_click=go,args=("Career options",),width="stretch",key="continue_exposure")

# ---------------------------------------------------------------------------
# 3. Automatically rank alternative careers; select one card to open roadmap.
# ---------------------------------------------------------------------------
def career_page():
    code=state["role"]
    headline("What could you do next?",
             "Explore careers you could transition towards. The shortlist starts with the typical skills for your current occupation.")
    with st.container(border=True):
        top1,top2=st.columns([1.65,1],gap="medium")
        with top1:
            st.write("**Skill profile**")
            st.caption(" · ".join(state["skills"]))
            st.caption(f"{state['skill_source']} · Review these assumptions before making a career decision.")
        with top2:
            with st.expander("Personalize skill profile"):
                options=sorted(a["skills"].skill.unique())
                with st.form("skills_form",border=False):
                    selected=st.multiselect("Skills you can demonstrate",options,
                                              default=state["skills"],key=f"skills_draft_{code}")
                    submit=st.form_submit_button("Use selected skills",type="primary")
                if submit:
                    if not selected:
                        st.warning("Select at least one skill or keep the occupation profile.")
                    else:
                        state["skills"]=list(selected)
                        state["skill_source"]="Self-reported skills"
                        state["target"]=None
                        st.rerun()
                def restore():
                    state["skills"]=role_skills(a,code)
                    state["skill_source"]="Occupation profile"
                    state["target"]=None
                    if f"skills_draft_{code}" in S:
                        del S[f"skills_draft_{code}"]
                st.button("Restore occupation profile",on_click=restore,key="restore_skills")
    lower=st.checkbox("Only show roles with lower published AI exposure",value=state["lower_only"],key="filter_lower_v3")
    state["lower_only"]=lower
    ranking=recommended_careers(a,code,state["skills"],lower)
    if ranking.empty:
        st.info("No lower-exposure role was found. Clear the filter to show other options.")
        return
    st.subheader("Recommended alternatives")
    st.caption("Select any role to see the required skills and a tailored transition plan.")
    shown=ranking.head(6)
    for j in range(0,len(shown),2):
        cols=st.columns(2,gap="medium")
        for col,role in zip(cols,shown.iloc[j:j+2].itertuples()):
            with col:
                with st.container(border=True):
                    difference=f"{abs(role.change):.1f} pts {'lower' if role.change<0 else 'higher'}" if abs(role.change)>=0.05 else "Similar exposure"
                    style="good" if role.change<0 else "neutral"
                    rich(f'<div class="fp-role">{esc(short_role(role.role))}</div>'
                         f'<div class="fp-role-meta"><div class="fp-role-fit">{role.fit:.0f}<span> /100 fit</span></div>'
                         f'<span class="fp-tag {style}">{esc(difference)}</span></div>'+meter(role.fit)+
                         f'<div class="fp-role-stats"><div><b>{role.match_count}/{role.skills_reviewed}</b><span>Leading skills matched</span></div>'
                         f'<div><b>{100*role.exposure:.1f}/100</b><span>Published AI exposure</span></div></div>')
                    st.button("View transition roadmap",key=f"roadmap_{role.code}",type="secondary",
                              width="stretch",on_click=choose_target,args=(role.code,))
    with st.expander(f"Search all {len(ranking)} ranked alternatives"):
        selected=st.selectbox("Explore another role",ranking.code.tolist(),index=None,
                              format_func=role_label,placeholder="Search for an alternative occupation",key="browse_role_v3")
        if selected:
            st.button("Build this roadmap",type="primary",on_click=choose_target,args=(selected,),key="browse_roadmap_v3")
        shown_table=ranking[["role","match_count","skills_reviewed","exposure","fit"]].copy()
        shown_table["exposure"]=(100*shown_table.exposure).round(1)
        shown_table["fit"]=shown_table.fit.round(1)
        st.dataframe(shown_table.rename(columns={"role":"Occupation","match_count":"Matching skills","skills_reviewed":"Skills reviewed",
                      "exposure":"AI exposure /100","fit":"Fit /100"}),hide_index=True,width="stretch")
    with st.expander("How careers are ranked"):
        st.write("Fit combines skill overlap (50%), occupational relatedness (30%) and lower exposure (20%). Relatedness combines the selected pretrained title matcher with broad O*NET job-family membership.")
        st.caption("This is a transparent comparison heuristic. Salary, demand, education, licensing, experience and actual hiring outcomes are outside the score.")
    st.button("Back to AI exposure",on_click=go,args=("AI exposure",),key="back_careers")

# ---------------------------------------------------------------------------
# 4. Selected role and actionable roadmap.
# ---------------------------------------------------------------------------
def roadmap_page():
    code,target=state["role"],state["target"]
    ranking=recommended_careers(a,code,state["skills"],False)
    found=ranking.loc[ranking.code.eq(target)]
    if found.empty:
        state["target"]=None
        go("Career options")
        st.rerun()
    role=found.iloc[0]
    headline(f"Your roadmap to {role['role']}",
             "Use an initial planning sprint to validate the move, build relevant skills and gain evidence of readiness.")
    cols=st.columns(3,gap="medium")
    with cols[0]:
        kpi("Skills matched",f"{role.match_count}/{role.skills_reviewed}",state["skill_source"])
    with cols[1]:
        kpi("Target role AI exposure",f"{100*role.exposure:.1f}/100",f"{role.change:+.1f} points vs current role")
    with cols[2]:
        kpi("Career fit",f"{role.fit:.0f}/100","Relative ranking heuristic")
    with st.container(border=True):
        st.subheader("Make the roadmap yours")
        left,right=st.columns(2)
        hours=left.number_input("Learning hours per week",1,60,int(state["hours"]),key="study_hours_v3")
        location=right.text_input("Target job market",value=state["location"],key="market_v3")
        state["hours"]=int(hours); state["location"]=location
        if role.skills_to_check:
            st.write("**Skills to verify or develop**")
            st.write(" · ".join(role.skills_to_check))
        else:
            st.write("All ten leading broad skills overlap with your profile. Check task-specific expertise and entry requirements.")
    roadmap=transition_roadmap(a,role,hours,location.strip() or "your local market")
    total=int(roadmap.hours.sum()); duration=math.ceil(total/hours)
    st.subheader("Your transition plan")
    l,r=st.columns([1,1])
    with l:
        kpi("Planning effort",f"{total}h","Illustrative total learning and transition effort")
    with r:
        kpi("Initial sprint",f"{duration} weeks",f"At {hours} hours per week")
    st.caption("Actual qualification, course duration or work experience may take substantially longer. Treat this as your starting plan.")
    for row in roadmap.itertuples():
        with st.container(border=True):
            label,body=st.columns([.26,1],gap="medium")
            with label:
                rich(f'<div class="fp-timeline-label">Week {esc(row.weeks)}</div><div class="fp-scenario-value">{row.hours:g}h</div>')
                st.caption(row.resource)
            with body:
                rich(f'<div class="fp-timeline-title">{esc(row.focus)}</div>')
                st.write(row.deliverable)
                if row.url:
                    st.link_button("Open learning resource",row.url)
    left,right=st.columns(2)
    left.button("Compare other careers",on_click=go,args=("Career options",),key="roadmap_back",width="stretch")
    right.download_button("Download roadmap (CSV)",roadmap.to_csv(index=False).encode("utf-8"),
                          file_name="futureproof_roadmap.csv",mime="text/csv",type="primary",width="stretch")
    st.caption("Before pursuing the role, verify live job openings, work authorization, actual entry requirements and the time and cost of training.")

# Dispatch only the selected page, with guardrails for navigation.
if state["page"] not in PAGES or (state["role"] is None and state["page"]!="Occupation"):
    state["page"]="Occupation"
if state["page"]=="Roadmap" and state["target"] is None:
    state["page"]="Career options"
{"Occupation":occupation_page,"AI exposure":exposure_page,"Career options":career_page,"Roadmap":roadmap_page}[state["page"]]()
rich('<footer class="fp-footer">FutureProof AI · Research-based career exploration · O*NET, MIT-WAL and Anthropic Economic Index.<br>'
     'Exposure indices and forecasts of AI automation share are decision support. They do not forecast individual job loss or guarantee a successful career change.</footer>')
