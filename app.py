"""FutureProof AI, v2. Drop this file into the existing exported application folder.

Uses the existing Hugging Face data, selected models and runtime.py.
No new transformer training, data downloads or deployment occur here.
"""
import math
import numpy as np
import pandas as pd
import streamlit as st

from runtime import load_assets, search_roles, assess, scenarios, role_skills, compare, LEARN


# ---------------------------------------------------------------------------
# Application logic. These helpers use the existing prepared data and models.
# ---------------------------------------------------------------------------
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
# Streamlit user journey
# ---------------------------------------------------------------------------
st.set_page_config(page_title="FutureProof AI", page_icon="🧭", layout="wide")
st.title("FutureProof AI")
st.caption("Understand AI exposure, explore your next career and plan the transition.")
st.info("The analysis uses US O*NET occupation research. Exposure scores describe potential changes to tasks. Timing depends on adoption assumptions.")

@st.cache_resource
def get_assets():
    return load_assets()

try:
    a = get_assets()
except Exception as error:
    st.error(f"Cannot load the exported project: {error}")
    st.stop()

catalogue = a["catalog"].set_index("code")

def role_name(code):
    return f"{catalogue.loc[code, 'title']} ({code})"

@st.cache_data(show_spinner=False)
def find_occupations(query):
    return search_roles(get_assets(), query)

st.header("1. Confirm your occupation")
title = st.text_input("Current position", "Project manager")
if not title.strip():
    st.info("Enter your current position to begin.")
    st.stop()
try:
    suggestions = find_occupations(title.strip())
except ValueError as error:
    st.warning(str(error))
    st.stop()
with st.expander("See the occupation matches"):
    st.dataframe(suggestions, hide_index=True, use_container_width=True)
codes = list(dict.fromkeys(suggestions.code.tolist() + catalogue.index.tolist()))
current = st.selectbox("Select the occupation that best describes your work", codes,
                       index=None, format_func=role_name,
                       placeholder="Confirm a suggested occupation or search all roles",
                       key=f"role_{title.strip()}")
if current is None:
    st.stop()

reference = catalogue.loc[current]
st.metric("Published occupational exposure", f"{100 * reference.exposure:.1f} / 100")
if pd.isna(reference.observed_exposure):
    st.caption("Observed Claude usage is unavailable for this occupational group.")
else:
    st.caption(f"Observed Claude exposure for {reference.usage_group}: {float(reference.observed_exposure):.3f}. Separate context from the Anthropic Economic Index.")

st.divider()
st.header("2. Describe a typical work week")
st.caption("Your occupation provides a starting list of tasks. A 40-hour week is divided across them using equal time shares. Review or change the estimates only if you want to personalize them.")
mode = st.radio("How would you like to continue?",
                ["Use the suggested work week", "Review and customize tasks"],
                index=0, horizontal=True, key=f"work_mode_{current}")
try:
    if mode == "Review and customize tasks":
        total = st.number_input("Starting weekly hours", min_value=1, max_value=168,
                                value=40, step=1, key=f"week_total_{current}")
    else:
        total = 40
    default_week = suggested_week(a, current, total)
except ValueError as error:
    st.warning(str(error))
    st.stop()

if mode == "Review and customize tasks":
    st.caption("Adjust hours, set irrelevant tasks to zero, delete them, or add a custom task. Changing the starting total resets this table.")
    week = st.data_editor(default_week, key=f"work_editor_{current}_{total}",
                          num_rows="dynamic", hide_index=True, use_container_width=True,
                          column_config={
                              "task": st.column_config.TextColumn("Task description", required=True),
                              "hours": st.column_config.NumberColumn("Hours / week", min_value=0.0,
                                       max_value=168.0, step=0.1, format="%.1f", required=True),
                          })
    # An empty draft row is fine. Partially filled rows should be resolved.
    week = week.dropna(how="all")
    if week[["task", "hours"]].isna().any().any():
        st.warning("Complete or remove the unfinished task row. You can also return to the suggested week.")
        st.stop()
else:
    week = default_week
    with st.expander(f"Explore the suggested week · {len(default_week)} tasks"):
        st.dataframe(default_week, hide_index=True, use_container_width=True,
                     column_config={"task": "Occupation reference task",
                                    "hours": st.column_config.NumberColumn("Estimated hours / week", format="%.1f")})

work = list(zip(week.task.tolist(), week.hours.tolist()))
try:
    scored, weighted = assess(a, current, work)
except ValueError as error:
    st.warning(str(error))
    st.caption("Correct the workload or select 'Use the suggested work week' to continue.")
    st.stop()

left, right = st.columns(2)
left.metric("Weekly hours", f"{scored.hours.sum():.1f}")
right.metric("Estimated task exposure", f"{100 * weighted:.1f} / 100")
st.caption("The suggested workload is an illustrative allocation. The published occupation score and the work-week estimate can differ because they use different task weights.")
with st.expander("Review exposure by task"):
    task_results = scored.assign(exposure=(100 * scored.score).round(1)).sort_values("hours", ascending=False)
    st.dataframe(task_results[["task", "hours", "exposure", "source"]],
                 hide_index=True, use_container_width=True,
                 column_config={"task": "Task", "hours": st.column_config.NumberColumn("Hours / week", format="%.1f"),
                                "exposure": st.column_config.NumberColumn("AI exposure / 100", format="%.1f"),
                                "source": "Score source"})
    st.caption("Reference means the published task score was available. Model estimate means a custom description was scored by the selected trained model or baseline.")

st.divider()
st.header("3. Explore the timing")
st.caption("Illustrative adoption assumptions are editable. These scenarios show potential hours involving AI, rather than a predicted replacement date.")
with st.expander("Customize adoption assumptions"):
    threshold = st.slider("Exposure threshold", 0, 100, 50, 5, key="exposure_threshold") / 100
    cols = st.columns(3)
    uptake = [cols[i].slider(f"In {m} months (%)", 0, 100, v, 5,
                             key=f"uptake_{m}") / 100
              for i, (m, v) in enumerate(zip([12, 36, 60], [25, 50, 75]))]
scenario = scenarios(scored, adoption=tuple(uptake), threshold=threshold)
cols = st.columns(3)
for col, row in zip(cols, scenario.itertuples()):
    col.metric(f"{row.months} months", f"{row.weekly_hours_with_AI:.1f} h/week",
               help=f"Assumes {100 * row.assumed_uptake:.0f}% adoption among tasks scoring at least {100 * threshold:.0f}/100.")
st.caption("Time involving AI does not measure time saved, eliminated roles or unemployment risk.")

st.divider()
st.header("4. Explore alternative careers")
st.caption("Potential options are generated automatically for your occupation. Refine the suggested skills or compare roles with lower exposure if that matters to you.")
inferred_skills = role_skills(a, current)
profile_skills = inferred_skills
profile_source = "Occupation-based starting skills"
with st.expander("Personalize the skills used for recommendations"):
    customize = st.checkbox("Use my own confirmed skills", key=f"custom_skills_{current}")
    if customize:
        selected_skills = st.multiselect("Skills you can demonstrate", sorted(a["skills"].skill.unique()),
                                        default=inferred_skills, key=f"skills_{current}")
        if selected_skills:
            profile_skills = selected_skills
            profile_source = "Self-reported skills"
        else:
            st.warning("No skills selected. The recommendations use the suggested occupation profile until you select your skills.")
    else:
        st.write(" · ".join(inferred_skills))
st.caption(f"Skill profile: {profile_source}. Occupation-based skills are assumptions, and you should verify proficiency before making a career decision.")

lower_only = st.checkbox("Only show roles with lower published AI exposure",
                         value=False, key=f"lower_{current}")
ranking = recommended_careers(a, current, profile_skills, lower_only)
if ranking.empty:
    st.info("No lower-exposure role was found in this catalogue. Clear the filter to see other options.")
    st.stop()
browse = st.checkbox("Explore the full ranked occupation list", value=False, key=f"browse_{current}")
visible = ranking if browse else ranking.head(8)
results = pd.DataFrame({
    "Role": visible.role,
    "Matching skills": visible.match_count.astype(str) + "/" + visible.skills_reviewed.astype(str),
    "AI exposure": (100 * visible.exposure).round(1),
    "Change vs. current (points)": visible.change.round(1),
    "Fit score": visible.fit.round(1),
})
st.dataframe(results, hide_index=True, use_container_width=True,
             column_config={"Fit score": st.column_config.ProgressColumn("Fit / 100", min_value=0, max_value=100, format="%.1f"),
                            "AI exposure": st.column_config.NumberColumn("AI exposure / 100", format="%.1f"),
                            "Change vs. current (points)": st.column_config.NumberColumn("Exposure change (points)", format="%+.1f")})
st.caption("Ranking weights are 50% skill overlap, 30% occupational relatedness and 20% lower occupational exposure. Fit is a comparison heuristic, separate from salary, vacancies, qualification and hiring probability.")

target = st.selectbox("Choose a career to explore its roadmap", visible.code.tolist(),
                      index=None, format_func=role_name,
                      placeholder="Select an alternative career",
                      key=f"target_{current}_{int(lower_only)}_{int(browse)}")
if target is None:
    st.caption("Select one of the suggested roles to generate its transition roadmap.")
    st.stop()
chosen = ranking.loc[ranking.code.eq(target)].iloc[0]

st.divider()
st.header("5. Your transition roadmap")
st.subheader(str(chosen.role))
cols = st.columns(3)
cols[0].metric("Skills matched", f"{chosen.match_count}/{chosen.skills_reviewed}")
cols[1].metric("Role AI exposure", f"{100 * chosen.exposure:.1f}/100")
cols[2].metric("Exposure change", f"{chosen.change:+.1f} points")
if chosen.skills_to_check:
    st.write("**Skills to verify or develop**")
    st.write(" · ".join(chosen.skills_to_check))
else:
    st.write("All ten leading broad skill categories overlap with the current profile. Verify task-specific expertise and formal requirements.")

left, right = st.columns(2)
hours = left.number_input("Hours available for learning per week", 1, 60, 5)
location = right.text_input("Job market", value="Singapore")
roadmap = transition_roadmap(a, chosen, hours, location.strip() or "your local market")
total_hours = int(roadmap.hours.sum())
duration = math.ceil(total_hours / hours)
k1, k2 = st.columns(2)
k1.metric("Initial planning effort", f"{total_hours} hours")
k2.metric("Illustrative duration", f"{duration} weeks")
st.caption("This is a starting plan, with illustrative effort estimates. Actual training, qualifications or professional experience may take substantially longer.")
for row in roadmap.itertuples():
    with st.container(border=True):
        st.markdown(f"**Week {row.weeks} · {row.focus}**")
        st.caption(f"{row.hours:g} hours · {row.resource}")
        st.write(row.deliverable)
        if row.url:
            st.link_button("Open learning resource", row.url)
st.download_button("Download my transition roadmap",
                   data=roadmap.to_csv(index=False).encode("utf-8"),
                   file_name="my_transition_roadmap.csv", mime="text/csv")
st.caption("Before pursuing the role, verify local vacancies, formal qualifications, work authorization, and the time and cost of training.")
