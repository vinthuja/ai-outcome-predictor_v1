"""AI Learning Outcome Predictor - Streamlit app.

Run locally:   streamlit run app.py
Needs:         system_models/ (rc_model.joblib, pi_model.joblib, config.json, teacher_template.xlsx)
"""
import io

import numpy as np
import pandas as pd
import streamlit as st

import core

st.set_page_config(page_title="AI Learning Outcome Predictor", page_icon="🎓", layout="wide")

COLORS = {"Low": "#C0392B", "Medium": "#D4A017", "High": "#2E8B57"}
ICON = {"Low": "🔴", "Medium": "🟡", "High": "🟢"}
MAROON = "#7B1E3A"

st.markdown(f"""
<style>
.card {{border-radius:14px;padding:18px 20px;margin-bottom:12px;background:#FFFFFF;color:#2B2B2B;
        border:1px solid #E8DCD2;box-shadow:0 1px 3px rgba(0,0,0,.06);}}
.badge {{display:inline-block;padding:4px 14px;border-radius:20px;color:white;font-weight:700;font-size:1.05rem;}}
.title {{color:{MAROON};font-weight:700;font-size:1.15rem;margin-bottom:4px;}}
.muted {{color:#6B6B6B;font-size:.9rem;}}
.hero {{background:linear-gradient(90deg,{MAROON},#9E3456);color:white;border-radius:16px;padding:26px 28px;margin-bottom:18px;}}
.hero h1 {{color:white;margin:0 0 6px 0;font-size:1.9rem;}}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    return core.load()


try:
    CFG, MODELS = load_models()
except Exception as e:
    st.error(f"Could not load the models from the system_models folder: {e}")
    st.stop()

INPUTS = CFG["inputs"]

# ---------------------------------------------------------------- input labels
# Answer labels taken from the questionnaire (values = the numbers used in the cleaned dataset)
DURATION_LABEL = {0.0: "I do not use AI", 0.125: "Less than 3 months", 0.375: "3–6 months",
                  0.75: "6–12 months", 1.5: "1–2 years", 3.0: "More than 2 years"}
MARKS_LABEL = {20.0: "Below 40%", 47.0: "40–54%", 60.0: "55–64%", 70.0: "65–74%", 80.0: "75–84%", 90.0: "85% and above"}
STUDY_LABEL = {30.0: "Less than 1 hour", 90.0: "1–2 hours", 180.0: "2–4 hours", 300.0: "More than 4 hours"}
AI_TIME_LABEL = {0.0: "I do not use AI", 15.0: "Less than 30 minutes", 45.0: "30–60 minutes",
                 90.0: "1–2 hours", 180.0: "2–4 hours", 300.0: "More than 4 hours"}
AI_STUDY_LABEL = {0.0: "I do not use AI", 30.0: "Less than 1 hour", 90.0: "1–2 hours",
                  180.0: "2–4 hours", 300.0: "More than 4 hours"}
lab = lambda m: (lambda v: m.get(float(v), f"{v:g}"))
QUESTIONS = {
    "Performance_Test_AI_Used": ("Will you use AI for this task or test?", None),
    "Age": ("Age (years)", None),
    "Academic_Performance": ("What is your average academic performance?", lab(MARKS_LABEL)),
    "Daily Study Hours": ("How many hours do you study per day on average?", lab(STUDY_LABEL)),
    "Daily_AI_Usage_Time": ("How much time do you use AI per day?", lab(AI_TIME_LABEL)),
    "Daily_AI_Study_Time": ("How much time do you use AI for study per day?", lab(AI_STUDY_LABEL)),
    "AI_Usage_Duration": ("How long have you been using AI?", lab(DURATION_LABEL)),
    "AI_Satisfaction": ("How satisfied are you with AI tools? (1 = not at all, 5 = very)", None),
    "AI_Response_Verification": ("How often do you check AI answers with another source?", None),
    "AI_Dependency_Score": ("How much do you depend on AI to complete study tasks? (1 = not at all, 5 = completely)", None),
    "AI_Critical_Thinking_Score": ("How much do you question and evaluate AI answers? (1 = never, 5 = always)", None),
    "AI_Thinking_Concern_Score": ("How worried are you that AI weakens your own thinking? (1 = not at all, 5 = very)", None),
    "Independent_Learning_Score": ("How often do you study on your own without AI? (1 = never, 5 = always)", None),
}
GROUPS = [("About you", ["Age", "Academic_Performance", "Daily Study Hours"]),
          ("Your AI use", ["Performance_Test_AI_Used", "AI_Usage_Duration", "Daily_AI_Usage_Time",
                           "Daily_AI_Study_Time", "AI_Satisfaction", "AI_Response_Verification"]),
          ("How you learn with AI", ["AI_Dependency_Score", "AI_Critical_Thinking_Score",
                                     "AI_Thinking_Concern_Score", "Independent_Learning_Score"])]


def widget(col, key_prefix, default=None):
    spec = INPUTS[col]
    q, fmt = QUESTIONS.get(col, (col, None))
    key = f"{key_prefix}_{col}"
    if spec["type"] == "choice":
        opts = spec["options"]
        val = default if default in opts else spec["default"]
        if col == "Performance_Test_AI_Used":
            return st.radio(q, opts, index=opts.index(val), horizontal=True, key=key,
                            format_func=lambda o: o.capitalize())
        return st.selectbox(q, opts, index=opts.index(val), key=key)
    vals = spec.get("values")
    if vals:
        val = default if default in vals else min(vals, key=lambda v: abs(v - spec["default"]))
        return st.select_slider(q, options=vals, value=val, key=key, format_func=fmt or (lambda v: f"{v:g}"))
    val = float(default if default is not None else spec["default"])
    return st.slider(q, float(spec["min"]), float(spec["max"]), round(val, 1), step=0.1, key=key)


def result_card(k, p_low, bnd):
    st.markdown(f"""
    <div class="card">
      <div class="title">{core.TASK_NAMES[k]}</div>
      <div class="muted">{core.TASK_MEANING[k]}</div><br>
      <span class="badge" style="background:{COLORS[bnd]}">{ICON[bnd]} {bnd}</span>
      <span class="muted">&nbsp; Probability of Low: <b>{p_low:.0%}</b></span>
    </div>""", unsafe_allow_html=True)
    st.progress(float(p_low))


def form(name, **kw):
    """st.form that does not submit when Enter is pressed (avoids half-filled submissions)."""
    try:
        return st.form(name, enter_to_submit=False, **kw)
    except TypeError:
        return st.form(name, **kw)


def mark_input(col, label, key):
    """Optional mark 0-100 as text (empty = not given). Returns (value or None, error or None)."""
    txt = col.text_input(label, key=key, placeholder="e.g. 65 (leave empty if not done)")
    if not txt.strip():
        return None, None
    try:
        v = float(txt)
    except ValueError:
        return None, f"{label}: enter a number"
    if not 0 <= v <= 100:
        return None, f"{label}: must be between 0 and 100"
    return v, None


def to_excel(sheets):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, d in sheets.items():
            d.to_excel(w, sheet_name=name[:31], index=False)
    return buf.getvalue()


# ---------------------------------------------------------------- pages
def go(page):
    st.session_state.nav = page


def back_button(key):
    st.button("← Back to Home", key=f"back_{key}", on_click=go, args=("Home",))


def page_home():
    st.markdown("""<div class="hero"><h1>🎓 AI Learning Outcome Predictor</h1>
    Predicts how a student's <b>immediate improvement</b> and <b>knowledge retention</b> may change,
    based on how they use AI. Built from a study of 600 Sri Lankan students.</div>""", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="card"><div class="title">🎓 For students</div>Answer 13 short questions and see your '
                    'predicted results, the main reasons and personal suggestions.</div>', unsafe_allow_html=True)
        st.button("I'm a Student", use_container_width=True, type="primary", on_click=go, args=("Student",))
    with c2:
        st.markdown('<div class="card"><div class="title">👩‍🏫 For teachers</div>Add students with a form or an Excel '
                    'file, see the class summary and students at risk, and download a report.</div>', unsafe_allow_html=True)
        st.button("I'm a Teacher", use_container_width=True, type="primary", on_click=go, args=("Teacher",))
    st.markdown("#### How the results are shown")
    a, b, c = st.columns(3)
    a.markdown(f"{ICON['Low']} **Low** – marks likely to drop by more than 5")
    b.markdown(f"{ICON['Medium']} **Medium** – the model is not sure (small change)")
    c.markdown(f"{ICON['High']} **High** – marks likely to rise by 5 or more")
    st.info("This is a prediction, not a grade. It shows patterns linked with AI use (associations, not causes). "
            "Do not use it to mark or rank students.")


def page_student():
    back_button("stu")
    st.header("🎓 Check your learning outcome")
    st.caption("Your answers are not saved.")
    with form("student_form"):
        answers = {}
        for title, cols in GROUPS:
            st.subheader(title)
            left, right = st.columns(2)
            for i, c in enumerate([c for c in cols if c in INPUTS]):
                with (left if i % 2 == 0 else right):
                    answers[c] = widget(c, "stu")
        for c in INPUTS:                      # any input not placed in a group
            if c not in answers:
                answers[c] = widget(c, "stu")
        done = st.form_submit_button("Show my results", type="primary", use_container_width=True)
    if done:
        st.session_state.student = answers
    if "student" not in st.session_state:
        return

    row = pd.DataFrame([st.session_state.student])
    pred = core.predict(row, CFG, MODELS).iloc[0]
    st.divider()
    st.subheader("Your results")
    cols = st.columns(2)
    for col, k in zip(cols, ["rc", "pi"]):
        with col:
            bnd = pred[f"{k}_band"]
            result_card(k, pred[f"{k}_p_low"], bnd)
            reasons = core.explain(row, k, CFG, MODELS)
            st.markdown("**Why?**")
            for r in reasons:
                st.markdown(f"- {core.reason_text(r)}")
            st.markdown("**Suggestions**")
            for s in core.suggestions(k, bnd, reasons):
                st.markdown(f"✅ {s}")

    st.divider()
    st.subheader("What if you change how you use AI?")
    current = st.session_state.student["Performance_Test_AI_Used"]
    other = [o for o in INPUTS["Performance_Test_AI_Used"]["options"] if o != current][0]
    alt = row.copy()
    alt["Performance_Test_AI_Used"] = other
    alt_pred = core.predict(alt, CFG, MODELS).iloc[0]
    comp = pd.DataFrame({
        "Outcome": [core.TASK_NAMES[k] for k in ["rc", "pi"]],
        f"Using AI: {current}": [f"{ICON[pred[f'{k}_band']]} {pred[f'{k}_band']} ({pred[f'{k}_p_low']:.0%} Low)" for k in ["rc", "pi"]],
        f"Using AI: {other}": [f"{ICON[alt_pred[f'{k}_band']]} {alt_pred[f'{k}_band']} ({alt_pred[f'{k}_p_low']:.0%} Low)" for k in ["rc", "pi"]],
    })
    st.dataframe(comp, hide_index=True, use_container_width=True)
    st.caption("In our study, using AI was linked with higher immediate improvement but lower retention later.")
    st.button("↺ Start again", on_click=lambda: st.session_state.pop("student", None))


def page_teacher():
    back_button("tea")
    st.header("👩‍🏫 Teacher dashboard")
    if "class_df" not in st.session_state:
        st.session_state.class_df = pd.DataFrame()
    tmpl_cols = ["Student_ID", "Student_Name"] + list(INPUTS) + \
                ["Pre_Test (optional)", "Performance_Test (optional)", "Retention_Test (optional)"]

    t_add, t_up, t_res = st.tabs(["➕ Add a student", "📤 Upload Excel", "📊 Class results"])

    with t_add:
        st.caption("Fill in one student at a time, like a Google Form. Marks can be left empty and added later.")
        with form("add_form", clear_on_submit=True):
            a, b = st.columns(2)
            sid = a.text_input("Student ID")
            name = b.text_input("Student name (optional)")
            rec = {}
            left, right = st.columns(2)
            for i, c in enumerate(INPUTS):
                with (left if i % 2 == 0 else right):
                    rec[c] = widget(c, "tea")
            st.markdown("**Test marks (optional)**")
            m1, m2, m3 = st.columns(3)
            pre, e1 = mark_input(m1, "Pre-Test", "m_pre")
            perf, e2 = mark_input(m2, "Performance Test", "m_perf")
            ret, e3 = mark_input(m3, "Retention Test", "m_ret")
            if st.form_submit_button("Add student", type="primary"):
                errs = [e for e in (e1, e2, e3) if e]
                if not sid.strip():
                    st.warning("Please enter a Student ID.")
                elif errs:
                    st.warning("Please correct: " + "; ".join(errs))
                else:
                    new = {"Student_ID": sid, "Student_Name": name, **rec,
                           "Pre_Test (optional)": pre, "Performance_Test (optional)": perf,
                           "Retention_Test (optional)": ret}
                    st.session_state.class_df = pd.concat([st.session_state.class_df, pd.DataFrame([new])],
                                                          ignore_index=True)
                    st.success(f"Added {sid}. Students in class: {len(st.session_state.class_df)}")
        if len(st.session_state.class_df):
            st.dataframe(st.session_state.class_df, hide_index=True, use_container_width=True)
            st.download_button("⬇️ Download class list (Excel)", to_excel({"Students": st.session_state.class_df[tmpl_cols]}),
                               "class_students.xlsx")
            if st.button("Clear class list"):
                st.session_state.class_df = pd.DataFrame()
                st.rerun()

    with t_up:
        with open(core.MODEL_DIR / "teacher_template.xlsx", "rb") as fh:
            st.download_button("⬇️ Download the Excel template", fh.read(), "teacher_template.xlsx")
        st.caption("One row per student. The sheet 'How to fill' lists the allowed values. "
                   "Mark columns are optional; add them after your tests to compare with the predictions.")
        up = st.file_uploader("Upload the filled template", type=["xlsx"])
        if up is not None:
            data = pd.read_excel(up, sheet_name=0)
            missing_all = [c for c in INPUTS if c not in data]
            if len(missing_all) == len(INPUTS):
                st.error("This file does not contain the student answers. Upload the filled **template**, "
                         "the **class list** or the **class report** downloaded from this page.")
                st.stop()
            data = data[[c for c in tmpl_cols if c in data]]     # ignore prediction / extra columns
            problems = core.validate(data, CFG)
            if problems:
                st.error("Please fix these problems and upload again:\n\n" + "\n".join(f"- {p}" for p in problems))
            else:
                mode = st.radio("Use this file to", ["Replace the class list", "Add to the class list"], horizontal=True)
                if st.button("Load students", type="primary"):
                    st.session_state.class_df = data if mode.startswith("Replace") else \
                        pd.concat([st.session_state.class_df, data], ignore_index=True)
                    st.success(f"Loaded {len(data)} students. Open 'Class results'.")

    with t_res:
        d = st.session_state.class_df
        if d.empty:
            st.info("Add students with the form or upload an Excel file first.")
            return
        problems = core.validate(d, CFG)
        if problems:
            st.error("\n".join(problems))
            return
        pred = core.predict(d, CFG, MODELS)
        actual = core.add_actual(d)
        table = pd.concat([d[["Student_ID"] + (["Student_Name"] if "Student_Name" in d else [])], pred, actual], axis=1)

        st.subheader(f"Class summary ({len(d)} students)")
        counts = pd.DataFrame({core.TASK_NAMES[k]: pred[f"{k}_band"].value_counts() for k in ["rc", "pi"]}) \
                   .reindex(["Low", "Medium", "High"]).fillna(0).astype(int)
        c1, c2 = st.columns([2, 1])
        c1.bar_chart(counts)
        dep = pd.to_numeric(d["AI_Dependency_Score"]).mean()
        high_dep = (pd.to_numeric(d["AI_Dependency_Score"]) > 3.5).mean()
        c2.metric("Low retention risk", f"{(pred['rc_band'] == 'Low').mean():.0%}")
        c2.metric("Average AI dependency", f"{dep:.1f} / 5")
        c2.metric("High dependency (> 3.5)", f"{high_dep:.0%}")
        st.markdown("**Suggestions for the class**")
        if (pred["rc_band"] == "Low").mean() >= 0.4:
            st.markdown("✅ Many students are at risk of low retention: add short AI-free recall quizzes after AI-assisted work.")
        if high_dep >= 0.3:
            st.markdown("✅ Many students depend heavily on AI: ask them to attempt tasks first and use AI only to check.")
        st.markdown("✅ Teach students to verify AI answers with a second source.")

        st.subheader("Students at risk of low retention")
        risk = table[table["rc_band"] == "Low"].sort_values("rc_p_low", ascending=False)
        show = risk[["Student_ID"] + (["Student_Name"] if "Student_Name" in risk else []) + ["rc_p_low", "pi_band"]].rename(
            columns={"rc_p_low": "P(Low retention)", "pi_band": "Improvement"})
        st.dataframe(show.style.format({"P(Low retention)": "{:.0%}"}), hide_index=True, use_container_width=True)

        st.subheader("One student in detail")
        sel = st.selectbox("Choose a student", d.index, format_func=lambda i: f"{d.loc[i, 'Student_ID']} {d.loc[i].get('Student_Name', '') or ''}")
        cols = st.columns(2)
        for col, k in zip(cols, ["rc", "pi"]):
            with col:
                bnd = pred.loc[sel, f"{k}_band"]
                result_card(k, pred.loc[sel, f"{k}_p_low"], bnd)
                reasons = core.explain(d.loc[[sel]], k, CFG, MODELS)
                for r in reasons:
                    st.markdown(f"- {core.reason_text(r)}")
                for s in core.suggestions(k, bnd, reasons):
                    st.markdown(f"✅ {s}")
                act = actual.loc[sel, f"{k}_actual"]
                if act:
                    ok = "✅ matches" if act == bnd else "❌ differs"
                    st.markdown(f"**Actual result from marks:** {ICON[act]} {act} "
                                f"({actual.loc[sel, f'{k}_actual_change']:+g} marks) – prediction {ok}")

        if actual["rc_actual"].notna().any() or actual["pi_actual"].notna().any():
            st.subheader("Predicted vs actual (students with marks)")
            for k in ["rc", "pi"]:
                m = actual[f"{k}_actual"].notna()
                if m.any():
                    agree = (pred.loc[m, f"{k}_band"] == actual.loc[m, f"{k}_actual"]).mean()
                    st.markdown(f"- {core.TASK_NAMES[k]}: {m.sum()} students, prediction matched the actual class for **{agree:.0%}**")

        report = pd.concat([d[[c for c in tmpl_cols if c in d]], pred, actual], axis=1)
        for k in ["rc", "pi"]:
            report[f"{k}_reasons"] = [" | ".join(core.reason_text(r) for r in core.explain(d.loc[[i]], k, CFG, MODELS)) for i in d.index]
            report[f"{k}_suggestions"] = [" | ".join(core.suggestions(k, pred.loc[i, f"{k}_band"],
                                          core.explain(d.loc[[i]], k, CFG, MODELS))) for i in d.index]
        st.download_button("⬇️ Download class report (Excel)",
                           to_excel({"Predictions": report, "Summary": counts.reset_index(names="Band")}),
                           "class_report.xlsx", type="primary")


def page_about():
    back_button("about")
    st.header("📊 About the models")
    rows = []
    for k, t in CFG["tasks"].items():
        m = t["metrics"]
        rows.append({"Outcome": core.TASK_NAMES[k], "Model": "XGBoost (10 features)",
                     "Test accuracy": m["test_accuracy"], "Mean accuracy (20 splits)": m["mean_test_20_splits"],
                     "Majority baseline": m["majority_baseline"], "Test AUC": m["test_auc"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    th = CFG["thresholds"]
    st.markdown(f"""
**How Low, Medium and High are decided.** The models were trained to separate *Low* (marks fall by more than 5)
from *High* (marks rise by 5 or more). The system shows **Low** when the probability of Low is at least
{th['low_if_at_least']:.0%}, **High** when it is {th['high_if_at_most']:.0%} or less, and **Medium** in between,
when the model is not sure.

**What the models use.** Answers about AI use, AI dependency, critical thinking, study time and age.
Test marks are not used for prediction.

**Limitations.**
- Results are associations found in 600 students, not causes.
- The Performance Improvement model is only slightly better than guessing the most common class.
- Medium students were not used to train the models.
- The data come from Sri Lankan students; other groups may differ.

Model version: {CFG['model_version']} · created {CFG['created']}
""")


# ---------------------------------------------------------------- navigation
PAGES = {"Home": page_home, "Student": page_student, "Teacher": page_teacher, "About": page_about}
if "nav" not in st.session_state:
    st.session_state.nav = "Home"
with st.sidebar:
    st.markdown(f"<h2 style='color:{MAROON};margin-bottom:0'>🎓 AI Outcome Predictor</h2>", unsafe_allow_html=True)
    st.caption("University of Vavuniya · BICT research project")
    st.radio("Go to", list(PAGES), key="nav")
PAGES[st.session_state.nav]()
