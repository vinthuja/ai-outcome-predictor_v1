"""Core logic for the AI Learning Outcome Predictor (no Streamlit code here).

Loads the two saved models and config.json, prepares inputs, predicts Low / Medium / High,
explains each prediction with SHAP and builds suggestions.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).parent / "system_models"

TASK_NAMES = {"rc": "Retention Change", "pi": "Performance Improvement"}
TASK_MEANING = {
    "rc": "How your marks may change between a test and a later test without AI (knowledge kept).",
    "pi": "How your marks may change from before learning to right after learning (immediate gain).",
}

# Readable names for every model feature
LABELS = {
    "Performance_Test_AI_Used": "Using AI for the task",
    "Dependency_x_AIUsed": "AI dependency while using AI",
    "Dependency_minus_Critical": "Dependency higher than critical thinking",
    "Benefit_minus_Dependency": "Benefit compared with dependency",
    "AI_Study_Share": "Share of AI time used for study",
    "PromptQ_x_AIUsed": "Prompt quality while using AI",
    "Age": "Age",
    "AI_Dependency_Score": "AI dependency",
    "AI_Critical_Thinking_Score": "Critical thinking with AI",
    "AI_Thinking_Concern_Score": "Concern that AI affects your thinking",
    "Independent_Learning_Score": "Independent learning",
    "Daily Study Hours": "Daily study time",
    "Daily_AI_Usage_Time": "Daily AI time (general)",
    "Daily_AI_Study_Time": "Daily AI time for study",
    "AI_Satisfaction": "Satisfaction with AI",
    "AI_Usage_Duration": "How long you have used AI",
    "AI_Response_Verification": "Checking AI answers",
    "Academic_Performance": "Previous academic performance",
}


# ---------------------------------------------------------------- loading
def load(model_dir=MODEL_DIR):
    cfg = json.load(open(Path(model_dir) / "config.json"))
    models = {k: joblib.load(Path(model_dir) / t["file"]) for k, t in cfg["tasks"].items()}
    return cfg, models


# ---------------------------------------------------------------- inputs
def add_features(d):
    """Same engineered features as in the research notebooks."""
    d = d.copy()
    used = (d["Performance_Test_AI_Used"].astype(str).str.lower() == "yes").astype(int)
    if {"AI_Dependency_Score"} <= set(d):
        d["Dependency_x_AIUsed"] = d["AI_Dependency_Score"] * used
    if {"AI_Dependency_Score", "AI_Critical_Thinking_Score"} <= set(d):
        d["Dependency_minus_Critical"] = d["AI_Dependency_Score"] - d["AI_Critical_Thinking_Score"]
    if {"AI_Learning_Benefit_Score", "AI_Dependency_Score"} <= set(d):
        d["Benefit_minus_Dependency"] = d["AI_Learning_Benefit_Score"] - d["AI_Dependency_Score"]
    if {"Daily_AI_Study_Time", "Daily_AI_Usage_Time"} <= set(d):
        d["AI_Study_Share"] = d["Daily_AI_Study_Time"] / (d["Daily_AI_Study_Time"] + d["Daily_AI_Usage_Time"] + 1)
    if "Prompt_Quality_Level" in d:
        d["PromptQ_x_AIUsed"] = d["Prompt_Quality_Level"].map({"Low": 0, "Medium": 1, "High": 2}) * used
    return d


def validate(df, cfg):
    """Return a list of problems (empty list = OK)."""
    problems = []
    for c, spec in cfg["inputs"].items():
        if c not in df:
            problems.append(f"Missing column: {c}")
            continue
        col = df[c]
        if col.isna().any():
            problems.append(f"{c}: {int(col.isna().sum())} empty cell(s)")
        if spec["type"] == "choice":
            lower = {o.lower() for o in spec["options"]}
            bad = ~col.astype(str).str.strip().str.lower().isin(lower) & col.notna()
            if bad.any():
                problems.append(f"{c}: values must be one of {spec['options']}")
        else:
            num = pd.to_numeric(col, errors="coerce")
            if (num.isna() & col.notna()).any():
                problems.append(f"{c}: must be a number")
            elif ((num < spec["min"]) | (num > spec["max"])).any():
                problems.append(f"{c}: must be between {spec['min']:g} and {spec['max']:g}")
    return problems


def clean(df, cfg):
    d = df.copy()
    for c, spec in cfg["inputs"].items():
        if spec["type"] == "choice":
            lookup = {o.lower(): o for o in spec["options"]}
            d[c] = d[c].astype(str).str.strip().str.lower().map(lookup)
        else:
            d[c] = pd.to_numeric(d[c])
    return add_features(d)


# ---------------------------------------------------------------- prediction
def band(p, cfg):
    t = cfg["thresholds"]
    return np.where(p >= t["low_if_at_least"], "Low", np.where(p <= t["high_if_at_most"], "High", "Medium"))


def predict(df_raw, cfg, models):
    """df_raw: one row per student with the raw inputs. Returns a DataFrame of P(Low) and bands."""
    X = clean(df_raw, cfg)
    out = pd.DataFrame(index=df_raw.index)
    for k, task in cfg["tasks"].items():
        p = models[k].predict_proba(X[task["features"]])[:, 1]
        out[f"{k}_p_low"] = p
        out[f"{k}_band"] = band(p, cfg)
    return out


# ---------------------------------------------------------------- explanation
def _original(col, features):
    for f in features:
        if col == f or col.startswith(f + "_"):
            return f
    return col


def explain(row_raw, k, cfg, models, top=3):
    """SHAP contributions for one student and one task.
    Positive value = pushes towards Low, negative = towards High."""
    task = cfg["tasks"][k]
    feats = task["features"]
    X = clean(row_raw, cfg)[feats]
    model = models[k]
    prep, est = model.named_steps["prep"], model.named_steps["model"]
    Xt = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out())
    try:
        import shap
        vals = np.asarray(shap.TreeExplainer(est).shap_values(Xt))
        if vals.ndim == 3:                      # (rows, cols, classes) in some versions
            vals = vals[..., 1]
        contrib = pd.Series(vals[0], index=Xt.columns)
    except Exception:
        # Fallback: change in P(Low) when the feature is set to its typical value
        base = model.predict_proba(X)[:, 1][0]
        contrib = {}
        for f in feats:
            Xc = X.copy()
            src = cfg["engineered"].get(f, [f])
            if all(s in cfg["inputs"] for s in src) and f not in cfg["inputs"]:
                tmp = row_raw.copy()
                for s in src:
                    tmp[s] = cfg["inputs"][s]["default"]
                Xc[f] = clean(tmp, cfg)[f].values
            elif f in cfg["inputs"]:
                Xc[f] = cfg["inputs"][f]["default"]
            contrib[f] = base - model.predict_proba(Xc)[:, 1][0]
        contrib = pd.Series(contrib)
    grouped = contrib.groupby(lambda c: _original(c, feats)).sum()
    grouped = grouped.reindex(feats).fillna(0)
    order = grouped.abs().sort_values(ascending=False).index[:top]
    values = X.iloc[0]
    return [{"feature": f, "label": LABELS.get(f, f), "value": values[f], "shap": float(grouped[f])} for f in order]


# ---------------------------------------------------------------- suggestions
SUGGEST = {
    "Performance_Test_AI_Used": {
        "rc": "After using AI, close it and explain the answer in your own words. Revise the same topic the next day without AI.",
        "pi": "Use AI to explain difficult ideas, then practise similar questions on your own.",
    },
    "Dependency_x_AIUsed": "When you use AI, try each problem yourself for 10–15 minutes first, then use AI only to check or give a hint.",
    "AI_Dependency_Score": "Reduce dependence on AI: attempt questions yourself first and keep AI for checking your work.",
    "Dependency_minus_Critical": "Question every AI answer: check its reasoning and compare it with your textbook or notes.",
    "AI_Critical_Thinking_Score": "Practise evaluating AI answers: look for mistakes, missing steps or weak reasons.",
    "AI_Study_Share": "Use more of your AI time for study (explanations, practice questions) and less for other activities.",
    "Independent_Learning_Score": "Plan regular self-study sessions without AI to build independent learning.",
    "Daily Study Hours": "Study a little every day; short regular sessions help you remember more.",
    "AI_Satisfaction": "Feeling satisfied with AI is not the same as learning. Test yourself without AI to check what you really know.",
    "AI_Thinking_Concern_Score": "If you feel AI affects your thinking, ask AI for hints or questions instead of full answers.",
    "AI_Response_Verification": "Check AI answers with a second source (textbook, teacher or notes) before using them.",
    "AI_Usage_Duration": "Review the AI habits you have built over time and keep the ones that help you learn.",
    "Academic_Performance": "Ask your teacher for help with the basics of the subject and practise them regularly.",
}
NOT_ACTIONABLE = {"Age"}

MEDIUM_DEFAULT = [
    "Use AI as a tutor: ask it to explain, then solve similar problems yourself.",
    "Quiz yourself without AI a day after studying to check what you remember.",
    "Keep a balance: try first, use AI to check, then review.",
]
HIGH_DEFAULT = ["Keep your current habits: they are associated with good results. Continue to review without AI."]


def suggestions(k, bnd, reasons):
    if bnd == "Medium":
        return MEDIUM_DEFAULT
    if bnd == "High":
        return HIGH_DEFAULT
    out = []
    for r in reasons:
        if r["shap"] <= 0 or r["feature"] in NOT_ACTIONABLE:
            continue
        s = SUGGEST.get(r["feature"])
        if isinstance(s, dict):
            s = s[k]
        if s and s not in out:
            out.append(s)
    return out or MEDIUM_DEFAULT


def reason_text(r):
    direction = "towards Low" if r["shap"] > 0 else "towards High"
    v = r["value"]
    v = f"{v:.2f}" if isinstance(v, (float, np.floating)) and not float(v).is_integer() else v
    return f"{r['label']} ({v}) pushed the prediction {direction}."


# ---------------------------------------------------------------- actual marks (teacher)
def actual_category(change):
    if pd.isna(change):
        return None
    return "Low" if change < -5 else ("High" if change >= 5 else "Medium")


def add_actual(df):
    out = pd.DataFrame(index=df.index)
    cols = {"pre": "Pre_Test (optional)", "perf": "Performance_Test (optional)", "ret": "Retention_Test (optional)"}
    get = lambda c: pd.to_numeric(df[cols[c]], errors="coerce") if cols[c] in df else pd.Series(np.nan, index=df.index)
    pre, perf, ret = get("pre"), get("perf"), get("ret")
    out["pi_actual_change"] = perf - pre
    out["rc_actual_change"] = ret - perf
    out["pi_actual"] = out["pi_actual_change"].map(actual_category)
    out["rc_actual"] = out["rc_actual_change"].map(actual_category)
    return out
