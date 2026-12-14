"""Late-delivery risk dashboard (CSE 881 project prototype).

Run:  streamlit run prototype/app.py

Uses our own discrete-time survival model (logistic hazard, trained in notebooks/04_models.ipynb).
All predictions are computed live in NumPy from the saved weights, so the what-if controls re-score a line instantly.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
st.set_page_config(page_title="Late delivery risk", layout="wide")


# ---------------------------------------------------------------- model
@st.cache_resource
def load_model():
    meta = json.load(open(HERE / "model" / "features.json"))
    p = np.load(HERE / "model" / "survival_lr.npz")
    return meta, {k: p[k] for k in p.files}


@st.cache_data
def load_rows():
    rows = pd.read_parquet(HERE / "data" / "dashboard_rows.parquet")
    rows["stage_name"] = rows["stage"].map(lambda s: f"{s} · {STAGES[s]}")
    return rows


META, PAR = load_model()
STAGES = {int(k): v for k, v in META["stages"].items()}
COLS, NUMERIC = META["columns"], META["numeric"] + META["timing"]


def design(frame):
    """Same features as design() in the notebook: numbers (median fill) + missing flags, step indicators, one-hot categories,
    then standardised with the training mean and standard deviation."""
    X = np.zeros((len(frame), len(COLS)), dtype=np.float64)
    for k, c in enumerate(COLS):
        if c in NUMERIC:
            X[:, k] = frame[c].astype(float).fillna(META["medians"][c]).values
        elif c.endswith("_missing") and c[:-8] in NUMERIC:
            X[:, k] = frame[c[:-8]].isna().values
        elif c.startswith("stage_"):
            X[:, k] = (frame["stage"].values == int(c.split("_")[1]))
        else:
            name, level = c.split("=", 1)
            X[:, k] = (frame[name].astype(str).values == level)
    return ((X - PAR["mu"]) / PAR["sd"]).astype(np.float32)


def time_features(j, stage):
    cols = [np.log(j), 1.0 / j]
    for lo, hi in META["j_bins"]:
        cols.append(((j >= lo) & (j <= hi)).astype(float))
    for s in STAGES:
        for t in (np.log(j), 1.0 / j):
            cols.append(t * (stage == s))
    T = np.column_stack(cols).astype(np.float32)
    return (T - PAR["t_mu"]) / PAR["t_sd"]


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def survival(frame):
    """For every row: weekly hazards from the step date to the deadline, P(still not delivered) and P(late)."""
    w, px = PAR["w"], len(COLS)
    line = design(frame) @ w[1:1 + px]
    D = frame["days_to_deadline"].values
    J = np.ceil(D / 7).astype(int)
    idx = np.repeat(np.arange(len(frame)), J)
    offs = np.arange(J.sum()) - np.repeat(np.cumsum(J) - J, J)
    j = J[idx] - offs                                   # J, J-1, ..., 1 (week 1 = last week before the deadline)
    h = sigmoid(w[0] + line[idx] + time_features(j, frame["stage"].values[idx]) @ w[1 + px:])
    log_s = np.bincount(idx, weights=np.log(np.clip(1 - h, 1e-9, 1)), minlength=len(frame))
    return np.exp(log_s), idx, j, h


def curve(row):
    _, _, j, h = survival(row)
    D = row["days_to_deadline"].values[0]
    weeks = D / 7 - (j - 1)                             # end of each interval, in weeks after the step date
    return np.r_[0, weeks], np.r_[1, np.cumprod(1 - h)]


rows = load_rows()

# ---------------------------------------------------------------- sidebar filters
st.sidebar.title("Filters")
period = st.sidebar.radio("Orders due in", ["2022–2023 (test)", "2021 (validation)"])
data = rows[rows["split"] == ("test" if period.startswith("2022") else "val")]
step = st.sidebar.selectbox("Prediction step", list(STAGES), index=2, format_func=lambda s: f"{s} · {STAGES[s]}")
data = data[data["stage"] == step]
for col, label in [("country", "Country"), ("mode", "Transport mode"), ("disease_area", "Disease area"),
                   ("fulfillment_method", "Fulfilment")]:
    opts = sorted(data[col].dropna().unique())
    pick = st.sidebar.multiselect(label, opts)
    if pick:
        data = data[data[col].isin(pick)]
st.sidebar.caption(f"{len(data):,} order lines at this step")

st.title("Which order lines will arrive late?")
st.caption("USAID GHSC-PSM health commodity deliveries · risk from our own discrete-time survival model · "
           "late = delivered more than 7 days after the original agreed date")

if data.empty:
    st.warning("No order lines match these filters.")
    st.stop()

data = data.copy()
data["P(late)"] = survival(data)[0]

tab_rank, tab_line, tab_model = st.tabs(["Risk ranking", "One order line", "Model results"])

# ---------------------------------------------------------------- tab 1: ranking
with tab_rank:
    k = st.slider("Follow up the riskiest share of lines", 5, 50, 20, step=5, format="%d%%")
    ranked = data.sort_values("P(late)", ascending=False)
    top = ranked.head(max(1, int(len(ranked) * k / 100)))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Order lines", f"{len(data):,}")
    c2.metric("Average P(late)", f"{data['P(late)'].mean():.0%}")
    c3.metric(f"Late among top {k}%", f"{top['late'].mean():.0%}", help="What actually happened to the lines flagged")
    c4.metric("Late among all", f"{data['late'].mean():.0%}")
    show = pd.DataFrame({"P(late)": ranked["P(late)"], "Actually late": ranked["late"].map({1: "yes", 0: "no"}),
                         "Country": ranked["country"], "Mode": ranked["mode"], "Disease area": ranked["disease_area"],
                         "Days to deadline": ranked["days_to_deadline"].astype(int),
                         "Product": ranked["product_name"].str.slice(0, 55), "Line": ranked["ropoline"]})
    st.dataframe(show.head(500).style.format({"P(late)": "{:.0%}"}).background_gradient(subset=["P(late)"], cmap="Oranges",
                                                                                         vmin=0, vmax=1),
                 width="stretch", hide_index=True)
    st.caption("Sorted by risk. 'Actually late' is the real outcome, shown so the ranking can be checked.")

# ---------------------------------------------------------------- tab 2: one line
with tab_line:
    ranked = data.sort_values("P(late)", ascending=False)
    labels = ranked["ropoline"] + " · " + ranked["country"] + " · " + ranked["product_name"].str.slice(0, 60)
    line_id = st.selectbox("Order line (riskiest first)", ranked["ropoline"], format_func=dict(zip(ranked["ropoline"], labels)).get)
    row = ranked[ranked["ropoline"] == line_id].head(1)
    all_steps = rows[(rows["ropoline"] == line_id)].sort_values("stage")
    all_steps = all_steps.assign(P=survival(all_steps)[0])

    left, right = st.columns([1, 1.3])
    with left:
        r = row.iloc[0]
        st.subheader(f"{r['country']} · {r['mode']}")
        st.write(f"**Product:** {r['product_name']}")
        st.write(f"**Agreed delivery date:** {pd.Timestamp(r['agreed_delivery_date']).date()} "
                 f"(deadline = agreed date + 7 days)")
        st.write(f"**At {STAGES[step]}:** {int(r['days_to_deadline'])} days left to the deadline, "
                 f"order open for {int(r['days_elapsed'])} days")
        outcome = int(r["days_to_delivery"] - r["days_to_deadline"])
        st.write(f"**What happened:** delivered {abs(outcome)} days {'after' if outcome > 0 else 'before'} the deadline "
                 f"→ {'late' if r['late'] else 'on time'}")
        st.markdown("**Risk at each step the line reached**")
        st.bar_chart(all_steps.set_index("stage_name")["P"], y_label="P(late)", height=230)

    with right:
        st.markdown("**What if…** (the model re-scores the line instantly)")
        w1, w2, w3 = st.columns(3)
        modes = META["cat_levels"]["mode"]
        new_mode = w1.selectbox("Mode", modes, index=modes.index(r["mode"]) if r["mode"] in modes else 0)
        fms = META["cat_levels"]["fulfillment_method"]
        new_fm = w2.selectbox("Fulfilment", fms, index=fms.index(r["fulfillment_method"]) if r["fulfillment_method"] in fms else 0)
        new_D = w3.slider("Days to deadline", 7, 400, int(min(max(r["days_to_deadline"], 7), 400)))
        what_if = row.copy()
        what_if["mode"], what_if["fulfillment_method"], what_if["days_to_deadline"] = new_mode, new_fm, new_D
        what_if["slack_days"] = r["slack_days"] + (new_D - r["days_to_deadline"]) if pd.notna(r["slack_days"]) else np.nan

        fig, ax = plt.subplots(figsize=(7, 3.8))
        x, s = curve(row)
        ax.step(x, s, where="post", color="#2b6cb0", lw=2, label=f"as ordered: P(late) = {s[-1]:.0%}")
        ax.axvline(r["days_to_deadline"] / 7, color="#2b6cb0", ls=":", lw=1)
        changed = (new_mode != r["mode"]) or (new_fm != r["fulfillment_method"]) or (new_D != int(r["days_to_deadline"]))
        if changed:
            x2, s2 = curve(what_if)
            ax.step(x2, s2, where="post", color="#dd6b20", lw=2, label=f"what if: P(late) = {s2[-1]:.0%}")
            ax.axvline(new_D / 7, color="#dd6b20", ls=":", lw=1)
        ax.axvline(r["days_to_delivery"] / 7, color="gray", lw=1)
        ax.text(r["days_to_delivery"] / 7, 0.02, " actual delivery", color="gray", fontsize=8)
        ax.set_xlabel(f"weeks after {STAGES[step]} (dotted line = deadline)")
        ax.set_ylabel("P(still not delivered)")
        ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper right")
        st.pyplot(fig)
        st.caption("Each curve is the chance the line is still on its way, week by week. "
                   "Its value at the deadline is P(late).")

# ---------------------------------------------------------------- tab 3: model results
with tab_model:
    st.markdown("Test set 2022–2023, all five steps pooled (37,622 line × step rows, 28.4% late).")
    overall = pd.read_csv(HERE / "data" / "results_overall.csv", index_col=0).sort_values("AUC", ascending=False)
    st.dataframe(overall.style.format({"AUC": "{:.3f}", "AP": "{:.3f}", "Brier": "{:.3f}"}), width="stretch")
    by_stage = pd.read_csv(HERE / "data" / "results_auc_by_stage.csv", index_col=0)
    st.markdown("**Test AUC at each step**")
    # drawn with matplotlib so the steps stay in order (st.line_chart sorts text labels alphabetically)
    steps = [STAGES[s] for s in STAGES]
    style = {"Historical late rate": ("gray", "o--"), "Logistic regression": ("tab:blue", "o-"),
             "Decision tree": ("tab:brown", "s-"), "Random forest": ("tab:green", "^-"), "XGBoost": ("tab:orange", "D-"),
             "Survival (LR hazard)": ("tab:purple", "o-"), "Survival (XGBoost hazard)": ("tab:red", "*-")}
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, row in by_stage[steps].iterrows():
        color, ls = style.get(name, ("black", "o-"))
        ours = name == "Survival (LR hazard)"
        ax.plot(range(len(steps)), row.values, ls, color=color, lw=2.6 if ours else 1.4, ms=6,
                label=f"{name} (ours)" if ours else name)
    ax.set_xticks(range(len(steps)), [f"{s} · {n}" for s, n in enumerate(steps)])
    ax.set_ylabel("test AUC"); ax.set_ylim(0.5, 0.85); ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    st.pyplot(fig)
    st.caption("At order entry and USAID approval the 12-month historical late rate is as good as any model. "
               "From PO release on, the models that use the time left pull ahead.")
    st.markdown("**LPI leakage check** (adding the Logistics Performance Index back)")
    lpi = pd.read_csv(HERE / "data" / "results_lpi_check.csv", index_col=0)
    st.dataframe(lpi.style.format({lpi.columns[0]: "{:.3f}", lpi.columns[1]: "{:.3f}", lpi.columns[2]: "{:+.3f}"}),
                 width="stretch")
