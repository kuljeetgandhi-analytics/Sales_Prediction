"""
Sales Prediction Studio
-----------------------
Streamlit app for the SalesPrediction notebook (Linear Regression, scikit-learn).

It repeats the notebook's pipeline exactly:
  IQR outlier removal -> Month and Promotions encoding -> 80/20 split (random_state=42)
  -> LinearRegression -> MAE / MSE / RMSE / R2 / Adjusted R2

Data source, in this order:
  1. a CSV uploaded in the sidebar
  2. `sales_data.csv` in the same folder as this file (your notebook's file)
  3. the 30-row sample built into this app (same rows as your notebook output)

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

# `use_container_width` is deprecated in newer Streamlit; pick whichever this version supports.
_v = tuple(int(x) for x in st.__version__.split(".")[:2] if x.isdigit())
STRETCH = {"width": "stretch"} if _v >= (1, 50) else {"use_container_width": True}

# --------------------------------------------------------------------------
# Palette: sky blue, light lemon yellow, white
# --------------------------------------------------------------------------
SKY = "#5BB5E8"
SKY_DEEP = "#1E7FBF"
SKY_MID = "#BFE4F8"
SKY_PALE = "#EAF6FD"
LEMON = "#FFF4A8"
LEMON_PALE = "#FFFADB"
GOLD = "#E3B000"          # deeper lemon, only for thin lines/markers on white
NAVY = "#12324A"
SLATE = "#4A6A80"
WHITE = "#FFFFFF"
POS = SKY_DEEP
NEG = "#D98B2B"

st.set_page_config(page_title="Sales Prediction Studio", page_icon="📈", layout="wide")

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@600;700;800&family=Source+Sans+3:wght@400;500;600&display=swap');

    html, body, [class*="css"], .stApp {{ font-family: 'Source Sans 3', sans-serif; color: {NAVY}; }}
    .stApp {{ background: {WHITE}; }}
    [data-testid="stHeader"] {{ background: transparent; }}
    h1, h2, h3, h4 {{ font-family: 'Manrope', sans-serif; color: {NAVY}; letter-spacing: -0.01em; }}
    .block-container {{ padding-top: 1.6rem; max-width: 1240px; }}

    [data-testid="stSidebar"] {{ background: {SKY_PALE}; border-right: 1px solid {SKY_MID}; }}
    [data-testid="stSidebar"] h3 {{ font-size: 1.05rem; margin-top: .4rem; }}

    .hero {{
        background: linear-gradient(120deg, {SKY_MID} 0%, {SKY} 100%);
        border-radius: 18px; padding: 26px 30px; margin-bottom: 18px;
    }}
    .hero h1 {{ margin: 0; font-size: clamp(1.7rem, 3.4vw, 2.4rem); font-weight: 800; color: {NAVY}; }}
    .hero p {{ margin: 6px 0 0 0; color: {NAVY}; font-size: 1.05rem; max-width: 70ch; }}
    .pill {{
        display: inline-block; margin-top: 14px; margin-right: 8px; padding: 4px 14px; border-radius: 999px;
        background: {LEMON}; color: {NAVY}; font-weight: 600; font-size: .88rem; border: 1px solid #F0DC6A;
    }}

    .kpi {{
        background: {WHITE}; border: 1px solid {SKY_MID}; border-radius: 14px; padding: 16px 18px;
        box-shadow: 0 1px 2px rgba(18,50,74,.05); height: 100%;
    }}
    .kpi .l {{ color: {SLATE}; font-size: .9rem; font-weight: 500; }}
    .kpi .v {{ font-family: 'Manrope', sans-serif; font-weight: 800; font-size: 1.7rem; line-height: 1.2; color: {NAVY}; }}
    .kpi .s {{ color: {SLATE}; font-size: .85rem; margin-top: 2px; }}
    .kpi.hi {{ background: {LEMON_PALE}; border-color: #F0DC6A; }}
    .kpi.hi .v {{ font-size: 2.5rem; }}

    .badge {{ display: inline-block; padding: 2px 12px; border-radius: 999px; font-weight: 600; font-size: .85rem; }}
    .badge.ok {{ background: {SKY_PALE}; color: {SKY_DEEP}; border: 1px solid {SKY_MID}; }}
    .badge.warn {{ background: {LEMON}; color: #7A5A00; border: 1px solid #F0DC6A; }}

    .callout {{
        background: {LEMON_PALE}; border: 1px solid #F0DC6A; border-radius: 14px;
        padding: 14px 18px; color: {NAVY}; font-size: .97rem; margin: 10px 0;
    }}
    .callout.blue {{ background: {SKY_PALE}; border-color: {SKY_MID}; }}
    .note {{ color: {SLATE}; font-size: .93rem; }}

    [data-testid="stVerticalBlockBorderWrapper"] {{
        border: 1px solid {SKY_MID} !important; border-radius: 16px; background: {WHITE}; padding: 6px 10px;
    }}
    .stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {SKY_MID}; }}
    .stTabs [data-baseweb="tab"] {{
        font-family: 'Manrope', sans-serif; font-weight: 700; font-size: .98rem; color: {SLATE}; padding: 10px 16px;
    }}
    .stTabs [aria-selected="true"] {{ color: {NAVY}; }}
    .stTabs [data-baseweb="tab-highlight"] {{ background-color: {SKY_DEEP}; }}
    .stButton > button, .stDownloadButton > button {{
        background: {SKY}; color: {NAVY}; border: 0; border-radius: 10px; font-weight: 700;
    }}
    .stButton > button:hover, .stDownloadButton > button:hover {{ background: {SKY_DEEP}; color: {WHITE}; }}
    .stButton > button:focus-visible, .stDownloadButton > button:focus-visible {{ outline: 3px solid {NAVY}; outline-offset: 2px; }}
    .footer {{ color: {SLATE}; font-size: .85rem; text-align: center; margin-top: 28px; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
SAMPLE_CSV = """Month,Advertising,Price,Promotions,Sales
Jan,5000,120,Yes,20000
Feb,5200,118,No,21000
Mar,6000,125,Yes,25000
Apr,6500,130,Yes,27000
May,7000,128,No,30000
Jun,7200,135,Yes,31000
Jul,7500,140,No,33000
Aug,7800,142,Yes,35000
Sep,8000,145,No,36000
Oct,8200,138,Yes,37000
Nov,8500,132,No,39000
Dec,9000,150,Yes,42000
Jan,5100,121,No,20500
Feb,5300,119,No,21500
Mar,6100,126,Yes,25500
Apr,6600,131,No,27500
May,7100,129,Yes,30500
Jun,7300,136,Yes,31500
Jul,7600,141,No,33500
Aug,7900,143,Yes,35500
Sep,8050,146,Yes,36500
Oct,8300,139,No,37500
Nov,8600,133,Yes,39500
Dec,9100,151,No,42500
Jan,5150,122,Yes,20700
Feb,5400,120,No,21800
Mar,6200,127,Yes,25800
Apr,6700,132,No,27800
May,7200,130,Yes,30700
Jun,7350,137,No,31700
"""

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_MAP = {m: i + 1 for i, m in enumerate(MONTHS)}
PROMO_MAP = {"Yes": 1, "No": 0}
REQUIRED = ["Month", "Advertising", "Price", "Promotions", "Sales"]
FEATURES = ["Advertising", "Price", "Month_Num", "Promotions_Flag"]
NICE = {"Advertising": "Advertising", "Price": "Price", "Month_Num": "Month", "Promotions_Flag": "Promotion"}
LOCAL_CSV = Path(__file__).with_name("sales_data.csv")


def inr(x: float) -> str:
    return f"₹{x:,.0f}"


def prepare(raw: pd.DataFrame):
    """Notebook steps: validate, IQR outlier removal, encode Month and Promotions."""
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    df = raw[REQUIRED].copy()
    df["Month"] = df["Month"].astype(str).str.strip().str[:3].str.title()
    df["Promotions"] = df["Promotions"].astype(str).str.strip().str.title()
    for c in ("Advertising", "Price", "Sales"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    bad_month = sorted(set(df["Month"]) - set(MONTH_MAP))
    bad_promo = sorted(set(df["Promotions"]) - set(PROMO_MAP))
    if bad_month:
        raise ValueError(f"Unknown month values: {bad_month}. Use Jan, Feb, ... Dec.")
    if bad_promo:
        raise ValueError(f"Promotions must be Yes or No, found: {bad_promo}.")
    if df[["Advertising", "Price", "Sales"]].isna().any().any():
        raise ValueError("Advertising, Price and Sales must be numeric with no blanks.")

    q1, q3 = df["Sales"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    kept = df[(df["Sales"] >= lo) & (df["Sales"] <= hi)].copy()
    removed = len(df) - len(kept)

    kept["Month_Num"] = kept["Month"].map(MONTH_MAP)
    kept["Promotions_Flag"] = kept["Promotions"].map(PROMO_MAP)
    kept = kept.reset_index(drop=True)
    if len(kept) < 15:
        raise ValueError(f"Need at least 15 usable rows to train and test a model, found {len(kept)}.")
    return kept, removed, (lo, hi)


@st.cache_data(show_spinner=False)
def train(data: pd.DataFrame):
    X, y = data[FEATURES], data["Sales"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_test, y_pred)
    n, p = len(y_test), X_test.shape[1]
    adj = 1 - (1 - r2) * ((n - 1) / (n - p - 1)) if n - p - 1 > 0 else float("nan")

    cv = cross_val_score(LinearRegression(), X, y, cv=KFold(5, shuffle=True, random_state=42), scoring="r2")
    return {
        "model": model, "X_test": X_test, "y_test": y_test, "y_pred": y_pred,
        "mae": mae, "mse": mse, "rmse": rmse, "r2": r2, "adj": adj,
        "cv_mean": float(cv.mean()), "cv_min": float(cv.min()),
        "n_train": len(X_train), "n_test": len(X_test),
    }


# --------------------------------------------------------------------------
# Sidebar: data + scenario inputs
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Data")
    upload = st.file_uploader("Use your own sales CSV", type=["csv"], help="Columns: Month, Advertising, Price, Promotions, Sales")

if upload is not None:
    raw_df, source = pd.read_csv(upload), f"Uploaded file: {upload.name}"
elif LOCAL_CSV.exists():
    raw_df, source = pd.read_csv(LOCAL_CSV), "sales_data.csv (next to app.py)"
else:
    raw_df, source = pd.read_csv(io.StringIO(SAMPLE_CSV)), "Built-in sample (your notebook's 30 rows)"

try:
    data, n_removed, (iqr_lo, iqr_hi) = prepare(raw_df)
except ValueError as exc:
    st.error(f"Could not use that data. {exc}")
    st.stop()

R = train(data)
model = R["model"]
rng = {c: (float(data[c].min()), float(data[c].max())) for c in ("Advertising", "Price", "Sales")}

with st.sidebar:
    st.caption(source)
    st.markdown("### Scenario")
    adv = st.number_input("Advertising spend (₹)", min_value=0.0, max_value=100000.0,
                          value=float(round(data["Advertising"].median(), -2)), step=100.0)
    price = st.number_input("Price (₹)", min_value=0.0, max_value=2000.0,
                            value=float(round(data["Price"].median())), step=1.0)
    month_name = st.selectbox("Month", MONTHS, index=6)
    promo = st.toggle("Promotion running", value=True)

month_num = MONTH_MAP[month_name]


def predict_rows(rows: pd.DataFrame) -> np.ndarray:
    return model.predict(rows[FEATURES])


def row(**kw) -> pd.DataFrame:
    base = {"Advertising": adv, "Price": price, "Month_Num": month_num, "Promotions_Flag": int(promo)}
    base.update(kw)
    return pd.DataFrame([base])


pred = float(predict_rows(row())[0])
out_of_range = []
if not rng["Advertising"][0] <= adv <= rng["Advertising"][1]:
    out_of_range.append(f"Advertising {inr(adv)} (training range {inr(rng['Advertising'][0])} to {inr(rng['Advertising'][1])})")
if not rng["Price"][0] <= price <= rng["Price"][1]:
    out_of_range.append(f"Price {inr(price)} (training range {inr(rng['Price'][0])} to {inr(rng['Price'][1])})")


# --------------------------------------------------------------------------
# UI helpers
# --------------------------------------------------------------------------
def kpi(label, value, sub="", hi=False):
    return f'<div class="kpi{" hi" if hi else ""}"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>'


def style_fig(fig, height=340):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=46, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Source Sans 3", color=NAVY, size=13),
        title_font=dict(family="Manrope", size=16, color=NAVY),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
    )
    fig.update_xaxes(gridcolor="#E3EEF5", zerolinecolor="#C9DCE8")
    fig.update_yaxes(gridcolor="#E3EEF5", zerolinecolor="#C9DCE8")
    return fig


def show(fig):
    st.plotly_chart(fig, **STRETCH, config={"displayModeBar": False})


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero">
      <h1>Sales Prediction Studio</h1>
      <p>Estimate monthly sales from advertising spend, price, season and promotions, and see exactly how much each factor contributes.</p>
      <span class="pill">Linear Regression</span>
      <span class="pill">R² {R['r2']:.3f} on held-out data</span>
      <span class="pill">{len(data)} months of history</span>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_fc, tab_wi, tab_data, tab_model = st.tabs(["Forecast", "What-if analysis", "Data explorer", "Model report"])

# --------------------------------------------------------------------------
# Tab 1: Forecast
# --------------------------------------------------------------------------
with tab_fc:
    hist_avg = float(data["Sales"].mean())
    same_month = data.loc[data["Month_Num"] == month_num, "Sales"]
    promo_effect = float(model.coef_[FEATURES.index("Promotions_Flag")])

    c1, c2, c3, c4 = st.columns([1.5, 1, 1, 1])
    c1.markdown(kpi("Predicted sales", inr(pred), f"Typical error about ±{inr(R['rmse'])} (test RMSE)", hi=True), unsafe_allow_html=True)
    c2.markdown(kpi("Vs. historical average", f"{(pred / hist_avg - 1):+.1%}", f"Average is {inr(hist_avg)}"), unsafe_allow_html=True)
    if len(same_month):
        c3.markdown(kpi(f"Vs. typical {month_name}", f"{(pred / same_month.mean() - 1):+.1%}", f"{month_name} average is {inr(same_month.mean())}"), unsafe_allow_html=True)
    else:
        c3.markdown(kpi(f"Vs. typical {month_name}", "n/a", f"No {month_name} rows in the data"), unsafe_allow_html=True)
    c4.markdown(kpi("Promotion effect", f"{promo_effect:+,.0f}", "Model's estimated lift per month, ₹"), unsafe_allow_html=True)

    st.write("")
    if out_of_range:
        st.markdown(
            '<div class="callout"><span class="badge warn">Outside training range</span> '
            "The model has never seen values like these, so it is extrapolating and this forecast is not reliable: "
            + "; ".join(out_of_range) + ".</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown('<span class="badge ok">Inputs are inside the range the model was trained on</span>', unsafe_allow_html=True)
    st.write("")

    left, right = st.columns([1.15, 1])
    with left:
        with st.container(border=True):
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=data["Month_Num"], y=data["Sales"], mode="markers", name="Historical months",
                marker=dict(color=SKY, size=10, line=dict(color=WHITE, width=1)),
                hovertemplate="Month %{x}<br>Sales ₹%{y:,.0f}<extra></extra>"))
            avg = data.groupby("Month_Num")["Sales"].mean()
            fig.add_trace(go.Scatter(x=avg.index, y=avg.values, mode="lines", name="Average by month",
                                     line=dict(color=SKY_DEEP, width=3)))
            fig.add_trace(go.Scatter(
                x=[month_num], y=[pred], mode="markers", name="Your forecast",
                marker=dict(color=GOLD, size=18, symbol="star", line=dict(color=NAVY, width=1.5)),
                hovertemplate="Forecast ₹%{y:,.0f}<extra></extra>"))
            fig.update_layout(title="Your forecast against history")
            fig.update_xaxes(title="Month", tickmode="array", tickvals=list(range(1, 13)), ticktext=MONTHS)
            fig.update_yaxes(title="Sales (₹)", tickformat=",")
            show(style_fig(fig, 380))
    with right:
        with st.container(border=True):
            coefs = dict(zip(FEATURES, model.coef_))
            vals = {"Advertising": adv, "Price": price, "Month_Num": month_num, "Promotions_Flag": int(promo)}
            parts = [model.intercept_] + [coefs[f] * vals[f] for f in FEATURES]
            labels = ["Baseline"] + [NICE[f] for f in FEATURES]
            fig = go.Figure(go.Waterfall(
                x=labels + ["Forecast"], measure=["relative"] * 5 + ["total"], y=parts + [None],
                increasing=dict(marker=dict(color=SKY)), decreasing=dict(marker=dict(color=NEG)),
                totals=dict(marker=dict(color=GOLD)),
                connector=dict(line=dict(color="#C9DCE8")),
                text=[f"{p:+,.0f}" for p in parts] + [f"{pred:,.0f}"], textposition="outside",
                hovertemplate="%{x}<br>₹%{y:,.0f}<extra></extra>"))
            fig.update_layout(title="What makes up this forecast (₹)", showlegend=False)
            fig.update_yaxes(tickformat=",")
            show(style_fig(fig, 380))
    st.markdown(
        '<p class="note">Each bar is a coefficient multiplied by your input. Month carries the seasonal growth in this data, '
        "and the baseline is the model's intercept.</p>", unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Tab 2: What-if
# --------------------------------------------------------------------------
with tab_wi:
    st.markdown('<p class="note">Each line changes one input from your current scenario and re-scores it with the model.</p>', unsafe_allow_html=True)

    scen = [
        ("Current scenario", row()),
        ("Advertising +10%", row(Advertising=adv * 1.10)),
        ("Advertising +20%", row(Advertising=adv * 1.20)),
        ("Advertising −10%", row(Advertising=adv * 0.90)),
        ("Promotion on" if not promo else "Promotion off", row(Promotions_Flag=int(not promo))),
        ("Price +5%", row(Price=price * 1.05)),
        ("Price −5%", row(Price=price * 0.95)),
    ]
    preds = predict_rows(pd.concat([s[1] for s in scen], ignore_index=True))
    table = pd.DataFrame({
        "Scenario": [s[0] for s in scen],
        "Predicted sales (₹)": preds.round(0),
        "Change (₹)": (preds - pred).round(0),
        "Change (%)": ((preds / pred - 1) * 100).round(2),
    })
    st.dataframe(
        table, hide_index=True, **STRETCH,
        column_config={
            "Predicted sales (₹)": st.column_config.NumberColumn(format="%,d"),
            "Change (₹)": st.column_config.NumberColumn(format="%+,d"),
            "Change (%)": st.column_config.NumberColumn(format="%+.2f"),
        },
    )

    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            grid = np.linspace(rng["Advertising"][0] * 0.9, rng["Advertising"][1] * 1.1, 60)
            curve = predict_rows(pd.concat([row(Advertising=g) for g in grid], ignore_index=True))
            fig = go.Figure()
            fig.add_vrect(x0=rng["Advertising"][0], x1=rng["Advertising"][1], fillcolor=LEMON, opacity=0.35, line_width=0,
                          annotation_text="range seen in training", annotation_position="top left")
            fig.add_trace(go.Scatter(x=grid, y=curve, mode="lines", line=dict(color=SKY_DEEP, width=3), name="Predicted"))
            fig.add_trace(go.Scatter(x=[adv], y=[pred], mode="markers", name="Current",
                                     marker=dict(color=GOLD, size=14, line=dict(color=NAVY, width=1.5))))
            fig.update_layout(title="Predicted sales vs. advertising spend", showlegend=False)
            fig.update_xaxes(title="Advertising (₹)", tickformat=",")
            fig.update_yaxes(title="Predicted sales (₹)", tickformat=",")
            show(style_fig(fig, 340))
    with b:
        with st.container(border=True):
            by_month = predict_rows(pd.concat([row(Month_Num=m) for m in range(1, 13)], ignore_index=True))
            fig = go.Figure(go.Bar(x=MONTHS, y=by_month, marker_color=[GOLD if i + 1 == month_num else SKY for i in range(12)],
                                   hovertemplate="%{x}<br>₹%{y:,.0f}<extra></extra>"))
            fig.update_layout(title="Same inputs, every month")
            fig.update_yaxes(title="Predicted sales (₹)", tickformat=",")
            show(style_fig(fig, 340))

    corr_ps = float(data["Price"].corr(data["Sales"]))
    corr_am = float(data["Advertising"].corr(data["Month_Num"]))
    st.markdown(
        f'<div class="callout blue"><b>Read price with care.</b> In this data price and sales move together '
        f"(correlation {corr_ps:+.2f}), because both rise as the year goes on. The model's positive price effect "
        f"reflects that timing, not proof that raising price raises sales. Advertising and month are also tightly linked "
        f"({corr_am:+.2f}), so their individual effects are hard to separate.</div>",
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------
# Tab 3: Data explorer
# --------------------------------------------------------------------------
with tab_data:
    d1, d2, d3, d4 = st.columns(4)
    d1.markdown(kpi("Rows used", f"{len(data)}", f"{n_removed} outlier row(s) removed"), unsafe_allow_html=True)
    d2.markdown(kpi("Average sales", inr(data["Sales"].mean())), unsafe_allow_html=True)
    d3.markdown(kpi("Sales range", f"{inr(rng['Sales'][0])} – {inr(rng['Sales'][1])}"), unsafe_allow_html=True)
    d4.markdown(kpi("Promotion months", f"{int(data['Promotions_Flag'].sum())} of {len(data)}"), unsafe_allow_html=True)
    st.caption(f"Source: {source}. Outlier rule: keep Sales between {inr(iqr_lo)} and {inr(iqr_hi)} (1.5 × IQR), as in the notebook.")
    st.write("")

    a, b = st.columns([1.5, 1])
    with a:
        with st.container(border=True):
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=data.index + 1, y=data["Sales"], mode="lines+markers", line=dict(color=SKY_DEEP, width=3),
                                     marker=dict(size=7, color=[GOLD if p else SKY for p in data["Promotions_Flag"]], line=dict(color=WHITE, width=1)),
                                     text=data["Month"], hovertemplate="%{text}<br>Sales ₹%{y:,.0f}<extra></extra>"))
            fig.update_layout(title="Sales over time (yellow dots = promotion months)", showlegend=False)
            fig.update_xaxes(title="Record number (chronological)")
            fig.update_yaxes(title="Sales (₹)", tickformat=",")
            show(style_fig(fig, 340))
    with b:
        with st.container(border=True):
            fig = go.Figure(go.Box(y=data["Sales"], marker_color=SKY_DEEP, fillcolor=SKY_MID, boxpoints="all", jitter=0.4, name="Sales"))
            fig.update_layout(title="Sales distribution (outlier check)", showlegend=False)
            fig.update_yaxes(tickformat=",")
            show(style_fig(fig, 340))

    corr = data[FEATURES + ["Sales"]].corr()
    names = [NICE.get(c, c) for c in corr.columns]
    with st.container(border=True):
        fig = go.Figure(go.Heatmap(z=corr.values, x=names, y=names, zmin=-1, zmax=1, text=corr.round(2).values,
                                   texttemplate="%{text}", colorscale=[[0, WHITE], [0.5, LEMON], [1, SKY_DEEP]],
                                   hovertemplate="%{x} vs %{y}: %{z:.2f}<extra></extra>"))
        fig.update_layout(title="Correlation between columns")
        fig.update_yaxes(autorange="reversed")
        show(style_fig(fig, 380))

    with st.expander("View the cleaned data"):
        st.dataframe(data, hide_index=True, **STRETCH)
        st.download_button("Download cleaned data (CSV)", data.to_csv(index=False), "sales_clean.csv", "text/csv")

# --------------------------------------------------------------------------
# Tab 4: Model report
# --------------------------------------------------------------------------
with tab_model:
    st.markdown(
        f'<p class="note">Trained on {R["n_train"]} rows, tested on {R["n_test"]} unseen rows (80/20 split, random_state=42), the same as the notebook.</p>',
        unsafe_allow_html=True)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.markdown(kpi("MAE", f"{R['mae']:,.1f}", "average miss, ₹"), unsafe_allow_html=True)
    m2.markdown(kpi("MSE", f"{R['mse']:,.0f}", "squared error"), unsafe_allow_html=True)
    m3.markdown(kpi("RMSE", f"{R['rmse']:,.1f}", "error in real units, ₹"), unsafe_allow_html=True)
    m4.markdown(kpi("R²", f"{R['r2']:.3f}", "variance explained"), unsafe_allow_html=True)
    m5.markdown(kpi("Adjusted R²", "n/a" if np.isnan(R["adj"]) else f"{R['adj']:.3f}", "adjusted for 4 features"), unsafe_allow_html=True)
    st.write("")

    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            order = list(range(len(R["y_test"])))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=order, y=R["y_test"].values, mode="lines+markers", name="Actual",
                                     line=dict(color=SKY_DEEP, width=3), marker=dict(size=9)))
            fig.add_trace(go.Scatter(x=order, y=R["y_pred"], mode="lines+markers", name="Predicted",
                                     line=dict(color=GOLD, width=3, dash="dot"), marker=dict(size=9)))
            fig.update_layout(title="Actual vs. predicted sales (test data)")
            fig.update_xaxes(title="Test sample", dtick=1)
            fig.update_yaxes(title="Sales (₹)", tickformat=",")
            show(style_fig(fig, 340))
    with b:
        with st.container(border=True):
            resid = R["y_test"].values - R["y_pred"]
            fig = go.Figure(go.Scatter(x=R["y_pred"], y=resid, mode="markers",
                                       marker=dict(color=SKY_DEEP, size=11, line=dict(color=WHITE, width=1))))
            fig.add_hline(y=0, line_dash="dash", line_color=GOLD)
            fig.update_layout(title="Residuals (actual − predicted)", showlegend=False)
            fig.update_xaxes(title="Predicted sales (₹)", tickformat=",")
            fig.update_yaxes(title="Residual (₹)")
            show(style_fig(fig, 340))

    with st.container(border=True):
        cdf = pd.DataFrame({"Feature": [NICE[f] for f in FEATURES], "Coefficient": model.coef_})
        fig = go.Figure(go.Bar(x=cdf["Coefficient"], y=cdf["Feature"], orientation="h", marker_color=SKY,
                               text=[f"{v:+,.1f}" for v in cdf["Coefficient"]], textposition="outside"))
        fig.update_layout(title="Model coefficients (₹ change in sales per 1 unit of each input)", yaxis=dict(autorange="reversed"))
        fig.update_xaxes(title="Coefficient")
        show(style_fig(fig, 300))
    st.caption(f"Intercept: {model.intercept_:,.1f}. Units: Advertising per ₹1, Price per ₹1, Month per month number, Promotion for Yes vs. No.")

    cv_txt = f"{R['cv_mean']:.3f} on average (worst fold {R['cv_min']:.3f})"
    st.markdown(
        f'<div class="callout"><b>How much to trust it.</b> The test score comes from only {R["n_test"]} rows. '
        f"A 5-fold cross-validation over all {len(data)} rows gives R² of {cv_txt}, which is a steadier check. "
        "The inputs are strongly correlated with each other, so treat individual coefficients as indicative, and avoid "
        "predicting outside the ranges in the data.</div>",
        unsafe_allow_html=True)

st.markdown('<p class="footer">Built with Python, scikit-learn and Streamlit · Linear Regression sales model</p>', unsafe_allow_html=True)
