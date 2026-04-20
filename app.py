import warnings
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")

st.set_page_config(page_title="ForecastIQ Hybrid", page_icon="📈", layout="wide")

CUSTOM_CSS = """
<style>
    .stApp { background: #0e1117; color: #e5e7eb; }
    [data-testid="stSidebar"] { background: #111827; }
    .block-container { padding-top: 1rem; }
    .stButton button { background: #3b82f6; color: white; border-radius: 12px; border: none; font-weight: 600; }
    .stButton button:hover { background: #2563eb; color: white; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

REQUIRED_COLS = ["date", "sku", "category", "sales"]
MODEL_LIST = ["Croston", "TSB", "SBA", "ADIDA", "Moving Average", "Holt-Winters", "ARIMA"]

@dataclass
class SeriesSummary:
    sku: str
    category: str
    series_type: str
    model: str
    wape: float
    rmse: float
    bias: float
    tracking_signal: float
    confidence: str

@st.cache_data
def sample_data(seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=104, freq="W-MON")
    rows = []
    skus = []
    for i in range(1, 11):
        skus.append((f"SMOOTH{i:03d}", "Smooth"))
    for i in range(1, 11):
        skus.append((f"SEASON{i:03d}", "Seasonal"))
    for i in range(1, 11):
        skus.append((f"INT{i:03d}", "Intermittent"))
    for i in range(1, 11):
        skus.append((f"LUMP{i:03d}", "Lumpy"))

    for sku, cat in skus:
        base = rng.integers(20, 200)
        for t, d in enumerate(dates):
            promo = int(rng.random() < 0.08)
            if cat == "Smooth":
                val = max(0, rng.normal(base + t * 0.4, base * 0.12))
            elif cat == "Seasonal":
                val = max(0, base + 0.35 * base * math.sin(2 * math.pi * t / 13) + rng.normal(0, base * 0.10))
            elif cat == "Intermittent":
                val = rng.poisson(base * 0.9) if rng.random() > 0.55 else 0
            else:
                val = rng.poisson(base * 1.8) if rng.random() > 0.65 else 0
                if rng.random() < 0.08:
                    val *= rng.integers(2, 5)
            if promo:
                val *= 1.35
            rows.append([d, sku, cat, round(float(val), 2), promo])
    return pd.DataFrame(rows, columns=["date", "sku", "category", "sales", "promo"])


def safe_rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2))) if len(y_true) else np.nan


def safe_wape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.sum(np.abs(y_true))
    return float(np.sum(np.abs(y_true - y_pred)) / denom * 100) if denom > 0 else np.nan


def safe_bias(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.sum(np.abs(y_true))
    return float(np.sum(y_pred - y_true) / denom * 100) if denom > 0 else np.nan


def tracking_signal(y_true, y_pred):
    err = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    mad = np.mean(np.abs(err)) if len(err) else np.nan
    return float(np.sum(err) / mad) if mad and not np.isnan(mad) and mad != 0 else np.nan


def load_data(file):
    df = pd.read_csv(file)
    df.columns = [c.strip().lower() for c in df.columns]
    rename_map = {}
    if "sales/volume" in df.columns:
        rename_map["sales/volume"] = "sales"
    if "volume" in df.columns and "sales" not in df.columns:
        rename_map["volume"] = "sales"
    if "qty" in df.columns and "sales" not in df.columns:
        rename_map["qty"] = "sales"
    if "promo flag" in df.columns and "promo" not in df.columns:
        rename_map["promo flag"] = "promo"
    df = df.rename(columns=rename_map)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df["date"] = pd.to_datetime(df["date"])
    df["sku"] = df["sku"].astype(str)
    df["category"] = df["category"].astype(str)
    df["sales"] = pd.to_numeric(df["sales"], errors="coerce").fillna(0.0)
    df["promo"] = pd.to_numeric(df.get("promo", 0), errors="coerce").fillna(0).astype(int)
    return df.sort_values(["sku", "date"]).reset_index(drop=True)


def weekly_aggregate(df):
    tmp = df.copy()
    tmp["week"] = tmp["date"].dt.to_period("W").dt.start_time
    return (tmp.groupby(["week", "sku", "category"], as_index=False)
            .agg({"sales": "sum", "promo": "max"})
            .rename(columns={"week": "date"})
            .sort_values(["sku", "date"]).reset_index(drop=True))


def pareto_skus(df, top_n):
    sku_vol = df.groupby("sku", as_index=False)["sales"].sum().sort_values("sales", ascending=False)
    return sku_vol.head(top_n)["sku"].tolist(), sku_vol


def demand_features(y):
    y = pd.Series(y).fillna(0).astype(float)
    zero_ratio = float((y == 0).mean()) if len(y) else 1.0
    nz = y[y > 0]
    mean_nz = float(nz.mean()) if len(nz) else 0.0
    cv_nz = float(nz.std(ddof=1) / mean_nz) if len(nz) > 2 and mean_nz > 0 else 0.0
    return zero_ratio, cv_nz


def series_type(y):
    y = pd.Series(y).fillna(0).astype(float)
    if len(y) < 8:
        return "short"
    zero_ratio, cv_nz = demand_features(y)
    if zero_ratio >= 0.45:
        return "intermittent"
    if zero_ratio >= 0.20 and cv_nz >= 1.0:
        return "lumpy"
    if zero_ratio < 0.20 and has_seasonality(y):
        return "seasonal"
    return "smooth"


def has_seasonality(y, period=13):
    y = pd.Series(y).fillna(0).astype(float)
    if len(y) < period * 2:
        return False
    s1 = y[:-period].reset_index(drop=True)
    s2 = y[period:].reset_index(drop=True)
    if s1.std() == 0 or s2.std() == 0:
        return False
    return s1.corr(s2) > 0.35


def train_test_split_series(y, horizon):
    y = y.reset_index(drop=True)
    if len(y) <= horizon + 6:
        return y.iloc[:-1], y.iloc[-1:]
    return y.iloc[:-horizon], y.iloc[-horizon:]


def moving_average_forecast(train, horizon, window=4):
    window = max(1, min(window, len(train)))
    return np.repeat(train.tail(window).mean(), horizon)


def croston_like_forecast(train, horizon):
    y = pd.Series(train).astype(float).values
    nz = y[y > 0]
    return np.repeat(nz.mean() if len(nz) else 0.0, horizon)


def tsb_like_forecast(train, horizon):
    y = pd.Series(train).astype(float).values
    p = (y > 0).mean() if len(y) else 0.0
    a = y[y > 0].mean() if np.any(y > 0) else 0.0
    return np.repeat(p * a, horizon)


def sba_like_forecast(train, horizon):
    y = pd.Series(train).astype(float).values
    nz = y[y > 0]
    if len(nz) == 0:
        return np.repeat(0.0, horizon)
    q = np.where(y > 0)[0]
    if len(q) <= 1:
        return np.repeat(nz.mean(), horizon)
    intervals = np.diff(q)
    a = nz.mean()
    p = intervals.mean() if len(intervals) else 1.0
    fc = (1 - 0.1 / 2) * (a / max(p, 1e-9))
    return np.repeat(max(fc, 0.0), horizon)


def adida_like_forecast(train, horizon, agg=4):
    y = pd.Series(train).astype(float).reset_index(drop=True)
    if len(y) < agg:
        return moving_average_forecast(y, horizon)
    groups = []
    for i in range(0, len(y), agg):
        groups.append(y.iloc[i:i+agg].sum())
    g = pd.Series(groups)
    agg_fc = moving_average_forecast(g, math.ceil(horizon / agg), window=min(3, len(g)))
    disagg = np.repeat(agg_fc / agg, agg)[:horizon]
    return np.maximum(disagg, 0)


def holt_winters_forecast(train, horizon):
    y = pd.Series(train).astype(float).values
    if len(y) < 8 or np.allclose(y, y[0]):
        return np.repeat(np.mean(y), horizon)
    try:
        seasonal_periods = 13 if len(y) >= 26 else None
        if seasonal_periods and len(y) >= seasonal_periods * 2:
            fit = ExponentialSmoothing(y, trend="add", seasonal="add", seasonal_periods=seasonal_periods, initialization_method="estimated").fit(optimized=True)
        else:
            fit = ExponentialSmoothing(y, trend="add", seasonal=None, initialization_method="estimated").fit(optimized=True)
        return fit.forecast(horizon)
    except Exception:
        return moving_average_forecast(pd.Series(y), horizon)


def arima_forecast(train, horizon):
    y = pd.Series(train).astype(float).values
    if len(y) < 12:
        return moving_average_forecast(pd.Series(y), horizon)
    try:
        fit = ARIMA(y, order=(1,1,1)).fit()
        fc = fit.forecast(steps=horizon)
        return np.maximum(np.asarray(fc, dtype=float), 0)
    except Exception:
        return moving_average_forecast(pd.Series(y), horizon)


def forecast_with_model(y, model_name, horizon):
    if model_name == "Croston":
        return croston_like_forecast(y, horizon)
    if model_name == "TSB":
        return tsb_like_forecast(y, horizon)
    if model_name == "SBA":
        return sba_like_forecast(y, horizon)
    if model_name == "ADIDA":
        return adida_like_forecast(y, horizon)
    if model_name == "Holt-Winters":
        return holt_winters_forecast(y, horizon)
    if model_name == "ARIMA":
        return arima_forecast(y, horizon)
    return moving_average_forecast(pd.Series(y), horizon)


def model_pool(stype):
    if stype == "intermittent":
        return ["Croston", "TSB", "SBA", "ADIDA", "Moving Average"]
    if stype == "lumpy":
        return ["TSB", "SBA", "ADIDA", "Croston", "Moving Average"]
    if stype == "seasonal":
        return ["Holt-Winters", "ARIMA", "Moving Average"]
    if stype == "smooth":
        return ["ARIMA", "Holt-Winters", "Moving Average"]
    return ["Moving Average", "ARIMA", "Holt-Winters"]


def backtest_model(y, model_name, horizon):
    train, test = train_test_split_series(pd.Series(y), horizon)
    if len(test) == 0 or len(train) == 0:
        return np.nan, np.nan, np.nan, np.nan
    pred = forecast_with_model(train, model_name, len(test))
    pred = np.asarray(pred, dtype=float)[:len(test)]
    return safe_wape(test.values, pred), safe_rmse(test.values, pred), safe_bias(test.values, pred), tracking_signal(test.values, pred)


def choose_best_model(y, horizon):
    stype = series_type(y)
    candidates = model_pool(stype)
    h = max(1, min(horizon, max(1, len(y) // 4)))
    rows = []
    for m in candidates:
        wape, rmse, bias, ts = backtest_model(y, m, h)
        rows.append((m, wape, rmse, bias, ts))
    valid = [r for r in rows if not pd.isna(r[1])]
    best = sorted(valid, key=lambda x: (x[1], abs(x[3]) if not pd.isna(x[3]) else 9999, x[2]))[0][0] if valid else "Moving Average"
    return best, pd.DataFrame(rows, columns=["model", "wape", "rmse", "bias", "tracking_signal"]), stype


def rolling_backtest(series, model_name, horizon, folds=4):
    y = pd.Series(series).reset_index(drop=True)
    rows = []
    if len(y) < horizon + 10:
        return pd.DataFrame()
    endpoints = np.linspace(len(y) - horizon, max(horizon + 6, len(y) - horizon * folds), num=folds, dtype=int)
    endpoints = sorted(set([int(x) for x in endpoints if x > 6]))
    for i, end in enumerate(endpoints, start=1):
        train = y.iloc[:end]
        test = y.iloc[end:end+horizon]
        if len(test) == 0:
            continue
        pred = forecast_with_model(train, model_name, len(test))
        rows.append({
            "fold": i,
            "wape": safe_wape(test.values, pred),
            "rmse": safe_rmse(test.values, pred),
            "bias": safe_bias(test.values, pred),
            "tracking_signal": tracking_signal(test.values, pred)
        })
    return pd.DataFrame(rows)


def future_band(forecast, hist):
    s = pd.Series(forecast).astype(float)
    hist = pd.Series(hist).astype(float)
    spread = max(float(hist.std()) * 0.6 if len(hist) > 1 else 0.0, float(s.std()) if len(s) > 1 else float(s.mean()) * 0.25, 1.0)
    return pd.DataFrame({"forecast": s, "lower": np.maximum(s - 1.28 * spread, 0), "upper": np.maximum(s + 1.28 * spread, 0)})


def confidence_from_error(wape):
    if pd.isna(wape):
        return "Medium"
    if wape <= 15:
        return "High"
    if wape <= 30:
        return "Medium"
    return "Low"


def model_reason(stype, model):
    reasons = {
        ("intermittent", "Croston"): "Sparse demand with many zero weeks; Croston-style logic is appropriate.",
        ("intermittent", "TSB"): "Intermittent demand with changing occurrence probability; TSB-style logic helps.",
        ("intermittent", "SBA"): "Intermittent demand where Croston bias adjustment is useful.",
        ("lumpy", "ADIDA"): "Erratic demand benefits from aggregation before forecasting.",
        ("lumpy", "TSB"): "Lumpy demand with irregular arrivals favors occurrence-size separation.",
        ("seasonal", "Holt-Winters"): "Weekly history shows repeating pattern and level/trend structure.",
        ("seasonal", "ARIMA"): "Seasonal or autocorrelated pattern performed better in backtesting.",
        ("smooth", "ARIMA"): "Relatively smooth demand with temporal structure favored ARIMA in backtesting.",
        ("smooth", "Holt-Winters"): "Stable level and trend favored exponential smoothing.",
    }
    return reasons.get((stype, model), "Chosen because it achieved the best backtest trade-off across WAPE, bias, and RMSE.")


def create_sku_result(df, sku, horizon, exclude_promo, selected_category):
    sdf = df[df["sku"] == sku].copy()
    if selected_category != "All categories":
        sdf = sdf[sdf["category"] == selected_category]
    if exclude_promo:
        sdf = sdf[sdf["promo"] == 0]
    if sdf.empty or len(sdf) < 6:
        return None
    series = sdf.set_index("date")["sales"].sort_index().asfreq("W-MON", fill_value=0.0)
    best_model, score_df, stype = choose_best_model(series, horizon)
    pred = forecast_with_model(series, best_model, horizon)
    wape, rmse, bias, ts = backtest_model(series, best_model, max(1, min(horizon, max(1, len(series)//4))))
    band = future_band(pred, series)
    fc_dates = pd.date_range(start=series.index.max() + pd.Timedelta(days=7), periods=horizon, freq="W-MON")
    fc_df = pd.DataFrame({
        "date": fc_dates,
        "sku": sku,
        "category": sdf["category"].iloc[0],
        "series_type": stype,
        "model": best_model,
        "forecast": np.maximum(band["forecast"].values, 0),
        "lower": np.maximum(band["lower"].values, 0),
        "upper": np.maximum(band["upper"].values, 0),
    })
    hist = series.reset_index()
    hist.columns = ["date", "actual"]
    hist["promo_weeks"] = int((sdf["promo"] == 1).sum())
    return {
        "sku": sku,
        "category": sdf["category"].iloc[0],
        "series_type": stype,
        "model": best_model,
        "reason": model_reason(stype, best_model),
        "wape": wape,
        "rmse": rmse,
        "bias": bias,
        "tracking_signal": ts,
        "confidence": confidence_from_error(wape),
        "history": hist,
        "forecast": fc_df,
        "scores": score_df,
        "backtest": rolling_backtest(series, best_model, max(4, min(horizon, 8)), folds=4),
    }

st.title("ForecastIQ Hybrid")
st.caption("Hybrid weekly forecasting for smooth, seasonal, intermittent, and lumpy demand.")

with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    use_sample = st.checkbox("Use built-in sample data", value=False)
    st.divider()
    st.header("Planning controls")
    top_n = st.slider("Pareto top N SKUs", min_value=5, max_value=100, value=20, step=1)
    horizon = st.slider("Forecast horizon (weeks)", min_value=4, max_value=52, value=12, step=1)
    exclude_promo = st.checkbox("Exclude promo weeks from training", value=False)
    run = st.button("Run forecast")

if uploaded is not None:
    raw = load_data(uploaded)
elif use_sample:
    raw = sample_data()
else:
    raw = None

if raw is None:
    st.info("Upload a CSV or enable built-in sample data to begin.")
    st.stop()

weekly = weekly_aggregate(raw)
with st.sidebar:
    categories = ["All categories"] + sorted(weekly["category"].dropna().astype(str).unique().tolist())
    selected_category = st.selectbox("Category", categories, index=0)

filtered = weekly[weekly["category"] == selected_category].copy() if selected_category != "All categories" else weekly.copy()
selected_skus, sku_vol = pareto_skus(filtered, min(top_n, filtered["sku"].nunique()))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{len(filtered):,}")
c2.metric("SKUs", f"{filtered['sku'].nunique():,}")
c3.metric("History", f"{int(filtered['date'].nunique())} weeks")
c4.metric("Top SKUs", f"{len(selected_skus)}")

st.subheader("Pareto view")
st.dataframe(sku_vol.head(15), use_container_width=True)

if not run:
    st.stop()

results = []
for sku in selected_skus:
    res = create_sku_result(weekly, sku, horizon, exclude_promo, selected_category)
    if res:
        results.append(res)

if not results:
    st.warning("No forecasts could be produced from the selected data.")
    st.stop()

summary_df = pd.DataFrame([{
    "SKU": r["sku"],
    "Category": r["category"],
    "Series Type": r["series_type"],
    "Model": r["model"],
    "WAPE %": round(r["wape"], 2) if not pd.isna(r["wape"]) else None,
    "Bias %": round(r["bias"], 2) if not pd.isna(r["bias"]) else None,
    "Tracking Signal": round(r["tracking_signal"], 2) if not pd.isna(r["tracking_signal"]) else None,
    "RMSE": round(r["rmse"], 2) if not pd.isna(r["rmse"]) else None,
    "Confidence": r["confidence"],
} for r in results])

st.subheader("Planner cockpit")
selected_sku = st.selectbox("SKU", summary_df["SKU"].tolist())
selected = next(r for r in results if r["sku"] == selected_sku)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Forecast period", f"Next {horizon} weeks")
k2.metric("Average forecast", f"{selected['forecast']['forecast'].mean():,.1f}")
k3.metric("Series type", selected["series_type"].title())
k4.metric("Model", selected["model"])

st.caption(selected["reason"])

col1, col2 = st.columns([3, 1])
with col1:
    hist = selected["history"]
    fc = selected["forecast"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["date"], y=hist["actual"], mode="lines", name="Historical", line=dict(color="#9ca3af")))
    fig.add_trace(go.Scatter(x=fc["date"], y=fc["forecast"], mode="lines+markers", name=f"Forecast ({selected['model']})", line=dict(color="#60a5fa")))
    fig.add_trace(go.Scatter(x=pd.concat([fc["date"], fc["date"][::-1]]), y=pd.concat([fc["upper"], fc["lower"][::-1]]), fill="toself", fillcolor="rgba(96,165,250,0.15)", line=dict(color="rgba(255,255,255,0)"), name="Confidence band", hoverinfo="skip"))
    fig.update_layout(template="plotly_dark", height=520, margin=dict(l=20, r=20, t=30, b=20), legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)
with col2:
    st.write("**Exception flags**")
    flags = []
    if not pd.isna(selected["bias"]) and abs(selected["bias"]) > 10:
        flags.append("Bias > 10%")
    if not pd.isna(selected["tracking_signal"]) and abs(selected["tracking_signal"]) > 4:
        flags.append("Tracking signal out of control")
    if selected["series_type"] in ["intermittent", "lumpy"]:
        flags.append(f"{selected['series_type'].title()} demand")
    if int(selected["history"]["promo_weeks"].iloc[0]) > 0:
        flags.append("Promo history present")
    if flags:
        for f in flags:
            st.write(f"- {f}")
    else:
        st.write("No major flags")

st.subheader("Forecast performance")
st.dataframe(summary_df, use_container_width=True)

st.subheader("Model scorecard")
st.dataframe(selected["scores"].sort_values(["wape", "rmse"]), use_container_width=True)

st.subheader("Rolling backtest")
if not selected["backtest"].empty:
    st.dataframe(selected["backtest"], use_container_width=True)
else:
    st.info("Not enough history for rolling backtest.")

st.subheader("Forecast output")
export_df = pd.concat([r["forecast"] for r in results], ignore_index=True)
st.dataframe(export_df.head(50), use_container_width=True)
st.download_button("Export forecast CSV", data=export_df.to_csv(index=False).encode("utf-8"), file_name="forecast_output.csv", mime="text/csv")
st.download_button("Export summary CSV", data=summary_df.to_csv(index=False).encode("utf-8"), file_name="forecast_summary.csv", mime="text/csv")

st.subheader("Top exceptions")
exceptions = summary_df.copy()
exceptions["abs_bias"] = exceptions["Bias %"].abs()
exceptions["abs_ts"] = exceptions["Tracking Signal"].abs()
exceptions = exceptions.sort_values(["abs_bias", "abs_ts", "WAPE %"], ascending=False).head(10)
st.dataframe(exceptions.drop(columns=["abs_bias", "abs_ts"]), use_container_width=True)
