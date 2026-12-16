from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from statsmodels.tsa.seasonal import seasonal_decompose

st.set_page_config(page_title="Pharmacy Sales Forecasting", page_icon="💊", layout="wide")

ROOT = Path(__file__).parent
CLEAN = ROOT / "Dataset" / "pharma_monthly_clean.csv"
HOURLY = ROOT / "Dataset" / "Pharma sales data" / "saleshourly.csv"
DAILY = ROOT / "Dataset" / "Pharma sales data" / "salesdaily.csv"
MODELS = ROOT / "outputs" / "model_comparison.csv"
FUTURE = ROOT / "outputs" / "future_forecast_6_months.csv"
TESTS = ROOT / "outputs" / "test_forecasts.csv"

MINT, CYAN, INDIGO, AMBER, ROSE, INK = "#00D9A5", "#00B4D8", "#5B5FEF", "#FFB703", "#EF476F", "#1B2A41"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
DAYS_FULL = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# code -> (plain-English name, ATC description, typical examples)
DRUGS = {
    "M01AB": ("Diclofenac-type anti-inflammatories", "Non-steroidal anti-inflammatory, acetic acid derivatives", "diclofenac"),
    "M01AE": ("Ibuprofen-type anti-inflammatories", "Non-steroidal anti-inflammatory, propionic acid derivatives", "ibuprofen, naproxen"),
    "N02BA": ("Aspirin-type painkillers", "Other analgesics and antipyretics, salicylic acid derivatives", "aspirin"),
    "N02BE": ("Paracetamol-type painkillers", "Other analgesics and antipyretics, pyrazolones and anilides", "paracetamol"),
    "N05B": ("Anti-anxiety medicines", "Psycholeptics, anxiolytic drugs", "hydroxyzine, diazepam"),
    "N05C": ("Sleeping pills and sedatives", "Psycholeptics, hypnotics and sedatives", "zolpidem"),
    "R03": ("Asthma and COPD medicines", "Drugs for obstructive airway diseases", "salbutamol"),
    "R06": ("Allergy medicines", "Antihistamines for systemic use", "cetirizine, loratadine"),
}
TAG = {"M01AB": "Diclofenac-type", "M01AE": "Ibuprofen-type", "N02BA": "Aspirin-type", "N02BE": "Paracetamol-type",
       "N05B": "Anti-anxiety", "N05C": "Sleep & sedatives", "R03": "Asthma / COPD", "R06": "Allergy"}
CAT_COLORS = dict(zip(DRUGS, [CYAN, INDIGO, MINT, AMBER, "#FB5607", "#8338EC", ROSE, "#2EC4B6"]))
tag = lambda c: f"{TAG[c]} · {c}"
iso = lambda d: pd.Timestamp(d).strftime("%Y-%m-%d")

def rgba(hex_, a):
    h = hex_.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{a})"

def chip(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return ""
    cls, arrow = ("up", "▲") if p >= 0 else ("down", "▼")
    return f'<span class="chip {cls}">{arrow} {abs(p):.1f}%</span>'

# ---------------- SVG art and icons ----------------
HERO_ART = " ".join("""
<svg class="art" viewBox="0 0 420 180" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="xMaxYMid meet">
<circle cx="350" cy="40" r="70" fill="#fff" opacity=".08"/>
<circle cx="395" cy="150" r="48" fill="#fff" opacity=".10"/>
<g opacity=".22"><rect x="40" y="22" width="14" height="46" rx="4" fill="#fff"/><rect x="24" y="38" width="46" height="14" rx="4" fill="#fff"/></g>
<g class="float1"><g transform="translate(232 34) rotate(-35)"><rect width="76" height="28" rx="14" fill="#fff"/><path d="M38 0H62A14 14 0 0 1 62 28H38Z" fill="#FFB703"/></g></g>
<g class="float2"><circle cx="338" cy="104" r="21" fill="#fff"/><line x1="319" y1="104" x2="357" y2="104" stroke="#00B4D8" stroke-width="3" stroke-linecap="round"/></g>
<g class="float1"><g transform="translate(300 12) rotate(25)"><rect width="46" height="18" rx="9" fill="#fff" opacity=".85"/><path d="M23 0H37A9 9 0 0 1 37 18H23Z" fill="#00D9A5"/></g></g>
<path class="ecg" d="M0 158H120L134 158L148 122L162 172L180 96L196 158H262L274 146L286 158H420" fill="none" stroke="#fff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
""".split())

ICONS = {
    "M01AB": '<rect x="7" y="9" width="10" height="12" rx="2"/><rect x="9" y="3.5" width="6" height="4" rx="1"/><line x1="10" y1="14" x2="14" y2="14"/><line x1="10" y1="17" x2="14" y2="17"/>',
    "M01AE": '<g transform="rotate(-40 12 12)"><rect x="3" y="8" width="18" height="8" rx="4"/><line x1="12" y1="8" x2="12" y2="16"/></g>',
    "N02BA": '<circle cx="12" cy="12" r="8.5"/><line x1="6" y1="18" x2="18" y2="6"/>',
    "N02BE": '<circle cx="12" cy="12" r="9"/><line x1="12" y1="7" x2="12" y2="17"/><line x1="7" y1="12" x2="17" y2="12"/>',
    "N05B": '<path d="M20 4C10 4 4 9 4 17c0 1 .2 2 .5 3 1 .3 2 .5 3 .5 8 0 13-6 12.5-16.5z"/><path d="M4.5 20C8 14 12 10 17 8"/>',
    "N05C": '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>',
    "R03": '<path d="M9.59 4.59A2 2 0 1 1 11 8H2m10.59 11.41A2 2 0 1 0 14 16H2m15.73-8.27A2.5 2.5 0 1 1 19.5 12H2"/>',
    "R06": '<circle cx="12" cy="6.5" r="3.2"/><circle cx="17.3" cy="10.4" r="3.2"/><circle cx="15.3" cy="16.6" r="3.2"/><circle cx="8.7" cy="16.6" r="3.2"/><circle cx="6.7" cy="10.4" r="3.2"/><circle cx="12" cy="12" r="1.6"/>',
}

def icon(c, size=22):
    col = CAT_COLORS[c]
    return (f'<span class="ico" style="background:{rgba(col, 0.15)}"><svg width="{size}" height="{size}" '
            f'viewBox="0 0 24 24" fill="none" stroke="{col}" stroke-width="2" stroke-linecap="round" '
            f'stroke-linejoin="round">{ICONS[c]}</svg></span>')

# ---------------- styling ----------------
st.markdown("""
<style>
.stApp {background: #F3F7FB;}
.block-container {padding-top: 1.4rem; max-width: 1500px;}
.hero {position: relative; overflow: hidden; background: linear-gradient(120deg, #00B4D8 0%, #5B5FEF 100%);
       border-radius: 20px; padding: 26px 32px; color: #fff; min-height: 170px;
       box-shadow: 0 8px 24px rgba(91,95,239,.25); margin-bottom: 18px;}
.hero .txt {position: relative; z-index: 2; max-width: 58%;}
.hero .art {position: absolute; right: 16px; top: 0; height: 100%; width: 44%; pointer-events: none;}
.hero .t {font-size: 2.1rem; font-weight: 800; line-height: 1.15;}
.hero .s {opacity: .92; margin: 6px 0 14px 0; font-size: 1rem;}
.pill {display: inline-block; background: rgba(255,255,255,.20); border: 1px solid rgba(255,255,255,.4);
       padding: 3px 14px; border-radius: 999px; margin: 0 8px 6px 0; font-size: .8rem; font-weight: 600;}
.kpi {background: #fff; border-radius: 16px; padding: 14px 16px; height: 150px; overflow: hidden;
      border-top: 4px solid var(--c); box-shadow: 0 2px 12px rgba(27,42,65,.08);}
.kpi h4 {margin: 0 0 4px 0; font-size: .68rem; color: #6B7C93; font-weight: 700; white-space: nowrap;
         text-transform: uppercase; letter-spacing: .05em;}
.kpi .v {font-size: 1.7rem; font-weight: 800; color: #1B2A41; line-height: 1.25;}
.kpi .s {font-size: .78rem; color: #6B7C93; margin-top: 4px;}
.chip {padding: 2px 8px; border-radius: 999px; font-size: .75rem; font-weight: 700; margin-right: 4px;}
.up {color: #0B8F5B; background: #E3F7EE;} .down {color: #C62828; background: #FDEAEA;}
.band {margin: -4px -4px 10px -4px; padding: 9px 16px; border-radius: 10px; color: #fff; font-weight: 700; font-size: .95rem;}
.band.mint {background: linear-gradient(90deg, #00D9A5, #00B4D8);}
.band.cyan {background: linear-gradient(90deg, #00B4D8, #5B5FEF);}
.insight {background: #fff; border-radius: 16px; padding: 14px 16px; border-left: 5px solid var(--c);
          min-height: 150px; box-shadow: 0 2px 12px rgba(27,42,65,.08);}
.insight b.h {display: block; font-size: .95rem; margin-bottom: 4px; color: #1B2A41;}
.insight span {font-size: .85rem; color: #4A5B73;}
.ico {display: inline-flex; align-items: center; justify-content: center; width: 40px; height: 40px;
      border-radius: 12px; margin-right: 10px; flex-shrink: 0;}
.mcard-h {display: flex; align-items: center; min-height: 84px;}
.mcard-h .n {font-weight: 700; line-height: 1.2; color: #1B2A41;}
.mcard-h .c {font-size: .75rem; color: #6B7C93; margin-top: 2px;}
@keyframes draw {to {stroke-dashoffset: 0;}}
@keyframes floaty {0%, 100% {transform: translateY(0);} 50% {transform: translateY(-8px);}}
.ecg {stroke-dasharray: 600; stroke-dashoffset: 600; animation: draw 3.2s linear infinite;}
.float1 {animation: floaty 5s ease-in-out infinite;}
.float2 {animation: floaty 6.5s ease-in-out infinite reverse;}
div[data-testid="stVerticalBlockBorderWrapper"] {background: #fff; border-radius: 16px;
     border: 1px solid #E3EAF3; box-shadow: 0 2px 10px rgba(27,42,65,.05);}
</style>
""", unsafe_allow_html=True)

def kpi(col, title, value, sub="", chip_html="", color=CYAN):
    col.markdown(f'<div class="kpi" style="--c:{color}"><h4>{title}</h4><div class="v">{value}</div>'
                 f'<div class="s">{chip_html}{sub}</div></div>', unsafe_allow_html=True)

def insight(col, icon_, title, text, color=CYAN):
    col.markdown(f'<div class="insight" style="--c:{color}"><b class="h">{icon_} {title}</b><span>{text}</span></div>',
                 unsafe_allow_html=True)

def card(title, tone="mint"):
    box = st.container(border=True)
    box.markdown(f'<div class="band {tone}">{title}</div>', unsafe_allow_html=True)
    return box

def style(fig, h=420):
    fig.update_layout(template="plotly_white", height=h, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.12, x=0), font=dict(size=13, color=INK))
    fig.update_xaxes(gridcolor="#E8EEF5", zeroline=False)
    fig.update_yaxes(gridcolor="#E8EEF5", zeroline=False)
    return fig

# ---------------- data ----------------
missing = [p.name for p in (CLEAN, MODELS, FUTURE, TESTS) if not p.exists()]
if missing:
    st.error(f"Missing files: {missing}. Run the notebook cells that save them first.")
    st.stop()

@st.cache_data
def load():
    clean = pd.read_csv(CLEAN, parse_dates=["date"]).set_index("date")
    models = pd.read_csv(MODELS)
    future = pd.read_csv(FUTURE, parse_dates=["date"]).set_index("date")
    tests = pd.read_csv(TESTS, parse_dates=["date"]).set_index("date")
    return clean, models, future, tests

@st.cache_data
def load_hourly():
    h = pd.read_csv(HOURLY)
    h["dt"] = pd.to_datetime(h["datum"])
    return h

@st.cache_data
def load_daily():
    d = pd.read_csv(DAILY)
    d["dt"] = pd.to_datetime(d["datum"], format="%m/%d/%Y")
    return d

@st.cache_data
def seasonal_effect(total: pd.Series, test_size: int = 6):
    dec = seasonal_decompose(total.iloc[:-test_size], model="additive", period=12)   # training data only
    return dec.seasonal.groupby(dec.seasonal.index.month).mean()

def hourly_stats(yr, sel):
    h = load_hourly()
    h = h[(h["dt"].dt.year >= yr[0]) & (h["dt"].dt.year <= yr[1])]
    tot = h[sel].sum(axis=1)
    hr, dow = h["dt"].dt.hour, h["dt"].dt.dayofweek
    pvh = tot.groupby([dow, hr]).mean().unstack().reindex(columns=range(7, 22))
    hour_avg = tot.groupby(hr).mean().reindex(range(7, 22))
    daily = tot.groupby(h["dt"].dt.normalize()).sum()
    dow_avg = daily.groupby(daily.index.dayofweek).mean()
    return pvh, hour_avg, dow_avg

clean, models, future, tests = load()
years = sorted({int(y) for y in clean.index.year})
best = models.sort_values("RMSE").iloc[0]
growth = {c: (clean[c].iloc[-12:].sum() / clean[c].iloc[-24:-12].sum() - 1) * 100 for c in DRUGS}
has_hourly = HOURLY.exists()

# ---------------- sidebar slicers ----------------
with st.sidebar:
    st.markdown("### 🎛️ Filters")
    yr = st.slider("Years", years[0], years[-1], (years[0], years[-1]))
    picked = st.pills("Medicine groups", list(DRUGS), selection_mode="multi", default=list(DRUGS),
                      format_func=tag)
    show_avg = st.checkbox("Show 12-month average", True)
    fc_model = st.radio("Forecast to show", ["ARIMA", "SARIMA", "Both"], index=2, horizontal=True)
    show_ci = st.checkbox("Show SARIMA 95% interval", True)
    st.caption("Forecasts are for total sales of all 8 groups.")

sel = [c for c in DRUGS if c in (picked or [])]
if not sel:
    st.warning("Pick at least one medicine group in the sidebar.")
    st.stop()

view = clean.loc[(clean.index.year >= yr[0]) & (clean.index.year <= yr[1])]
series = view[sel].sum(axis=1)
full = clean[sel].sum(axis=1)
by_month = series.groupby(series.index.month).mean()
peak_m, low_m = by_month.idxmax(), by_month.idxmin()

# comparison numbers for KPI chips and gauges
l12, p12 = full.iloc[-12:].sum(), full.iloc[-24:-12].sum()
chg12 = (l12 / p12 - 1) * 100
prev_dates = [d - pd.DateOffset(years=1) for d in future.index]
ly_vals = clean["sales"].reindex(prev_dates).values
fc_vs_ly = (future["ARIMA"].sum() / np.nansum(ly_vals) - 1) * 100

# ---------------- hero + KPI cards ----------------
st.markdown(f"""
<div class="hero">
{HERO_ART}
<div class="txt">
<div class="t">💊 Pharmacy Sales Forecasting Dashboard</div>
<div class="s">Monthly sales of 8 medicine groups, {clean.index.min():%b %Y} to {clean.index.max():%b %Y} · forecast {future.index.min():%b %Y} to {future.index.max():%b %Y}</div>
<span class="pill">{len(clean)} months of data</span><span class="pill">8 medicine groups</span><span class="pill">Best model: {best['Model']} (RMSE {best['RMSE']:.0f})</span>
</div>
</div>
""", unsafe_allow_html=True)

k = st.columns(6)
kpi(k[0], "Units sold", f"{series.sum():,.0f}", f"{yr[0]}–{yr[1]}", color=CYAN)
kpi(k[1], "Last 12 months", f"{l12:,.0f}", "vs previous 12", chip(chg12), color=MINT)
kpi(k[2], "Peak month", MONTHS[peak_m - 1], f"avg {by_month.max():,.0f} units", color=INDIGO)
kpi(k[3], "Slowest month", MONTHS[low_m - 1], f"avg {by_month.min():,.0f} units", color=AMBER)
kpi(k[4], "Next 6 months", f"{future['ARIMA'].sum():,.0f}", "vs same months last year", chip(fc_vs_ly), color=ROSE)
kpi(k[5], "Best model (test)", best["Model"], f"RMSE {best['RMSE']:.0f}", color="#8338EC")
st.write("")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["🏠 Overview", "🗓️ Seasonality", "💊 Medicine Groups", "⏰ Busiest Times", "🏆 Model Lab", "ℹ️ About"])

# ---------------- tab 1: overview ----------------
with tab1:
    best_g = max(sel, key=lambda c: growth[c])
    g_units = clean[best_g].iloc[-12:].sum()
    small = " (small base, so treat with care)" if g_units < 500 else ""
    i = st.columns(4)
    insight(i[0], "🍂", "Stock-up month",
            f"<b>{MONTHS[peak_m - 1]}</b> is the busiest month: about {by_month.max():,.0f} units on average, "
            f"{(by_month.max() / by_month.mean() - 1) * 100:.0f}% above a typical month.", INDIGO)
    insight(i[1], "🌿", "Slow season",
            f"<b>{MONTHS[low_m - 1]}</b> is the slowest month ({by_month.min():,.0f} units, "
            f"{(1 - by_month.min() / by_month.mean()) * 100:.0f}% below typical). Good for leave and smaller orders.", AMBER)
    insight(i[2], "🚀", "Fastest-growing group",
            f"<b>{TAG[best_g]}</b> grew {growth[best_g]:.0f}% in the last 12 months vs the 12 before{small}.", MINT)
    if has_hourly:
        pvh, hour_avg, dow_avg = hourly_stats(yr, sel)
        bh, bd = int(hour_avg.idxmax()), int(dow_avg.idxmax())
        insight(i[3], "⏰", "Busiest times",
                f"<b>{DAYS_FULL[bd]}</b> is the busiest day and <b>{bh}:00–{bh + 1}:00</b> the busiest hour. "
                f"Plan staffing around them.", CYAN)
    else:
        insight(i[3], "⏰", "Busiest times", "Add saleshourly.csv to the Dataset folder to unlock this.", CYAN)
    st.write("")

    with card("Sales trend and 6-month forecast", "mint"):
        roll = full.rolling(12).mean().loc[series.index]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=series.index, y=series.values, mode="lines+markers", name="Monthly sales",
                                 line=dict(color=CYAN, width=3), marker=dict(size=5),
                                 fill="tozeroy", fillcolor="rgba(0,180,216,0.08)"))
        if show_avg:
            fig.add_trace(go.Scatter(x=roll.index, y=roll.values, mode="lines", name="12-month average",
                                     line=dict(color=AMBER, width=3, dash="dash")))
        imp = series[view["was_imputed"].astype(bool)]
        if len(imp):
            fig.add_trace(go.Scatter(x=imp.index, y=imp.values, mode="markers", name="Imputed (data gap)",
                                     marker=dict(color="#D62828", size=11, symbol="x")))
        show_fc = (len(sel) == len(DRUGS)) and (yr[1] == years[-1])
        if show_fc:
            last_d, last_v = series.index[-1], series.iloc[-1]
            fx = [last_d] + list(future.index)
            if fc_model in ("ARIMA", "Both"):
                fig.add_trace(go.Scatter(x=fx, y=[last_v] + list(future["ARIMA"]), mode="lines+markers",
                                         name="ARIMA forecast", line=dict(color=INDIGO, width=3, dash="dot"),
                                         marker=dict(symbol="square", size=7)))
            if fc_model in ("SARIMA", "Both"):
                fig.add_trace(go.Scatter(x=fx, y=[last_v] + list(future["SARIMA"]), mode="lines+markers",
                                         name="SARIMA forecast", line=dict(color=ROSE, width=3, dash="dot"),
                                         marker=dict(symbol="square", size=7)))
                if show_ci:
                    fig.add_trace(go.Scatter(x=future.index, y=future["SARIMA_upper"], mode="lines",
                                             line=dict(width=0), showlegend=False, hoverinfo="skip"))
                    fig.add_trace(go.Scatter(x=future.index, y=future["SARIMA_lower"], mode="lines",
                                             line=dict(width=0), fill="tonexty", fillcolor="rgba(239,71,111,0.15)",
                                             name="SARIMA 95% interval", hoverinfo="skip"))
            fig.add_shape(type="rect", x0=iso(future.index[0]), x1=iso(future.index[-1]), y0=0, y1=1,
                          xref="x", yref="y domain", fillcolor="#5B5FEF", opacity=0.07, line_width=0, layer="below")
            fig.add_annotation(x=iso(future.index[0]), y=1, xref="x", yref="y domain", text="Forecast period",
                               showarrow=False, xanchor="left", yanchor="top", font=dict(size=12, color="#6B7C93"))
        fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.06),
                         rangeselector=dict(bgcolor="#EAF3FA", buttons=[
                             dict(count=6, label="6M", step="month", stepmode="backward"),
                             dict(count=1, label="1Y", step="year", stepmode="backward"),
                             dict(count=2, label="2Y", step="year", stepmode="backward"),
                             dict(step="all", label="All")]))
        fig.update_yaxes(title_text="Units sold")
        st.plotly_chart(style(fig, 540), key="trend")
        if not show_fc:
            st.info("Forecast lines appear when all 8 groups are selected and the year range ends in 2019.")

    with card("Performance gauges", "cyan"):
        def gauge(title, value, lo, hi, steps, suffix=""):
            f = go.Figure(go.Indicator(
                mode="gauge+number", value=value,
                number=dict(suffix=suffix, valueformat=".1f", font=dict(size=34)),
                title=dict(text=title, font=dict(size=14)),
                gauge=dict(axis=dict(range=[lo, hi]), bar=dict(color=INDIGO), steps=steps)))
            f.update_layout(height=230, margin=dict(l=25, r=25, t=60, b=10),
                            paper_bgcolor="rgba(0,0,0,0)", font=dict(color=INK))
            return f

        up_down = [dict(range=[-20, 0], color="#FDEAEA"), dict(range=[0, 20], color="#E3F7EE")]
        acc_steps = [dict(range=[0, 70], color="#FDEAEA"), dict(range=[70, 90], color="#FFF3D6"),
                     dict(range=[90, 100], color="#E3F7EE")]
        g1, g2, g3 = st.columns(3)
        g1.plotly_chart(gauge("Best model accuracy (100 − MAPE)", 100 - best["MAPE (%)"], 0, 100, acc_steps, "%"), key="g1")
        g2.plotly_chart(gauge("Last 12 months vs previous 12", chg12, -20, 20, up_down, "%"), key="g2")
        g3.plotly_chart(gauge("Next 6 months vs last year (ARIMA)", fc_vs_ly, -20, 20, up_down, "%"), key="g3")
        st.caption("Accuracy is measured on the 6-month test window only, so treat it as indicative.")

    left, right = st.columns([3, 2])
    with left:
        with card("Next 6 months vs the same months last year", "cyan"):
            mlabels = [d.strftime("%b %Y") for d in future.index]
            vs = go.Figure()
            vs.add_trace(go.Bar(x=mlabels, y=ly_vals, name="Last year (actual)", marker_color="#B8C4D6"))
            vs.add_trace(go.Bar(x=mlabels, y=future["ARIMA"], name="ARIMA forecast", marker_color=INDIGO))
            vs.add_trace(go.Bar(x=mlabels, y=future["SARIMA"], name="SARIMA forecast", marker_color=ROSE))
            vs.update_layout(barmode="group")
            vs.update_yaxes(title_text="Units")
            st.plotly_chart(style(vs, 360), key="vsly")
            pk = int(np.nanargmax(ly_vals))
            st.caption(f"Last year's comparison months include a spike of {ly_vals[pk]:,.0f} units in "
                       f"{prev_dates[pk]:%b %Y}, so part of the gap is a high base.")
    with right:
        with card("Recommendations", "mint"):
            st.markdown(f"""
- **Stock up before {MONTHS[peak_m - 1]}**, and keep December–January stock elevated.
- **Plan lean in June–August** (reduce orders, schedule leave).
- **Models disagree on October 2019:** ARIMA ≈ {future['ARIMA'].iloc[0]:,.0f}, SARIMA ≈ {future['SARIMA'].iloc[0]:,.0f} units. For critical medicines plan for the higher case.
- **Paracetamol-type painkillers (N02BE) are about half of all sales.** Protect availability first.
- **Refit monthly** and track forecast vs actual. Treat forecasts as guidance: only 69 months from one pharmacy.
""")
            tbl = future.round(0).astype(int)
            tbl.index = tbl.index.strftime("%b %Y")
            tbl.columns = [c.replace("_", " ") for c in tbl.columns]
            with st.expander("Forecast table (units)"):
                st.dataframe(tbl)

# ---------------- tab 2: seasonality ----------------
with tab2:
    a, b = st.columns([3, 2])
    pv = (series.to_frame("v").assign(yr=series.index.year, mo=series.index.month)
          .pivot(index="yr", columns="mo", values="v"))
    with a:
        with card("Heatmap: units per month", "mint"):
            hm = go.Figure(go.Heatmap(
                z=pv.values, x=[MONTHS[m - 1] for m in pv.columns], y=[str(y) for y in pv.index],
                colorscale=[[0, "#E6F7FB"], [0.5, "#00B4D8"], [1, "#5B5FEF"]], showscale=False,
                texttemplate="%{z:.0f}", hovertemplate="%{y} %{x}: %{z:.0f} units<extra></extra>"))
            hm.update_yaxes(type="category", autorange="reversed")
            st.plotly_chart(style(hm, 400), key="heat")
    with b:
        with card("Seasonal effect (all groups)", "cyan"):
            se = seasonal_effect(clean["sales"])
            sb = go.Figure(go.Bar(x=MONTHS, y=se.values, marker_color=[MINT if v > 0 else ROSE for v in se.values],
                                  text=[f"{v:+.0f}" for v in se.values], textposition="outside", cliponaxis=False))
            sb.update_yaxes(title_text="Units above / below average")
            st.plotly_chart(style(sb, 400), key="seas")
    with card("A typical year: average with min–max range across years", "mint"):
        xm = [MONTHS[m - 1] for m in pv.columns]
        ty = go.Figure()
        ty.add_trace(go.Scatter(x=xm, y=pv.max().values, mode="lines", line=dict(width=0),
                                showlegend=False, hoverinfo="skip"))
        ty.add_trace(go.Scatter(x=xm, y=pv.min().values, mode="lines", line=dict(width=0), fill="tonexty",
                                fillcolor="rgba(0,180,216,0.18)", name="Min–max across years"))
        ty.add_trace(go.Scatter(x=xm, y=pv.mean().values, mode="lines+markers", name="Typical year (average)",
                                line=dict(color=INDIGO, width=3)))
        ty.update_yaxes(title_text="Units sold")
        st.plotly_chart(style(ty, 340), key="typical")
    st.caption("Seasonal effect comes from the training period only (Jan 2014 – Mar 2019), additive decomposition, period 12.")

# ---------------- tab 3: medicine groups ----------------
with tab3:
    cat_view = view[sel].sum().sort_values(ascending=False)
    a, b = st.columns([3, 2])
    with a:
        with card("Sales over time by group", "mint"):
            area = go.Figure()
            for c in sel:
                area.add_trace(go.Scatter(x=view.index, y=view[c], name=tag(c), stackgroup="one", mode="lines",
                                          line=dict(width=0.6, color=CAT_COLORS[c])))
            area.update_yaxes(title_text="Units sold")
            style(area, 480)
            area.update_layout(legend=dict(orientation="h", y=-0.18, x=0), margin=dict(b=110))
            st.plotly_chart(area, key="area")
    with b:
        with card("Share of sales", "cyan"):
            pie = go.Figure(go.Pie(labels=[tag(c) for c in cat_view.index], values=cat_view.values, hole=0.58,
                                   textinfo="percent", marker=dict(colors=[CAT_COLORS[c] for c in cat_view.index])))
            pie.update_layout(showlegend=False)
            st.plotly_chart(style(pie, 480), key="pie")

    with card("Growth: last 12 months vs the previous 12", "mint"):
        gs = pd.Series({c: growth[c] for c in sel}).sort_values()
        gb = go.Figure(go.Bar(x=gs.values, y=[tag(c) for c in gs.index], orientation="h",
                              marker_color=[MINT if v >= 0 else ROSE for v in gs.values],
                              text=[f"{v:+.1f}%" for v in gs.values], textposition="outside", cliponaxis=False))
        gb.update_xaxes(title_text="% change in units", range=[min(gs.min() * 1.4, -5), max(gs.max() * 1.3, 5)])
        st.plotly_chart(style(gb, 340), key="growth")
        st.caption("Groups with small volumes (for example sleeping pills) can show large percentages from few units.")

    st.markdown("#### Medicine cards")
    cols = st.columns(4)
    for n, c in enumerate(sel):
        with cols[n % 4]:
            with st.container(border=True):
                st.markdown(f'<div class="mcard-h">{icon(c)}<div><div class="n">{DRUGS[c][0]}</div>'
                            f'<div class="c">{c} · e.g. {DRUGS[c][2]}</div></div></div>', unsafe_allow_html=True)
                st.markdown(f"<span style='font-size:1.4rem;font-weight:800'>{view[c].sum():,.0f}</span> units "
                            f"{chip(growth[c])}", unsafe_allow_html=True)
                sp = go.Figure(go.Scatter(x=view.index, y=view[c], mode="lines",
                                          line=dict(color=CAT_COLORS[c], width=2),
                                          fill="tozeroy", fillcolor=rgba(CAT_COLORS[c], 0.15)))
                sp.update_xaxes(visible=False)
                sp.update_yaxes(visible=False)
                sp.update_layout(height=90, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                                 paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(sp, key=f"sp_{c}", config={"displayModeBar": False})

    with card("Year by year: how each group's sales moved (press Play)", "cyan"):
        ann = clean[sel].groupby(clean.index.year).sum()
        order = ann.sum().sort_values().index.tolist()          # fixed order, biggest at the top
        xmax = ann.max().max() * 1.18

        def bars(y):
            return go.Bar(x=[ann.loc[y, c] for c in order], y=[tag(c) for c in order], orientation="h",
                          marker_color=[CAT_COLORS[c] for c in order],
                          text=[f"{ann.loc[y, c]:,.0f}" for c in order], textposition="outside", cliponaxis=False)

        yrs = list(ann.index)
        race = go.Figure(data=[bars(yrs[0])], frames=[go.Frame(data=[bars(y)], name=str(y)) for y in yrs])
        race.update_xaxes(range=[0, xmax])
        style(race, 620)
        race.update_layout(
            margin=dict(l=10, r=10, t=70, b=130),
            updatemenus=[dict(type="buttons", direction="right", showactive=False, x=0.0, y=1.14,
                              xanchor="left", yanchor="bottom", buttons=[
                dict(label="▶ Play", method="animate",
                     args=[None, {"frame": {"duration": 1100, "redraw": True},
                                  "transition": {"duration": 600}, "fromcurrent": True}]),
                dict(label="⏸ Pause", method="animate",
                     args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}])])],
            sliders=[dict(x=0.05, len=0.9, y=-0.1, currentvalue=dict(prefix="Year: ", xanchor="left"),
                          steps=[dict(method="animate", label=str(y),
                                      args=[[str(y)], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}])
                                 for y in yrs])])
        st.plotly_chart(race, key="race")
        st.caption("2019 covers January–September only. Uses the selected medicine groups, all years.")
# ---------------- tab 4: busiest times ----------------
with tab4:
    if not has_hourly:
        st.info("Put saleshourly.csv in Dataset/Pharma sales data/ to unlock the hourly charts.")
    else:
        pvh, hour_avg, dow_avg = hourly_stats(yr, sel)
        a, b = st.columns([3, 2])
        with a:
            with card("When do customers buy? Average units per hour", "mint"):
                hh = go.Figure(go.Heatmap(
                    z=pvh.values, x=[f"{h}:00" for h in pvh.columns], y=DAYS,
                    colorscale=[[0, "#F3F7FB"], [0.5, "#00B4D8"], [1, "#5B5FEF"]], showscale=True,
                    colorbar=dict(title="Units/hr", thickness=12),
                    hovertemplate="%{y} %{x}: %{z:.1f} units/hr<extra></extra>"))
                hh.update_yaxes(autorange="reversed")
                st.plotly_chart(style(hh, 380), key="hourheat")
        with b:
            with card("Average units by day of week", "cyan"):
                dmax = dow_avg.idxmax()
                db = go.Figure(go.Bar(x=DAYS, y=dow_avg.values,
                                      marker_color=[INDIGO if i_ == dmax else "#B8D8F0" for i_ in range(7)],
                                      text=[f"{v:,.0f}" for v in dow_avg.values], textposition="outside",
                                      cliponaxis=False))
                db.update_yaxes(title_text="Units per day", range=[0, dow_avg.max() * 1.18])
                st.plotly_chart(style(db, 380), key="dow")
        with card("Average units by hour of day", "mint"):
            hb = go.Figure(go.Bar(x=[f"{h}:00" for h in hour_avg.index], y=hour_avg.values,
                                  marker_color=[MINT if v >= hour_avg.quantile(0.8) else "#B8D8F0" for v in hour_avg.values]))
            hb.update_yaxes(title_text="Units per hour")
            st.plotly_chart(style(hb, 300), key="hourbar")
        top_h = sorted(int(h) for h in hour_avg.nlargest(3).index)
        st.success(f"Staffing hint: {DAYS_FULL[int(dow_avg.idxmax())]} is the busiest day "
                   f"({(dow_avg.max() / dow_avg.mean() - 1) * 100:.0f}% above the average day) and "
                   f"{DAYS_FULL[int(dow_avg.idxmin())]} the quietest. The three busiest hours are "
                   f"{', '.join(f'{h}:00' for h in top_h)}. Heatmap cells near zero show closed hours.")

    if DAILY.exists():
        d = load_daily()
        cal_year = st.selectbox("Calendar year", [int(y) for y in sorted(d["dt"].dt.year.unique(), reverse=True)],
                                key="calyear")
        with card(f"Daily sales calendar, {cal_year} (darker = busier day)", "cyan"):
            dd = d[d["dt"].dt.year == cal_year]
            first = pd.Timestamp(cal_year, 1, 1).weekday()
            wk = (dd["dt"].dt.dayofyear.values - 1 + first) // 7
            wd = dd["dt"].dt.dayofweek.values
            z = np.full((7, 54), np.nan)
            txt = np.full((7, 54), "", dtype=object)
            z[wd, wk] = dd[sel].sum(axis=1).values
            txt[wd, wk] = dd["dt"].dt.strftime("%d %b %Y").values
            ticks = [(pd.Timestamp(cal_year, m, 1).dayofyear - 1 + first) // 7 for m in range(1, 13)]
            cal = go.Figure(go.Heatmap(
                z=z, text=txt, x=list(range(54)), y=DAYS, xgap=3, ygap=3,
                colorscale=[[0, "#E6F7FB"], [0.5, "#00B4D8"], [1, "#5B5FEF"]],
                colorbar=dict(title="Units/day", thickness=12),
                hovertemplate="%{text}: %{z:.0f} units<extra></extra>"))
            cal.update_xaxes(tickmode="array", tickvals=ticks, ticktext=MONTHS, showgrid=False)
            cal.update_yaxes(autorange="reversed", showgrid=False)
            st.plotly_chart(style(cal, 280), key="calendar")

# ---------------- tab 5: model lab ----------------
with tab5:
    a, b = st.columns(2)
    with a:
        with card("Model comparison (test set)", "mint"):
            metric = st.radio("Metric (lower is better)", ["RMSE", "MAE", "MAPE (%)"], horizontal=True)
            mm = models.sort_values(metric, ascending=False)
            bar = go.Figure(go.Bar(x=mm[metric], y=mm["Model"], orientation="h",
                                   marker_color=[INDIGO if v == mm[metric].min() else "#B8C4D6" for v in mm[metric]],
                                   text=[f"{v:.1f}" for v in mm[metric]], textposition="outside", cliponaxis=False))
            bar.update_xaxes(range=[0, mm[metric].max() * 1.2])
            st.plotly_chart(style(bar, 420), key="models")
    with b:
        with card("Actual vs predicted (Apr–Sep 2019)", "cyan"):
            options = [c for c in tests.columns if c != "Actual"]
            default = [m for m in ["ARIMA", "SARIMA (bonus)", "Holt-Winters"] if m in options]
            pick = st.multiselect("Models to show", options, default=default)
            tail = clean["sales"].loc[:tests.index[0]].iloc[-13:-1]
            ap = go.Figure()
            ap.add_trace(go.Scatter(x=tail.index, y=tail.values, name="Training (last 12 months)",
                                    line=dict(color="#9AA9BF", width=2)))
            ap.add_trace(go.Scatter(x=tests.index, y=tests["Actual"], name="Actual", mode="lines+markers",
                                    line=dict(color=INK, width=4)))
            palette = [INDIGO, ROSE, AMBER, "#8338EC", MINT, CYAN]
            for n, m in enumerate(pick):
                ap.add_trace(go.Scatter(x=tests.index, y=tests[m], name=m, mode="lines+markers",
                                        line=dict(color=palette[n % len(palette)], dash="dot", width=3)))
            style(ap, 440)
            ap.update_layout(legend=dict(orientation="h", y=-0.15, x=0))
            st.plotly_chart(ap, key="avp", config={"displayModeBar": False})
    with st.container(border=True):
        st.markdown("**Full results table**")
        st.dataframe(models.sort_values("RMSE"), hide_index=True)
    st.info("Caution: the test set is only 6 low-season months. Models close in RMSE (ARIMA, SARIMA, Holt-Winters) "
            "cannot be separated with confidence, and plain ARIMA has no seasonal term, so it may miss the October peak.")

# ---------------- tab 6: about ----------------
with tab6:
    with card("About the data", "mint"):
        st.markdown("""
Point-of-sale data from **one pharmacy**, built from about 600,000 transactions over six years (2014–2019).
A selected group of **57 drugs** is classified into 8 ATC (Anatomical Therapeutic Chemical) categories.
Sales are aggregated to monthly totals (sum of the 8 groups). Source: Kaggle, *Pharma Sales Data* (milanzdravkovic):
https://www.kaggle.com/datasets/milanzdravkovic/pharma-sales-data
""")
        st.dataframe(pd.DataFrame(
            [{"Code": c, "Plain-English name": v[0], "ATC description": v[1], "Typical examples": v[2]}
             for c, v in DRUGS.items()]), hide_index=True)
        st.caption("Typical examples are common members of each class, shown for readability; the dataset lists only the codes.")
        st.markdown("""
**Data preparation:** the last month (Oct 2019) was partial and was dropped. Jan 2017 showed near-zero sales across all groups
(a data gap) and was linearly interpolated. The final series has 69 months; the last 6 (Apr–Sep 2019) are the test set.
The Busiest Times tab uses the original hourly and daily files.
""")