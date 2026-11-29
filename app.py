"""
Streamlit teaching app: an interactive neoclassical growth model with government
spending and productive public capital, for exploring how fiscal policy
parameters and the *size*, *composition*, and *financing* of government spending
shape the whole economy.

Runs in the browser via stlite: build the site with  python build_stlite.py
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from plotly.subplots import make_subplots

import appendix
from i18n import L, LANGS, init_lang, lang
from fiscal_model import (
    calibrate_theta_L,
    consumption_equivalent,
    household_outcomes,
    period_utility,
    period_welfare_gains,
    run_experiment,
    simulate_transition,
    steady_state_for_policy,
    two_group_gini,
    welfare_gains,
    WELFARE_LAST_YEAR,
)

init_lang()
st.set_page_config(page_title=L("Fiscal Policy PBL Simulator I", "재정정책 PBL 시뮬레이션 1"),
                    page_icon="\U0001F3DB️", layout="wide")

# The Appendix window (opened by the button at the bottom of the page) runs this
# same app with ?view=appendix and shows only the Appendix.
if st.query_params.get("view") == "appendix":
    appendix.render()
    st.stop()

# --------------------------------------------------------------------------
# Shared helpers for the tables and charts below.
# --------------------------------------------------------------------------


def focus_range(arrays):
    """A y-axis range hugging the plotted values (with a small margin), so the
    lines fill the chart instead of being squeezed against a zero line."""
    vals = np.concatenate([np.asarray(a, dtype=float).ravel() for a in arrays])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None
    lo, hi = vals.min(), vals.max()
    pad = 0.08 * (hi - lo) if hi > lo else max(0.05 * abs(lo), 0.05)
    return [lo - pad, hi + pad]


def level_panels(series_specs, yrs):
    """One small panel per series (name, path of levels, color, benchmark level),
    each with its own y-axis, since levels come in different units. A dotted gray
    line marks the benchmark level and a dashed line the level the path settles at.
    Each panel is titled with its series, so there is no legend."""
    cols = 2 if len(series_specs) > 1 else 1
    rows = -(-len(series_specs) // cols)
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=[tr(spec[0]) for spec in series_specs],
                        horizontal_spacing=0.12, vertical_spacing=0.32 / rows)
    for k, (name, levels, color, bench) in enumerate(series_specs):
        row, col = k // cols + 1, k % cols + 1
        shown = np.asarray(levels[:len(yrs)], dtype=float)
        hover = L("Year %{x}: %{y:,.4g}", "%{x}년차: %{y:,.4g}")
        pct = None
        if abs(bench) > 1e-12:  # the hover also gives the % change from the benchmark level
            pct = (shown / bench - 1) * 100
            hover += L("<br>%{customdata:+.2f}% vs benchmark (", "<br>기준 대비 %{customdata:+.2f}% (") + f"{bench:,.4g})"
        fig.add_trace(go.Scatter(x=yrs, y=shown, mode="lines+markers", name=name,
                                  customdata=pct, hovertemplate=hover + "<extra></extra>",
                                  line=dict(color=color, width=2.5), marker=dict(size=4)),
                      row=row, col=col)
        fig.add_trace(go.Scatter(x=[yrs[0], yrs[-1]], y=[levels[-1], levels[-1]], mode="lines",
                                  name=f"{name}: new equilibrium", hoverinfo="skip",
                                  line=dict(color=color, width=1.5, dash="dash")), row=row, col=col)
        fig.add_hline(y=bench, line_dash="dot", line_color="gray", row=row, col=col)
        rng = focus_range([levels[:len(yrs)], [levels[-1], bench]])
        if rng is not None and rng[1] - rng[0] < 1e-6 * max(1.0, abs(rng[0])):
            mid = (rng[0] + rng[1]) / 2  # a flat line (up to rounding): pad it like an exact one
            rng = [mid - max(0.05 * abs(mid), 0.05), mid + max(0.05 * abs(mid), 0.05)]
        fig.update_yaxes(range=rng, row=row, col=col)
    fig.update_xaxes(title_text=L("Years after the change", "변화 후 경과 연수"), row=rows)
    fig.update_annotations(font_size=12)  # long panel titles fit their half of the width
    fig.update_layout(height=270 * rows + 60, margin=dict(t=40, b=20), showlegend=False)
    return fig


def government_revenue(out):
    """Total tax revenue from `household_outcomes`: the lump-sum tax T paid by everyone
    (the population is 1), the income tax on optimizers' labor and capital income
    (hand-to-mouth households pay none), and the consumption tax on total consumption."""
    lam = out["lam"]
    C = (1.0 - lam) * out["CO"] + (lam * out["CH"] if lam > 0 else 0.0)
    income_tax = (1.0 - lam) * out["tau_y"] * (out["labor_O"] + out["capital_O"])
    return out["T"] + income_tax + out["tau_c"] * C


def equilibrium_rows(ss, show_types, out=None, inequality=True):
    """(category, variable, level) for every row of S1's table, from a steady state
    `ss` (or any object with the same fields) and its `household_outcomes` `out`.
    Household-type rows need show_types; inequality=False leaves out Inequality."""
    if out is None:
        out = household_outcomes(ss, np.zeros((6, 1)))
    rows = [
        ("Commodity market", "Output Y", ss.Y),
        ("Commodity market", "Consumption C", ss.C),
        ("Commodity market", "Investment I", ss.I),
        ("Capital market", "Private capital K", ss.K),
        ("Capital market", "Public capital Kᴳ", ss.KG),
        ("Capital market", "Real interest rate r (%)", ss.r * 100),
        ("Capital market", "Rental rate of capital R (%)", ss.theta_K * ss.Y / ss.K * 100),
        ("Labor market", "Total Hours N (% of time)", ss.N * 100),
        ("Labor market", "Real wage w", ss.w),
        ("Labor market", "Labor productivity Y/N (output per hour)", ss.Y / ss.N),
        ("Gov't expenditure", "Government spending G (total)", ss.G),
        ("Gov't expenditure", "  Public investment Iᴳ", ss.IG),
        ("Gov't expenditure", "  In-kind transfer Gᶜ", ss.GC),
        ("Gov't expenditure", "  Cash transfer Gᵀ", ss.GT),
        ("Gov't revenue", "Government revenue (total)",
         government_revenue(out)[0]),
        ("Gov't revenue", "Income-tax rate τʸ (%)", ss.tau_y * 100),
        ("Gov't revenue", "Consumption-tax rate τᶜ (%)", ss.tau_c * 100),
        ("Gov't revenue", "Lump-sum tax T (per person)", ss.T),
    ]
    if show_types:
        o, h = "Optimizers (share 1−λ)", "Hand-to-mouth (share λ)"
        rows += [
            (o, "Consumption Cᴼ (per person)", ss.CO),
            (o, "Consumption (1−λ)·Cᴼ (group total)", (1 - ss.lam) * ss.CO),
            (o, "Hours Nᴼ (% of time, per person)", ss.NO * 100),
            (o, "Hours (1−λ)·Nᴼ (% of time, group total)", (1 - ss.lam) * ss.NO * 100),
            (h, "Consumption Cᴴ (per person)", ss.CH),
            (h, "Consumption λ·Cᴴ (group total)", ss.lam * ss.CH),
            (h, "Hours Nᴴ (% of time, per person)", ss.NH * 100),
            (h, "Hours λ·Nᴴ (% of time, group total)", ss.lam * ss.NH * 100),
        ]
        y_O, y_H = out["income_O"][0], out["income_H"][0]
        inc = "Household's Income"
        m_O, m_H = out["labor_O"][0] + out["capital_O"][0], out["labor_H"][0]  # market income
        rows += [
            (inc, "Labor income, average wN", out["labor"][0]),
            (inc, "Labor income per optimizer wNᴼ", out["labor_O"][0]),
            (inc, "Labor income per hand-to-mouth household wNᴴ", out["labor_H"][0]),
            (inc, "Capital income per optimizer RKᴼ", out["capital_O"][0]),
            (inc, "Market income per optimizer wNᴼ + RKᴼ (per person)", m_O),
            (inc, "Market income of optimizers (1−λ)·(wNᴼ + RKᴼ) (group total)", (1 - ss.lam) * m_O),
            (inc, "Market income per hand-to-mouth household wNᴴ (per person)", m_H),
            (inc, "Market income of hand-to-mouth households λ·wNᴴ (group total)", ss.lam * m_H),
            (inc, "Disposable income per optimizer yᴼ", y_O),
            (inc, "Disposable income per hand-to-mouth household yᴴ", y_H),
        ]
        q = "Inequality"
        rows += [] if not inequality else [
            (q, "Gini coefficient of market income", two_group_gini(ss.lam, m_H, m_O)),
            (q, "Gini coefficient of disposable income", two_group_gini(ss.lam, y_H, y_O)),
            (q, "Disposable income ratio yᴼ/yᴴ (per person)", y_O / y_H),
            (q, "Consumption ratio Cᴼ/Cᴴ (per person)", ss.CO / ss.CH),
            (q, "Hours gap Nᴼ − Nᴴ (percentage points of time)", (ss.NO - ss.NH) * 100),
        ]
    return rows


# Korean names of S1's rows, S2's chart panels, the categories and S2's tabs. The
# rows keep their English names internally (the code below matches on them); tr()
# translates a name for display only.
VAR_KO = {
    "Output Y": "산출량 Y", "Consumption C": "소비 C", "Investment I": "투자 I",
    "Private capital K": "민간자본 K", "Public capital Kᴳ": "공공자본 Kᴳ",
    "Real interest rate r (%)": "실질이자율 r (%)",
    "Rental rate of capital R (%)": "자본 임대료율 R (%)",
    "Total Hours N (% of time)": "총 노동시간 N (시간 대비 %)", "Real wage w": "실질임금 w",
    "Labor productivity Y/N (output per hour)": "노동생산성 Y/N (시간당 산출)",
    "Government spending G (total)": "정부지출 G (합계)", "Public investment Iᴳ": "공공투자 Iᴳ",
    "In-kind transfer Gᶜ": "현물이전 Gᶜ", "Cash transfer Gᵀ": "현금이전 Gᵀ",
    "Government revenue (total)": "정부수입 (합계)", "Income-tax rate τʸ (%)": "소득세율 τʸ (%)",
    "Consumption-tax rate τᶜ (%)": "소비세율 τᶜ (%)",
    "Lump-sum tax T (per person)": "정액세 T (1인당)",
    "Consumption Cᴼ (per person)": "소비 Cᴼ (1인당)",
    "Consumption (1−λ)·Cᴼ (group total)": "소비 (1−λ)·Cᴼ (집단 합계)",
    "Hours Nᴼ (% of time, per person)": "노동시간 Nᴼ (시간 대비 %, 1인당)",
    "Hours (1−λ)·Nᴼ (% of time, group total)": "노동시간 (1−λ)·Nᴼ (시간 대비 %, 집단 합계)",
    "Consumption Cᴴ (per person)": "소비 Cᴴ (1인당)",
    "Consumption λ·Cᴴ (group total)": "소비 λ·Cᴴ (집단 합계)",
    "Hours Nᴴ (% of time, per person)": "노동시간 Nᴴ (시간 대비 %, 1인당)",
    "Hours λ·Nᴴ (% of time, group total)": "노동시간 λ·Nᴴ (시간 대비 %, 집단 합계)",
    "Labor income, average wN": "노동소득, 평균 wN",
    "Labor income per optimizer wNᴼ": "최적화 가계 1인당 노동소득 wNᴼ",
    "Labor income per hand-to-mouth household wNᴴ": "유동성 제약 가계 1인당 노동소득 wNᴴ",
    "Capital income per optimizer RKᴼ": "최적화 가계 1인당 자본소득 RKᴼ",
    "Market income per optimizer wNᴼ + RKᴼ (per person)": "최적화 가계 시장소득 wNᴼ + RKᴼ (1인당)",
    "Market income of optimizers (1−λ)·(wNᴼ + RKᴼ) (group total)":
        "최적화 가계 시장소득 (1−λ)·(wNᴼ + RKᴼ) (집단 합계)",
    "Market income per hand-to-mouth household wNᴴ (per person)": "유동성 제약 가계 시장소득 wNᴴ (1인당)",
    "Market income of hand-to-mouth households λ·wNᴴ (group total)":
        "유동성 제약 가계 시장소득 λ·wNᴴ (집단 합계)",
    "Disposable income per optimizer yᴼ": "최적화 가계 1인당 가처분소득 yᴼ",
    "Disposable income per hand-to-mouth household yᴴ": "유동성 제약 가계 1인당 가처분소득 yᴴ",
    "Gini coefficient of market income": "시장소득 지니계수",
    "Gini coefficient of disposable income": "가처분소득 지니계수",
    "Disposable income ratio yᴼ/yᴴ (per person)": "가처분소득 비율 yᴼ/yᴴ (1인당)",
    "Consumption ratio Cᴼ/Cᴴ (per person)": "소비 비율 Cᴼ/Cᴴ (1인당)",
    "Hours gap Nᴼ − Nᴴ (percentage points of time)": "노동시간 격차 Nᴼ − Nᴴ (시간 대비 %p)",
    "Government spending share G/Y (%)": "정부지출 비중 G/Y (%)",
    # categories and S2's tabs
    "Commodity market": "상품시장", "Capital market": "자본시장", "Labor market": "노동시장",
    "Gov't expenditure": "정부지출", "Gov't revenue": "정부수입",
    "Optimizers (share 1−λ)": "최적화 가계 (비중 1−λ)",
    "Hand-to-mouth (share λ)": "유동성 제약 가계 (비중 λ)",
    "Household's Income": "가계소득", "Inequality": "불평등", "Welfare": "후생",
    "Optimizers vs Hand-to-mouth": "최적화 가계 vs 유동성 제약 가계",
}
TYPE_PREFIX_KO = {"Optimizers: ": "최적화 가계: ", "Hand-to-mouth: ": "유동성 제약 가계: "}


def tr(name):
    """A row, panel, category or tab name in the current language (English names are
    kept as they are); a leading "N. " number and indent are kept."""
    if lang() != "ko":
        return name
    body = name.lstrip()
    indent = name[:len(name) - len(body)]
    num, sep, rest = body.partition(". ")
    if sep and num.isdigit():
        return f"{indent}{num}. {tr(rest)}"
    for en, ko in TYPE_PREFIX_KO.items():
        if body.startswith(en):
            rest = body[len(en):]
            return indent + ko + tr(rest[:1].upper() + rest[1:])
    return indent + VAR_KO.get(body, body)


def numbered(rows):
    """Variable names numbered 1, 2, ... in order, keeping the indent of G's parts:
    "  12. Public investment Iᴳ"."""
    return [f"{var[:len(var) - len(var.lstrip())]}{i}. {var.lstrip()}"
            for i, (_, var, _) in enumerate(rows, start=1)]


def regime_transition_path(ss_from, ss_to, ss_reverted=None, permanent=True,
                            duration_years=4, T_sim=200):
    """Perfect-foresight transition path for a switch from the structural regime/
    policy of ss_from to that of ss_to -- used for the "Cumulative Effects" panel's
    time series, where financing/composition/θ_G/r can all differ at once (not just
    G/Y, unlike the ΔG/Y-specific experiment). Financing, composition, θ_G, and r are
    always treated as permanent, immediate switches, since this model has no
    mechanism for a structural parameter to "revert." Only total government spending
    G respects the sidebar's Duration control (item C2).

    If permanent, this linearizes around ss_to (the destination regime, already at
    its final G/Y, A1 + C1) with u_path=0 throughout -- G jumps to ss_to's share
    immediately and stays. If temporary, G instead falls back to item A1's share
    after duration_years -- but the economy does NOT return to ss_from itself
    (financing/composition/θ_G don't revert), so the true long-run anchor is a THIRD
    steady state, ss_reverted (required when permanent=False): ss_to's regime at
    G/Y = A1. Mirrors exactly how run_experiment's own temporary-shock case
    linearizes around ss_old (its analogous "reference/target" state) rather than
    ss_new, with g_path returning to exactly 0 (not a nonzero constant) after
    duration_years -- a nonzero forcing that never decays back to 0 breaks the
    saddle-path solver's implicit terminal condition and produces an explosive,
    non-converging path instead of a transition to a well-defined steady state."""
    ss_ref = ss_to if permanent else ss_reverted
    if not permanent and ss_reverted is None:
        raise ValueError("ss_reverted is required when permanent=False")

    k0 = np.log(ss_from.K / ss_ref.K)
    kg0 = np.log(ss_from.KG / ss_ref.KG) if (ss_from.KG > 0 and ss_ref.KG > 0) else 0.0
    if permanent:
        u_path = np.zeros((1, 3))
    else:
        # Each part of G moves by its own change (item C3), as a fraction of ss_ref's G.
        u_level = np.array([ss_to.IG - ss_ref.IG, ss_to.GC - ss_ref.GC,
                            ss_to.GT - ss_ref.GT]) / ss_ref.G
        u_path = np.vstack([np.tile(u_level, (duration_years, 1)), np.zeros((1, 3))])
    path = simulate_transition(ss_ref, u_path, k0=k0, kg0=kg0, T_sim=T_sim)

    def shift(field_ref, X_ref, X_old):
        return field_ref + 100.0 * np.log(X_ref / X_old)

    path.Y = shift(path.Y, ss_ref.Y, ss_from.Y)
    path.C = shift(path.C, ss_ref.C, ss_from.C)
    path.I = shift(path.I, ss_ref.I, ss_from.I)
    path.K = shift(path.K, ss_ref.K, ss_from.K)
    if ss_ref.KG > 0 and ss_from.KG > 0:
        path.KG = shift(path.KG, ss_ref.KG, ss_from.KG)
    else:
        path.KG = np.zeros_like(path.KG)
    path.N = shift(path.N, ss_ref.N, ss_from.N)
    path.W = shift(path.W, ss_ref.w, ss_from.w)
    if permanent:
        path.G = np.full_like(path.G, 100.0 * np.log(ss_to.G / ss_from.G))
    else:
        path.G = shift(path.G, ss_ref.G, ss_from.G)
    # Per-type series are shown only when both regimes have hand-to-mouth
    # households; otherwise one side has no per-type level to measure against.
    if ss_ref.lam > 0 and ss_from.lam > 0:
        path.CO = shift(path.CO, ss_ref.CO, ss_from.CO)
        path.CH = shift(path.CH, ss_ref.CH, ss_from.CH)
        path.NO = shift(path.NO, ss_ref.NO, ss_from.NO)
        path.NH = shift(path.NH, ss_ref.NH, ss_from.NH) if (ss_ref.NH > 0 and ss_from.NH > 0) \
            else np.zeros_like(path.NH)
    else:
        path.CO = path.CH = path.NO = path.NH = None
    return path

# --------------------------------------------------------------------------
# Sidebar -- model controls
# --------------------------------------------------------------------------

if "reset_version" not in st.session_state:
    st.session_state["reset_version"] = 0

def wkey(name: str) -> str:
    """Version every widget key with the reset counter, so clicking Reset forces
    Streamlit to fully remount each widget at its coded default -- merely deleting
    session_state and rerunning does not reliably redraw slider handles/labels
    client-side, even though the underlying computed value does reset correctly."""
    return f"{name}_{st.session_state['reset_version']}"

# Fixed calibration: labor share of income,
# depreciation rate, target steady-state hours worked, and the real interest rate
# are no longer sidebar controls.
theta_N = 0.58
delta_pct = 10.0
N_target_pct = 20.0
BENCH_r_pct = 6.5
r_pct = BENCH_r_pct

# The default benchmark policy scenario (percentages, except θ_G, φ and λ).
# Preferences are always calibrated to it, so the same settings always describe
# the same economy, whatever benchmark a user compares against.
DEFAULT_BENCH = dict(f_LS=50.0, f_Y=20.0, f_C=30.0, theta_G=0.10, s_G=20.0,
                   f_IG=20.0, f_GC=50.0, f_GT=30.0, phi=0.10, lam=0.30)

# The benchmark in use: the sidebar's defaults (and Reset target), and the reference
# point Sections S1 and S2 compare the current settings against. A user can replace
# it for the rest of their session with "⚙ Benchmark".
bench = st.session_state.get("bench", DEFAULT_BENCH)
BENCH_f_LS_pct, BENCH_f_Y_pct, BENCH_f_C_pct = bench["f_LS"], bench["f_Y"], bench["f_C"]
BENCH_theta_G = bench["theta_G"]
BENCH_s_G_pct = bench["s_G"]
BENCH_f_IG_pct, BENCH_f_GC_pct, BENCH_f_GT_pct = bench["f_IG"], bench["f_GC"], bench["f_GT"]
BENCH_phi = bench["phi"]
BENCH_lam = bench["lam"]


def reset_to_benchmark():
    """Remount every sidebar widget at the benchmark and show its results at once."""
    st.session_state["reset_version"] += 1
    st.session_state.pop("applied", None)
    st.rerun()


@st.dialog(L("Set the benchmark economy", "기준 경제를 설정합니다"), width="large")
def benchmark_dialog():
    st.write(L("The benchmark is the economy Sections S1 and S2 compare against, and where "
             "**↺ Reset** takes the sidebar. Your benchmark lasts until you "
             "reload the page and does not affect anyone else.", "기준 경제는 S1과 S2가 비교 기준으로 삼는 경제이자 **↺ 초기화**가 사이드바를 "
               "되돌리는 설정입니다. 직접 설정한 기준 경제는 페이지를 새로 고칠 때까지 유지되며 "
               "다른 사용자에게는 영향을 주지 않습니다."))
    k = lambda name: f"bench_{name}_{st.session_state['reset_version']}"
    st.markdown(L("**A. Public expenditures**", "**A. 정부지출**"))
    s_G_b = st.slider(L("A1. Total gov't spending, G/Y (%)", "A1. 총 정부지출, G/Y (%)"), 10.0, 40.0, bench["s_G"],
                      1.0, key=k("s_G"))
    st.markdown(L("A2. Composition of G (%)", "A2. G의 구성 (%)"))
    c1, c2, c3 = st.columns(3)
    f_IG = c1.number_input(L("Investment Iᴳ (%)", "투자 Iᴳ (%)"), 0.0, 100.0, bench["f_IG"], 5.0, key=k("f_IG"))
    f_GC = c2.number_input(L("In-kind Gᶜ (%)", "현물 Gᶜ (%)"), 0.0, 100.0, bench["f_GC"], 5.0, key=k("f_GC"))
    f_GT = c3.number_input(L("Cash Gᵀ (%)", "현금 Gᵀ (%)"), 0.0, 100.0, bench["f_GT"], 5.0, key=k("f_GT"))
    st.markdown(L("**B. Public revenues**", "**B. 정부수입**"))
    st.markdown(L("Tax mix of gov't revenue (%)", "정부수입의 조세 구성 (%)"))
    c1, c2, c3 = st.columns(3)
    f_LS = c1.number_input(L("Lump-sum (%)", "정액세 (%)"), 0.0, 100.0, bench["f_LS"], 5.0, key=k("f_LS"))
    f_Y = c2.number_input(L("Income (%)", "소득세 (%)"), 0.0, 100.0, bench["f_Y"], 5.0, key=k("f_Y"))
    f_C = c3.number_input(L("Consumption (%)", "소비세 (%)"), 0.0, 100.0, bench["f_C"], 5.0, key=k("f_C"))
    with st.container(border=True):
        st.markdown(L("**Exogenous parameters**", "**외생 파라미터**"))
        phi_b = st.slider(L("D. Value of Gᶜ to households, φ", "D. 가계에 대한 Gᶜ의 가치, φ"), 0.0, 1.0, bench["phi"], 0.05,
                          key=k("phi"))
        lam_b = st.slider(L("E. Hand-to-mouth share of households, λ", "E. 유동성 제약 가계 비중, λ"), 0.0, 0.9, bench["lam"],
                          0.05, key=k("lam"))
        theta_G_b = st.slider(L("F. Public-capital productivity, θ_G", "F. 공공자본 생산성, θ_G"), 0.00, 0.20,
                              bench["theta_G"], 0.01, key=k("theta_G"))
    tax_sum, comp_sum = f_LS + f_Y + f_C, f_IG + f_GC + f_GT
    b1, b2 = st.columns(2)
    if b1.button(L("Apply", "적용"), type="primary", use_container_width=True):
        if tax_sum <= 0 or comp_sum <= 0:
            st.error(L("Each group of shares (A2 and B) needs at least one positive share.", "각 비중 그룹(A2와 B)에는 양수인 비중이 하나 이상 있어야 합니다."))
            return
        # Shares that don't add up to 100% are rescaled, as in the sidebar.
        st.session_state["bench"] = dict(
            f_LS=100 * f_LS / tax_sum, f_Y=100 * f_Y / tax_sum, f_C=100 * f_C / tax_sum,
            theta_G=theta_G_b, s_G=s_G_b, f_IG=100 * f_IG / comp_sum,
            f_GC=100 * f_GC / comp_sum, f_GT=100 * f_GT / comp_sum, phi=phi_b, lam=lam_b)
        reset_to_benchmark()
    if b2.button(L("Restore the default benchmark", "기본 기준 경제로 복원"), use_container_width=True):
        st.session_state.pop("bench", None)
        reset_to_benchmark()


# Compact sidebar: tighter spacing, smaller headings, no slider min/max labels,
# so every control fits on one screen.
st.sidebar.markdown("""<style>
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {padding-top: 0; padding-bottom: 1rem;}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap: 0.4rem;}
section[data-testid="stSidebar"] h2 {font-size: 1.25rem; line-height: 1.3; padding: 0 0 0.2rem; margin: 0; text-align: center;}
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {font-size: 0.95rem;}
section[data-testid="stSidebar"] input {font-size: 0.95rem;}
section[data-testid="stSidebar"] [data-testid="stSliderThumbValue"] {font-size: 0.95rem; font-family: inherit;}
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p strong {font-size: 1rem;}
section[data-testid="stSidebar"] h3 {font-size: 1rem; line-height: 1.3; padding: 0.4rem 0 0.1rem; margin: 0;}
section[data-testid="stSidebar"] [data-testid="stHeading"] [data-testid="stMarkdownContainer"] {margin-bottom: 0;}
section[data-testid="stSidebar"] [data-testid="stSliderTickBar"] {display: none;}
section[data-testid="stSidebar"] .stButton button {min-height: 2.1rem; padding: 0.1rem 0.3rem; white-space: nowrap;}
section[data-testid="stSidebar"] .stButton button p {font-size: 0.85rem;}
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {gap: 0.4rem;}
</style>""", unsafe_allow_html=True)

st.sidebar.radio("🌐 Language / 언어", ["en", "ko"], format_func=LANGS.get, key="lang",
                 horizontal=True)
st.query_params["lang"] = lang()
if st.session_state.get("_lang_shown", lang()) != lang():
    # Every widget's label just changed language, and Streamlit would remount a
    # relabelled widget at its default; set each value again so it carries over.
    for _k in list(st.session_state.keys()):
        if _k != "lang":
            st.session_state[_k] = st.session_state[_k]
st.session_state["_lang_shown"] = lang()
st.sidebar.header(L("Control Panel", "제어판"))
btn_c1, btn_c2, btn_c3 = st.sidebar.columns(3)
if btn_c1.button(L("↺ Reset", "↺ 초기화"), use_container_width=True, help=L("Reset the sidebar to the benchmark", "사이드바를 기준 경제로 되돌립니다")):
    reset_to_benchmark()
run_clicked = btn_c2.button(L("▶ Run", "▶ 실행"), type="primary", use_container_width=True,
                            help=L("Run the simulation with these settings", "이 설정으로 시뮬레이션을 실행합니다"))
if btn_c3.button(L("⚙ Benchmark", "⚙ 기준 경제"), use_container_width=True, help=L("Set the benchmark economy", "기준 경제를 설정합니다")):
    benchmark_dialog()
run_note = st.sidebar.empty()  # filled below once the widget values are known
if "bench" in st.session_state:
    st.sidebar.caption(L("Using your own benchmark economy.", "직접 설정한 기준 경제를 사용 중입니다."))


# A. Public expenditures: A1 total G/Y and A2 its composition -----------
st.sidebar.subheader(L("A. Public expenditures", "A. 정부지출"))
s_G_new_pct = st.sidebar.slider(
    L("A1. Total gov't spending, G/Y (%)", "A1. 총 정부지출, G/Y (%)"), 10.0, 40.0, BENCH_s_G_pct, 1.0,
    help=L(f"Government spending before the change in item C. The benchmark is G/Y = "
         f"{BENCH_s_G_pct:.0f}%. The current economy that Sections S1 and S2 compare "
         "against the benchmark has G/Y = A1 + C1. Section S3 changes G/Y by item C "
         "from this level, and from the benchmark's.", f"항목 C의 변화 이전의 정부지출입니다. 기준 경제는 G/Y = {BENCH_s_G_pct:.0f}%입니다. "
           "S1과 S2가 기준 경제와 비교하는 현재 경제는 G/Y = A1 + C1입니다. S3는 이 수준과 "
           "기준 경제의 수준 각각에서 G/Y를 항목 C만큼 변화시킵니다."),
    key=wkey("s_G_new_pct"))

# A2. Composition of G -----------------------------------------------------
st.sidebar.markdown(L("A2. Composition of G (%)", "A2. G의 구성 (%)"))
comp_c1, comp_c2, comp_c3 = st.sidebar.columns(3)
in_IG = comp_c1.number_input(L("Invest. Iᴳ", "투자 Iᴳ"), 0.0, 100.0, BENCH_f_IG_pct, 5.0, key=wkey("in_IG"))
in_GC = comp_c2.number_input(L("In-kind Gᶜ", "현물 Gᶜ"), 0.0, 100.0, BENCH_f_GC_pct, 5.0, key=wkey("in_GC"))
in_GT = comp_c3.number_input(L("Cash Gᵀ", "현금 Gᵀ"), 0.0, 100.0, BENCH_f_GT_pct, 5.0, key=wkey("in_GT"))
comp_total = in_IG + in_GC + in_GT
if comp_total <= 0:
    st.sidebar.error(L("At least one share must be positive; using 100% cash transfer.", "양수인 비중이 하나 이상 있어야 합니다. 현금이전 100%를 사용합니다."))
    in_IG, in_GC, in_GT, comp_total = 0.0, 0.0, 100.0, 100.0
elif abs(comp_total - 100.0) > 1e-9:
    st.sidebar.warning(L(f"The shares add up to {comp_total:.0f}%, not 100%, so they are "
                        f"rescaled proportionally.", f"비중의 합이 100%가 아니라 {comp_total:.0f}%이므로 비례적으로 재조정됩니다."))
f_IG_pct = 100.0 * in_IG / comp_total
f_GC_pct = 100.0 * in_GC / comp_total
f_GT_pct = 100.0 * in_GT / comp_total

# B. Tax mix (financing rule) -----------------------------------------------------
TAX_HELP = ("Each tax raises this share of government spending G every year. The lump-sum "
            "tax T is the same amount for everyone. The income tax τʸ falls on optimizers' "
            "labor and capital income; hand-to-mouth households pay no income tax. The "
            "consumption tax τᶜ falls on everyone's consumption.")
st.sidebar.subheader(L("B. Public revenues", "B. 정부수입"), help=L(
    TAX_HELP, "각 조세는 매년 정부지출 G의 이 비중만큼을 거둡니다. 정액세 T는 모든 사람에게 같은 "
              "금액입니다. 소득세 τʸ는 최적화 가계의 노동소득과 자본소득에 부과되며, 유동성 제약 가계는 "
              "소득세를 내지 않습니다. 소비세 τᶜ는 모든 사람의 소비에 부과됩니다."))
st.sidebar.markdown(L("Tax mix of gov't revenue (%)", "정부수입의 조세 구성 (%)"))
tax_c1, tax_c2, tax_c3 = st.sidebar.columns(3)
in_LS = tax_c1.number_input(L("Lump-sum", "정액세"), 0.0, 100.0, BENCH_f_LS_pct, 5.0, key=wkey("in_LS"))
in_Y = tax_c2.number_input(L("Income", "소득세"), 0.0, 100.0, BENCH_f_Y_pct, 5.0, key=wkey("in_Y"))
in_C = tax_c3.number_input(L("Consumption", "소비세"), 0.0, 100.0, BENCH_f_C_pct, 5.0, key=wkey("in_C"))
tax_total = in_LS + in_Y + in_C
if tax_total <= 0:
    st.sidebar.error(L("At least one share must be positive; using 100% lump-sum tax.", "양수인 비중이 하나 이상 있어야 합니다. 정액세 100%를 사용합니다."))
    in_LS, in_Y, in_C, tax_total = 100.0, 0.0, 0.0, 100.0
elif abs(tax_total - 100.0) > 1e-9:
    st.sidebar.warning(L(f"The shares add up to {tax_total:.0f}%, not 100%, so they are "
                        f"rescaled proportionally.", f"비중의 합이 100%가 아니라 {tax_total:.0f}%이므로 비례적으로 재조정됩니다."))
tax_mix_v = (in_LS / tax_total, in_Y / tax_total, in_C / tax_total)

# C. Change in G/Y ------------------------------------------------------------
st.sidebar.subheader(L("C. Change in G/Y", "C. G/Y의 변화"))
# C1. Down to -5 points: G/Y = A1 + C1 is at least 5%, so it stays positive.
dG_pct = st.sidebar.number_input(
    L("C1 Change by %p", "C1 변화폭 (%p)"), -5.0, 5.0, 0.0, 0.5,
    help=L("A change in G/Y, in percentage points, on top of item A1: positive is a rise "
         "in spending, negative a cut. Sections S1 and S2 use G/Y = A1 + C1 as the current "
         "economy. Section S3 computes the multipliers of this change, both from the "
         "benchmark's level and from A1, holding every other setting fixed. Item C2 sets "
         "how long it lasts.", "항목 A1에 더해지는 G/Y의 변화(%p)입니다. 양수는 지출 증가, 음수는 지출 삭감입니다. "
           "S1과 S2는 G/Y = A1 + C1을 현재 경제로 사용합니다. S3는 다른 모든 설정을 고정한 채 "
           "기준 경제의 수준과 A1에서 각각 이 변화의 승수를 계산합니다. 항목 C2는 변화가 지속되는 "
           "기간을 정합니다."),
    key=wkey("dG_pct"))

# C2 Duration of the change in item C (only the change is temporary; A1 stays). --
duration_label = st.sidebar.radio(L("C2 Duration of the change", "C2 변화의 지속 기간"),
                            ["Permanent", "Temporary"],
                            format_func=lambda x: L(x, {"Permanent": "영구적", "Temporary": "일시적"}[x]),
                            horizontal=True, key=wkey("duration_label"),
                            help=L("Applies only to the change in item C1. Permanent: G/Y stays "
                                 "at A1 + C1. Temporary: G/Y is A1 + C1 for the chosen number "
                                 "of years and then returns to A1.", "항목 C1의 변화에만 적용됩니다. 영구적: G/Y가 A1 + C1에 머뭅니다. "
                                   "일시적: G/Y가 선택한 기간 동안 A1 + C1이었다가 A1로 돌아갑니다."))
permanent = duration_label == "Permanent"
duration_years = 4
if not permanent:
    duration_years = st.sidebar.slider(L("Duration (years)", "지속 기간 (년)"), 1, 20, 4, 1, key=wkey("duration_years"))


# C3 Composition of the change, in percentage points of output. Left at zero, the
# change is split like the composition in item A2.
st.sidebar.markdown(L("C3 Composition of the change (%p)", "C3 변화의 구성 (%p)"), help=L(
    "How the change in item C1 splits across the three parts of G, in percentage points "
    "of output: e.g. a 1%p rise split 0.3, 0.5 and 0.2. If these don't add up to C1 they "
    "are rescaled proportionally; left at 0, the change is split like the composition in "
    "item A2.",
    "항목 C1의 변화가 G의 세 부분에 어떻게 나뉘는지를 산출 대비 %p로 나타냅니다. 예: 1%p 증가를 "
    "0.3, 0.5, 0.2로 나눔. 합이 C1과 다르면 비례적으로 재조정되며, 모두 0이면 항목 A2의 구성대로 "
    "나뉩니다."))
dchg_c1, dchg_c2, dchg_c3 = st.sidebar.columns(3)
in_dIG = dchg_c1.number_input(L("Invest. Iᴳ", "투자 Iᴳ"), -5.0, 5.0, 0.0, 0.1, key=wkey("in_dIG"))
in_dGC = dchg_c2.number_input(L("In-kind Gᶜ", "현물 Gᶜ"), -5.0, 5.0, 0.0, 0.1, key=wkey("in_dGC"))
in_dGT = dchg_c3.number_input(L("Cash Gᵀ", "현금 Gᵀ"), -5.0, 5.0, 0.0, 0.1, key=wkey("in_dGT"))
dchg_total = in_dIG + in_dGC + in_dGT
if dG_pct == 0:
    if (in_dIG, in_dGC, in_dGT) != (0.0, 0.0, 0.0):
        st.sidebar.info(L("C1 is 0, so there is no change to split and C3 is not used.", "C1이 0이므로 나눌 변화가 없어 C3는 사용되지 않습니다."))
    dX_pct = (0.0, 0.0, 0.0)
elif abs(dchg_total) < 1e-12:
    dX_pct = tuple(dG_pct * f / 100.0 for f in (f_IG_pct, f_GC_pct, f_GT_pct))
else:
    if abs(dchg_total - dG_pct) > 1e-9:
        st.sidebar.warning(L(f"C3 adds up to {dchg_total:+.2f}%p, not C1's {dG_pct:+.2f}%p, so it "
                           "is rescaled proportionally.", f"C3의 합이 C1의 {dG_pct:+.2f}%p가 아니라 {dchg_total:+.2f}%p이므로 비례적으로 재조정됩니다."))
    dX_pct = tuple(dG_pct * x / dchg_total for x in (in_dIG, in_dGC, in_dGT))

# Exogenous parameters (items D-F): features of the economy rather than policy choices,
# grouped in their own box. -------------------------------------------------
exo_box = st.sidebar.container(border=True)
exo_box.markdown(L("**Exogenous parameters**", "**외생 파라미터**"))

# D. Value of in-kind transfer to households -----------------------------------
phi = exo_box.slider(
    L("**D. Value of in-kind transfer Gᶜ, φ**", "**D. 현물이전 Gᶜ의 가치, φ**"), 0.0, 1.0, BENCH_phi, 0.05,
    help=L("Utility is ln(C + φ·Gᶜ) + θ_L·ln(1−N). φ=0: Gᶜ is a pure drain. "
         "φ=1: Gᶜ is a perfect substitute for private consumption, "
         "so it crowds out C one-for-one.", "효용은 ln(C + φ·Gᶜ) + θ_L·ln(1−N)입니다. φ=0: Gᶜ는 순수한 낭비입니다. "
           "φ=1: Gᶜ는 민간소비의 완전대체재여서 C를 일대일로 구축합니다."),
    key=wkey("phi"),
)

# E. Household types ----------------------------------------------------------
lam = exo_box.slider(
    L("**E. Hand-to-mouth share, λ**", "**E. 유동성 제약 가계 비중, λ**"), 0.0, 0.9, BENCH_lam, 0.05,
    help=L("Hand-to-mouth (non-Ricardian) working families own no capital, spend all their "
         "income each period, pay no income tax, and receive all cash transfer Gᵀ. They "
         "pay the lump-sum tax and the consumption tax like everyone else. Optimizers own "
         "the capital, pay all three taxes, and receive no cash transfer. Both types "
         "benefit from Gᶜ. λ=0 is a single representative household.", "유동성 제약(비리카도) 근로 가계는 자본이 없고, 매기 소득을 모두 지출하며, 소득세를 "
           "내지 않고, 현금이전 Gᵀ를 모두 받습니다. 정액세와 소비세는 다른 사람과 똑같이 냅니다. "
           "최적화 가계는 자본을 소유하고 세 가지 조세를 모두 내며 현금이전은 받지 않습니다. 두 유형 "
           "모두 Gᶜ의 혜택을 받습니다. λ=0이면 대표 가계 하나뿐입니다."),
    key=wkey("lam"),
)

# F. theta_G -----------------------------------------------------------------
theta_G = exo_box.slider(
    L("**F. Public-capital productivity, θ_G**", "**F. 공공자본 생산성, θ_G**"), 0.00, 0.20, BENCH_theta_G, 0.01,
    help=L("Y = K^θK·(Kᴳ/K̄ᴳ)^θG·N^θN, with public capital measured relative to a fixed "
         "reference K̄ᴳ of about half the benchmark's public capital, so a higher θG makes "
         "public capital more productive and raises output. θG=0 means public investment "
         "is a pure resource cost with no productivity effect. With θG>0, public "
         "investment (item A2) must be above 0%.", "Y = K^θK·(Kᴳ/K̄ᴳ)^θG·N^θN입니다. 공공자본은 기준 경제 공공자본의 약 절반인 고정된 "
           "기준값 K̄ᴳ에 대한 상대값으로 측정되므로, θG가 높을수록 공공자본의 생산성이 높아지고 "
           "산출이 늘어납니다. θG=0이면 공공투자는 생산성 효과 없는 순수한 자원 비용입니다. "
           "θG>0이면 공공투자(항목 A2)가 0%보다 커야 합니다."),
    key=wkey("theta_G"),
)

# The results use the settings last applied with the Run button, not the live
# widget values, so students can change several controls before re-solving.
current = dict(tax_mix_v=tax_mix_v, theta_G=theta_G,
               s_G_new_pct=s_G_new_pct, dG_pct=dG_pct, permanent=permanent,
               duration_years=duration_years, f_IG_pct=f_IG_pct, f_GC_pct=f_GC_pct,
               f_GT_pct=f_GT_pct, dX_pct=dX_pct, phi=phi, lam=lam)
if run_clicked or "applied" not in st.session_state:
    st.session_state["applied"] = current
applied = st.session_state["applied"]
if applied != current:
    run_note.warning(L("Settings changed. Click **▶ Run** to update the results.", "설정이 바뀌었습니다. 결과를 갱신하려면 **▶ 실행**을 누르세요."))
(tax_mix_v, theta_G, s_G_new_pct, dG_pct, permanent, duration_years,
 f_IG_pct, f_GC_pct, f_GT_pct, dX_pct, phi, lam) = (applied[k] for k in current)

# --------------------------------------------------------------------------
# Solve the model
# --------------------------------------------------------------------------

theta_N_v = theta_N
delta_v = delta_pct / 100.0
r_v = r_pct / 100.0
theta_G_v = theta_G
s_G_new_v = s_G_new_pct / 100.0
N_target_v = N_target_pct / 100.0
f_IG_v, f_GC_v, f_GT_v = f_IG_pct / 100.0, f_GC_pct / 100.0, f_GT_pct / 100.0
phi_v = phi
lam_v = lam
# G/Y = A1 + C1: the current economy of Sections S1 and S2, and the end point of
# Section S3's experiment, which starts from A1.
s_G_up_v = s_G_new_v + dG_pct / 100.0


def changed_composition(s_G, f_IG, f_GC, f_GT):
    """Composition (f_IG, f_GC, f_GT) of G after item C's change: each part of G/Y
    plus its change from item C3, as a share of the new total s_G + C1."""
    parts = [s_G * f + d / 100.0 for f, d in zip((f_IG, f_GC, f_GT), dX_pct)]
    if min(parts) < -1e-12:
        raise ValueError("Item C3 cuts a part of government spending below zero; make the "
                         "cut smaller or split it differently.")
    total = s_G + dG_pct / 100.0
    return tuple(max(x, 0.0) / total for x in parts)

BENCH_f_IG, BENCH_f_GC, BENCH_f_GT = BENCH_f_IG_pct / 100.0, BENCH_f_GC_pct / 100.0, BENCH_f_GT_pct / 100.0
BENCH_s_G = BENCH_s_G_pct / 100.0
BENCH_tax_mix = (BENCH_f_LS_pct / 100.0, BENCH_f_Y_pct / 100.0, BENCH_f_C_pct / 100.0)
# theta_L is calibrated once, so hours are N_target in the benchmark scenario, and
# then held fixed for every other setting -- if each sidebar configuration
# recalibrated its own theta_L, hours would always land back on exactly N_target by
# construction, silently masking any real labor-supply response to composition/
# financing/θ_G/r/φ/λ. Holding theta_L fixed lets N move honestly, and makes
# Section S3's starting point the same as Section S1's column (B).
#
# Public capital enters production relative to a fixed reference level K̄ᴳ,
# Y = K^θK·(Kᴳ/K̄ᴳ)^θG·N^θN, which is the model's Y = A·K^θK·(Kᴳ)^θG·N^θN with
# A = K̄ᴳ^(-θG). K̄ᴳ is half the public capital of the benchmark economy without the
# public-capital effect (θG=0), so the benchmark has Kᴳ/K̄ᴳ > 1 and a higher θG raises
# output. theta_L is then calibrated in the default benchmark itself.
@st.cache_data(show_spinner=False)
def benchmark_calibration(theta_N, delta, r, s_G, f_IG, f_GC, f_GT, tax_mix, N_target,
                           phi, lam, theta_G):
    """KG_ref and theta_L for the fixed benchmark. Every input is a benchmark
    constant, so the result is identical for all users and all reruns; the
    calibration is the app's slowest step, so it is computed once per server."""
    theta_L_0 = calibrate_theta_L(theta_N, delta, r, 1.0, 0.0, s_G * f_IG, s_G * f_GT,
                                   tax_mix, N_target, s_GC=s_G * f_GC, phi=phi, lam=lam)
    KG_ref = 0.5 * steady_state_for_policy(theta_N, delta, r, 1.0, 0.0, s_G, f_IG, f_GT,
                                            theta_L_0, tax_mix, f_GC=f_GC, phi=phi, lam=lam).KG
    A_bench = KG_ref ** -theta_G
    theta_L_bench = calibrate_theta_L(theta_N, delta, r, A_bench, theta_G, s_G * f_IG, s_G * f_GT,
                                       tax_mix, N_target, s_GC=s_G * f_GC, phi=phi, lam=lam)
    return KG_ref, theta_L_bench


P = DEFAULT_BENCH  # calibrate to the default benchmark, whatever benchmark is in use
KG_ref, theta_L_bench = benchmark_calibration(
    theta_N, delta_pct / 100.0, BENCH_r_pct / 100.0, P["s_G"] / 100.0, P["f_IG"] / 100.0,
    P["f_GC"] / 100.0, P["f_GT"] / 100.0, (P["f_LS"] / 100.0, P["f_Y"] / 100.0, P["f_C"] / 100.0),
    N_target_pct / 100.0, P["phi"], P["lam"], P["theta_G"])
A_bench = KG_ref ** -BENCH_theta_G
A_v = KG_ref ** -theta_G_v

error = None

# Why each failure happens, in economic terms: (text the model's message contains,
# explanation, what to change). The first match wins.
FAILURE_ECONOMICS = [
    ("income-tax rate",
     L("The income tax must raise its share of G from optimizers' labor and capital "
     "income; hand-to-mouth households pay none, so the more of them there are (a higher "
     "λ), the narrower the base. When the required rate reaches 100%, optimizers keep "
     "nothing of what they earn: an hour of work and a unit of saved capital pay nothing "
     "after tax, so they would neither work nor hold capital, and output and the tax base "
     "itself would vanish. A tax that takes all of the reward for working and saving "
     "cannot raise any revenue, so no equilibrium exists. This is the far side of the "
     "Laffer curve.",
       "소득세는 자기 몫의 G를 최적화 가계의 노동소득과 자본소득에서 거둬야 합니다. 유동성 제약 가계는 "
       "소득세를 내지 않으므로, 그 비중(λ)이 클수록 과세 기반이 좁아집니다. 필요한 세율이 100%에 "
       "이르면 최적화 가계는 번 것을 하나도 갖지 못합니다. 한 시간의 노동도, 저축한 자본 한 단위도 "
       "세후에는 아무것도 벌어 주지 못하므로 일하지도 자본을 보유하지도 않을 것이고, 산출과 과세 "
       "기반 자체가 사라집니다. 노동과 저축의 대가를 전부 가져가는 조세는 세수를 전혀 거둘 수 "
       "없으므로 균형이 존재하지 않습니다. 래퍼 곡선의 반대편입니다."),
     L("Lower the income tax's share (item B) and move it to the lump-sum or consumption "
     "tax, lower the hand-to-mouth share λ (item E), or lower G/Y (item A1 + C1).",
       "소득세의 비중(항목 B)을 낮춰 정액세나 소비세로 옮기거나, 유동성 제약 가계 비중 λ(항목 E)를 "
       "낮추거나, G/Y(항목 A1 + C1)를 낮추세요.")),
    ("firms need public capital",
     L("Production is Y = A·K^θK·(Kᴳ)^θG·N^θN. With θ_G > 0, public capital Kᴳ is an "
     "essential input, as in any Cobb-Douglas technology: with no Kᴳ at all, output is "
     "zero however much private capital and labor there are. Public capital wears out "
     "at the rate δ every year, so without public investment it shrinks to zero in the "
     "long run, and so does output.",
       "생산함수는 Y = A·K^θK·(Kᴳ)^θG·N^θN입니다. θ_G > 0이면 공공자본 Kᴳ는 모든 콥-더글러스 "
       "기술에서처럼 필수 투입물입니다. Kᴳ가 전혀 없으면 민간자본과 노동이 아무리 많아도 산출은 "
       "0입니다. 공공자본은 매년 δ의 비율로 감가상각되므로, 공공투자가 없으면 장기에 0으로 줄어들고 "
       "산출도 그렇게 됩니다."),
     L("Give public investment a positive share (item A2, or keep item C3 from cutting it "
     "to zero), or set θ_G = 0 (item F) so that public capital is not productive.",
       "공공투자에 양의 비중을 주거나(항목 A2, 또는 항목 C3가 이를 0까지 삭감하지 않게), "
       "θ_G = 0(항목 F)으로 두어 공공자본이 생산적이지 않게 하세요.")),
    ("consumption share <= 0",
     L("Output has four uses: Y = C + I + Iᴳ + Gᶜ. In the long run private investment I "
     "must replace the capital that wears out, I = δ·K, and the capital stock is pinned "
     "down by the after-tax return to capital. Public investment Iᴳ and in-kind transfer "
     "Gᶜ use up output directly (cash transfer Gᵀ only moves income, so it does not). "
     "Here private investment plus the resource-using parts of G already take all of "
     "output, so nothing is left for private consumption, which cannot be zero or "
     "negative.",
       "산출은 네 가지로 쓰입니다: Y = C + I + Iᴳ + Gᶜ. 장기에는 민간투자 I가 감가상각되는 자본을 "
       "대체해야 하고(I = δ·K), 자본스톡은 자본의 세후 수익률로 결정됩니다. 공공투자 Iᴳ와 현물이전 "
       "Gᶜ는 산출을 직접 사용합니다(현금이전 Gᵀ는 소득을 옮길 뿐이므로 그렇지 않습니다). 여기서는 "
       "민간투자와 G 중 자원을 쓰는 부분이 이미 산출 전부를 차지해 민간소비에 남는 것이 없는데, "
       "민간소비는 0이나 음수일 수 없습니다."),
     L("Lower G/Y (item A1 + C1), or move spending from public investment or in-kind "
     "transfer toward cash transfer (items A2 and C3).",
       "G/Y(항목 A1 + C1)를 낮추거나, 지출을 공공투자나 현물이전에서 현금이전으로 옮기세요(항목 A2와 C3).")),
    ("optimizer labor supply",
     L("Optimizers choose hours by equating the value of leisure with what an hour of work "
     "buys: θ_L·(Cᴼ + φ·Gᶜ)/(1 − Nᴼ) = (1−τʸ)·w/(1+τᶜ). Their consumption Cᴼ is what "
     "is left of the economy's private consumption after hand-to-mouth households "
     "consume. Here optimizers' effective consumption, Cᴼ + φ·Gᶜ, is so large relative "
     "to their after-tax wage that they would want more leisure than all of their time, "
     "that is, negative hours. Several forces push this way: optimizers own all the "
     "capital, so with a large hand-to-mouth share λ each of them is very rich (a strong "
     "income effect); high income and consumption taxes cut what an hour of work buys; "
     "and a high φ makes in-kind transfer count as their own consumption. Hours cannot be "
     "negative, so no equilibrium exists.",
       "최적화 가계는 여가의 가치와 한 시간의 노동으로 살 수 있는 것을 같게 하여 노동시간을 "
       "선택합니다: θ_L·(Cᴼ + φ·Gᶜ)/(1 − Nᴼ) = (1−τʸ)·w/(1+τᶜ). 이들의 소비 Cᴼ는 경제 전체의 "
       "민간소비에서 유동성 제약 가계가 소비하고 남은 것입니다. 여기서는 최적화 가계의 실효 소비 "
       "Cᴼ + φ·Gᶜ가 세후 임금에 비해 너무 커서, 가진 시간 전부보다 많은 여가, 즉 음의 노동시간을 "
       "원하게 됩니다. 여러 힘이 이 방향으로 작용합니다. 최적화 가계가 자본을 모두 소유하므로 λ가 "
       "크면 각자가 매우 부유하고(강한 소득효과), 높은 소득세와 소비세는 한 시간 노동의 대가를 "
       "줄이며, 높은 φ는 현물이전을 자기 소비처럼 여기게 합니다. 노동시간은 음수일 수 없으므로 "
       "균형이 존재하지 않습니다."),
     L("Lower the hand-to-mouth share λ (item E), the income or consumption tax's share "
     "(item B), G/Y (item A1 + C1), or φ (item D).",
       "유동성 제약 가계 비중 λ(항목 E), 소득세나 소비세의 비중(항목 B), G/Y(항목 A1 + C1), "
       "또는 φ(항목 D)를 낮추세요.")),
    ("Implied labor supply N=",
     L("Hours come from equating the value of leisure with what an hour of work buys after "
     "taxes, (1−τʸ)·w/(1+τᶜ). At these settings that condition has no solution with hours "
     "between 0 and all of the time endowment: taxes take so much of the reward for work "
     "that the household would choose to work zero or negative hours, which cannot be an "
     "equilibrium because it leaves no output to pay for G.",
       "노동시간은 여가의 가치와 한 시간의 노동으로 세후에 살 수 있는 것, (1−τʸ)·w/(1+τᶜ),을 같게 "
       "하여 정해집니다. 이 설정에서는 그 조건을 만족하는 노동시간이 0과 가용 시간 전체 사이에 "
       "없습니다. 조세가 노동의 대가를 너무 많이 가져가 가계가 0이나 음의 시간을 일하려 하며, 이는 "
       "G를 충당할 산출을 남기지 않으므로 균형이 될 수 없습니다."),
     L("Lower the income or consumption tax's share (item B) or G/Y (item A1 + C1).",
       "소득세나 소비세의 비중(항목 B) 또는 G/Y(항목 A1 + C1)를 낮추세요.")),
    ("consumption of one household type",
     L("Private consumption C is shared between the two types: C = λ·Cᴴ + (1−λ)·Cᴼ. "
     "Hand-to-mouth households consume their wages plus all of the cash transfer Gᵀ, "
     "minus the lump-sum tax. Here their consumption alone exceeds the economy's private "
     "consumption, so optimizers would be left with zero or negative consumption, which "
     "is impossible. Cash transfer is so large relative to what output leaves for private "
     "consumption that it claims more than all of it.",
       "민간소비 C는 두 유형이 나눠 갖습니다: C = λ·Cᴴ + (1−λ)·Cᴼ. 유동성 제약 가계는 임금과 "
       "현금이전 Gᵀ 전부에서 정액세를 뺀 만큼을 소비합니다. 여기서는 이들의 소비만으로 경제 전체의 "
       "민간소비를 넘어 최적화 가계에게 0이나 음의 소비가 남게 되는데, 이는 불가능합니다. 현금이전이 "
       "산출 중 민간소비에 남는 몫에 비해 너무 커서 그 전부보다 많이 차지하는 것입니다."),
     L("Lower the cash-transfer share (items A2 and C3), the hand-to-mouth share λ (item E), "
     "or G/Y (item A1 + C1).",
       "현금이전의 비중(항목 A2와 C3), 유동성 제약 가계 비중 λ(항목 E), 또는 G/Y(항목 A1 + C1)를 "
       "낮추세요.")),
    ("theta_L <= 0",
     L("The benchmark's labor-leisure condition cannot be met with positive hours: taxes "
     "take all of what an hour of work buys, so no weight on leisure θ_L makes households "
     "work the target 20% of their time.",
       "기준 경제의 노동-여가 조건을 양의 노동시간으로 만족시킬 수 없습니다. 조세가 한 시간 노동의 "
       "대가를 모두 가져가므로, 어떤 여가 가중치 θ_L로도 가계가 목표인 시간의 20%를 일하게 할 수 "
       "없습니다."),
     L("Lower the benchmark's income or consumption tax's share or its G/Y (⚙ Benchmark).",
       "기준 경제의 소득세나 소비세 비중 또는 G/Y를 낮추세요(⚙ 기준 경제).")),
    ("cuts a part of government spending below zero",
     L("Item C3 lowers one part of G by more than that part's current level. Spending "
     "cannot be negative: negative public investment would mean selling off public "
     "capital every year, negative in-kind transfer would mean households hand goods to "
     "the government, and negative cash transfer would be a tax, not a transfer.",
       "항목 C3가 G의 한 부분을 그 부분의 현재 수준보다 더 많이 줄입니다. 지출은 음수일 수 없습니다. "
       "음의 공공투자는 매년 공공자본을 매각한다는 뜻이고, 음의 현물이전은 가계가 정부에 재화를 "
       "건넨다는 뜻이며, 음의 현금이전은 이전이 아니라 조세입니다."),
     L("Make the cut (C1) smaller, or split it differently across the parts (C3).",
       "삭감폭(C1)을 줄이거나 각 부분에 다르게 나누세요(C3).")),
    ("not saddle-path stable",
     L("The steady states themselves exist; what fails is the path between them. "
     "Optimizers save by looking ahead: how much they consume today depends on the "
     "after-tax return they expect tomorrow. Normally exactly one path of consumption "
     "leads the economy to the new steady state (the saddle path). But here the budget "
     "must balance every year with a tax on income, so tax rates move with "
     "the tax base: if households expect less work and capital tomorrow, tomorrow's "
     "rates must rise to raise the same revenue, which lowers the after-tax reward to "
     "working and saving, which makes the expectation come true. When G/Y and the "
     "income tax are high, this feedback is strong enough that the "
     "economy no longer has a unique converging path (Schmitt-Grohé and Uribe, 1997, "
     "show the same for balanced-budget rules with income taxes). The consumption tax "
     "does not feed back this way, since it does not tax saving, and public investment "
     "raises the tax base over time, which weakens the feedback.",
       "정상상태 자체는 존재합니다. 실패하는 것은 그 사이의 경로입니다. 최적화 가계는 앞을 내다보고 "
       "저축합니다. 오늘 얼마나 소비할지는 내일 기대하는 세후 수익률에 달려 있습니다. 보통은 경제를 "
       "새 정상상태로 이끄는 소비 경로가 정확히 하나 있습니다(안장 경로). 그러나 여기서는 매년 "
       "소득세로 예산을 맞춰야 하므로 세율이 과세 기반과 함께 움직입니다. 가계가 내일 노동과 자본이 "
       "줄 것으로 예상하면, 같은 세수를 거두기 위해 내일의 세율이 올라야 하고, 이는 노동과 저축의 "
       "세후 대가를 낮춰 그 예상을 실현시킵니다. G/Y와 소득세가 높으면 이 되먹임이 충분히 강해져 "
       "경제에 수렴하는 유일한 경로가 더 이상 없습니다(Schmitt-Grohé and Uribe, 1997은 소득세를 쓰는 "
       "균형재정 규칙에서 같은 결과를 보입니다). 소비세는 저축에 과세하지 않으므로 이런 되먹임이 "
       "없고, 공공투자는 시간이 지나며 과세 기반을 넓혀 되먹임을 약화시킵니다."),
     L("Lower G/Y (item A1 + C1), move revenue from the income tax to the lump-sum or "
     "consumption tax (item B), or raise the public-investment share (item A2).",
       "G/Y(항목 A1 + C1)를 낮추거나, 세수를 소득세에서 정액세나 소비세로 옮기거나(항목 B), "
       "공공투자의 비중(항목 A2)을 높이세요.")),
    ("Complex eigenvalues",
     L("The path from the old to the new steady state would oscillate: capital and "
     "consumption would overshoot and swing back and forth around the new steady "
     "state. This happens when the year-to-year feedback between tax rates and the tax "
     "base, described for the saddle path, is strong but not quite strong enough to "
     "remove the saddle path altogether. This simplified solver handles only paths that "
     "converge without oscillating.",
       "기존 정상상태에서 새 정상상태로 가는 경로가 진동합니다. 자본과 소비가 새 정상상태를 지나쳐 "
       "그 주변에서 오르내리게 됩니다. 이는 안장 경로에서 설명한 세율과 과세 기반 사이의 해마다의 "
       "되먹임이 강하지만 안장 경로를 아예 없앨 만큼 강하지는 않을 때 일어납니다. 이 단순화된 "
       "풀이 방법은 진동 없이 수렴하는 경로만 다룹니다."),
     L("Lower G/Y (item A1 + C1) or the income tax's share (item B).",
       "G/Y(항목 A1 + C1) 또는 소득세의 비중(항목 B)을 낮추세요.")),
]


def explain_failure(message):
    """The model's message plus why it happens, in economic terms, and what to change."""
    for key, why, fix in FAILURE_ECONOMICS:
        if key in message:
            return (f"{message}\n\n**{L('Why this fails, in economic terms.', '경제학적으로 왜 실패하는가.')}** "
                    f"{why}\n\n**{L('What to change.', '무엇을 바꿀 것인가.')}** {fix}")
    return message


path_error = None
experiment = None
ss_old = ss_new = path = None


def section2_experiment(**kw):
    """Section S3's ΔG/Y experiment at the current sidebar settings."""
    return run_experiment(
        theta_N=theta_N_v, delta=delta_v, r=r_v, A=A_v, theta_G=theta_G_v,
        s_G_old=s_G_new_v, s_G_new=s_G_up_v, f_IG=f_IG_v, f_GT=f_GT_v,
        N_target=N_target_v, financing=tax_mix_v, T_sim=200,
        f_GC=f_GC_v, phi=phi_v, lam=lam_v, theta_L=theta_L_bench, f_new=f_up_v, **kw)


try:
    # The current economy's composition after item C's change (A1 + C1, split by C3).
    f_up_v = changed_composition(s_G_new_v, f_IG_v, f_GC_v, f_GT_v)
    experiment = section2_experiment(permanent=permanent, duration_years=duration_years)
    ss_old, ss_new, path = experiment.ss_old, experiment.ss_new, experiment.path
except ValueError as exc:  # the steady state itself is infeasible
    error = str(exc)
except RuntimeError as exc:  # raised by _solve_saddle_path only
    # The transition-path solver can lose saddle-path stability at extreme tax
    # rates (very high income-tax rates, especially with a low investment share)
    # even though the two steady states themselves are perfectly well-defined --
    # fall back to the steady states alone, so S3's long-run multipliers still
    # work; only its impact column needs the path and shows a scoped note below
    # instead of taking down the whole page.
    try:
        ss_old = steady_state_for_policy(theta_N_v, delta_v, r_v, A_v, theta_G_v,
                                          s_G_new_v, f_IG_v, f_GT_v, theta_L_bench,
                                          tax_mix_v, f_GC=f_GC_v, phi=phi_v,
                                          lam=lam_v)
        ss_new = steady_state_for_policy(theta_N_v, delta_v, r_v, A_v, theta_G_v,
                                          s_G_up_v, f_up_v[0], f_up_v[2], theta_L_bench,
                                          tax_mix_v, f_GC=f_up_v[1], phi=phi_v,
                                          lam=lam_v)
        path_error = str(exc)
    except Exception as exc2:  # noqa: BLE001 -- steady state itself is infeasible
        error = str(exc2)

st.title(L("[Fiscal Policy PBL](https://lms.kyonggi.ac.kr/mod/ubfile/view.php?id=1126685) Simulator I", "재정정책 PBL 시뮬레이션 1"))
st.caption(L("Public Economics · Prof. Dr. Gyun Cheol Gu", "공공경제학 · 구균철 교수"))

if error:
    st.error(L("These parameters don't yield a valid equilibrium: ", "이 파라미터로는 유효한 균형이 존재하지 않습니다: ") + explain_failure(error))
    st.stop()

if path_error:
    st.warning(
        L("⚠️ At these settings the transition path cannot be computed. ",
          "⚠️ 이 설정에서는 이행 경로를 계산할 수 없습니다. ")
        + explain_failure(path_error)
        + L("\n\nThe **steady-state comparisons and long-run multipliers below are still "
            "exact**; only the transition-path charts and impact multipliers need a "
            "converging path and are skipped.",
            "\n\n아래의 **정상상태 비교와 장기 승수는 여전히 정확합니다**. 수렴하는 경로가 필요한 "
            "이행 경로 그래프와 충격 승수만 생략됩니다.")
    )

# --------------------------------------------------------------------------
# Fixed benchmark steady state (the BENCH_* scenario defined at the top of the
# sidebar): a genuinely fixed reference point, independent of every sidebar
# control, so S1 below always shows *some* difference when composition,
# financing, θ_G, φ, or λ are moved -- not just when G/Y is.
# --------------------------------------------------------------------------

benchmark_error = None
ss_benchmark = None
ss_current = None
ss_reverted = None
cumulative_path = None
try:
    ss_benchmark = steady_state_for_policy(theta_N, delta_pct / 100.0, BENCH_r_pct / 100.0, A_bench, BENCH_theta_G,
                                            BENCH_s_G, BENCH_f_IG, BENCH_f_GT,
                                            theta_L_bench, BENCH_tax_mix,
                                            f_GC=BENCH_f_GC, phi=BENCH_phi, lam=BENCH_lam)
    # The same (benchmark) theta_L is used for "current settings" -- see theta_L_bench.
    # The current economy: the sidebar's settings with G/Y = A1 + C1.
    ss_current = steady_state_for_policy(theta_N_v, delta_v, r_v, A_v, theta_G_v,
                                          s_G_up_v, f_up_v[0], f_up_v[2],
                                          theta_L_bench, tax_mix_v,
                                          f_GC=f_up_v[1], phi=phi_v, lam=lam_v)
    # "Reverted" state under a TEMPORARY change in item C1: the current settings at
    # G/Y = A1, where G/Y returns once the change ends -- the true long-run anchor,
    # since financing/composition/θ_G don't revert (see regime_transition_path).
    ss_reverted = steady_state_for_policy(theta_N_v, delta_v, r_v, A_v, theta_G_v,
                                           s_G_new_v, f_IG_v, f_GT_v,
                                           theta_L_bench, tax_mix_v,
                                           f_GC=f_GC_v, phi=phi_v, lam=lam_v)
except Exception as exc:  # noqa: BLE001
    benchmark_error = str(exc)

def settings_comparison():
    """HTML table of the benchmark (A) vs the settings last applied with Run (B),
    with every changed item highlighted, plus a list of the changes for each section.
    Item C plays a different role by section: in S1/S2 it is part of (B) only
    (G/Y = A1 + C1), while S3 applies it to both (A) and (B), each from its own A1."""
    def num(x):
        return f"{x:.2f}".rstrip("0").rstrip(".")

    def diff(a, b, unit=""):
        d = b - a
        return f"{'+' if d > 0 else '−'}{num(abs(d))}{unit}"

    def triple(xs):
        return " / ".join(num(x) for x in xs)

    rows = []  # (item, benchmark, current, change or "", short summary of the change)

    def add(item, a, b, unit="", dunit=""):
        chg = diff(a, b, dunit) if abs(b - a) > 1e-9 else ""
        rows.append((item, num(a) + unit, num(b) + unit, chg,
                     f"{num(a)}{unit} → {num(b)}{unit}"))

    def add3(item, a, b, unit="", dunit=""):
        changed = any(abs(y - x) > 1e-9 for x, y in zip(a, b))
        chg = " / ".join(diff(x, y) for x, y in zip(a, b)) + dunit if changed else ""
        rows.append((item, triple(a) + unit, triple(b) + unit, chg,
                     f"{triple(a)}{unit} → {triple(b)}{unit}"))

    add(L("A1. Total gov't spending, G/Y", "A1. 총 정부지출, G/Y"), BENCH_s_G_pct, s_G_new_pct, "%", "%p")
    add3(L("A2. Composition of G: Iᴳ / Gᶜ / Gᵀ", "A2. G의 구성: Iᴳ / Gᶜ / Gᵀ"),
         (BENCH_f_IG_pct, BENCH_f_GC_pct, BENCH_f_GT_pct), (f_IG_pct, f_GC_pct, f_GT_pct),
         "%", "%p")
    add3(L("B. Tax mix: lump-sum / income / consumption", "B. 조세 구성: 정액세 / 소득세 / 소비세"),
         (BENCH_f_LS_pct, BENCH_f_Y_pct, BENCH_f_C_pct), tuple(100 * x for x in tax_mix_v),
         "%", "%p")
    how = (L("permanent", "영구적") if permanent
           else L(f"temporary, {duration_years} year(s)", f"일시적, {duration_years}년"))
    shock = f"{diff(0, dG_pct, '%p')}, {how}; " + L("split", "구성") + f" {triple(dX_pct)}%p"
    if dG_pct == 0:
        rows.append((L("C. Change in G/Y (C1, C2, C3)", "C. G/Y의 변화 (C1, C2, C3)"), L("none", "없음"), L("none", "없음"), "", ""))
    else:
        rows.append((L("C. Change in G/Y (C1, C2, C3)", "C. G/Y의 변화 (C1, C2, C3)"),
                     L("S1/S2: none<br>S3: same as (B), ", "S1/S2: 없음<br>S3: (B)와 동일, ")
                     + f"G/Y {num(BENCH_s_G_pct)}% → {num(BENCH_s_G_pct + dG_pct)}%",
                     f"{shock}<br>G/Y {num(s_G_new_pct)}% → {num(s_G_new_pct + dG_pct)}%",
                     L("S1/S2: part of (B) only<br>S3: applied to both", "S1/S2: (B)에만 포함<br>S3: 양쪽에 적용"),
                     f"{diff(0, dG_pct, '%p')} ({how})"))
    add(L("D. Value of in-kind transfer, φ", "D. 현물이전의 가치, φ"), BENCH_phi, phi)
    add(L("E. Hand-to-mouth share, λ", "E. 유동성 제약 가계 비중, λ"), BENCH_lam, lam)
    add(L("F. Public-capital productivity, θ_G", "F. 공공자본 생산성, θ_G"), BENCH_theta_G, theta_G)

    changes = [f"{r[0].split('. ')[0]} {r[4]}" for r in rows if r[3]]
    s3_changes = [x for x in changes if not x.startswith("C ")]
    if changes:
        s12 = L("**S1/S2 compare the benchmark (A) with these changes (B):** ",
                "**S1/S2는 기준 경제 (A)를 다음 변경 사항 (B)와 비교합니다:** ") + "; ".join(changes) + "."
    else:
        s12 = L("**The current settings are the benchmark**, so (A) and (B) are the same "
                "economy. Change a sidebar item and click **▶ Run** to compare.",
                "**현재 설정이 기준 경제와 같으므로** (A)와 (B)는 같은 경제입니다. 비교하려면 사이드바 "
                "항목을 바꾸고 **▶ 실행**을 누르세요.")
    if dG_pct == 0:
        s3 = L("**S3** needs a change in G/Y (item C1 ≠ 0).", "**S3**에는 G/Y의 변화(항목 C1 ≠ 0)가 필요합니다.")
    elif s3_changes:
        s3 = L(f"**S3 applies the same change in G/Y ({shock}) to both (A) and (B)**, so its "
               "multipliers differ only because of: ",
               f"**S3는 같은 G/Y 변화({shock})를 (A)와 (B) 모두에 적용**하므로, 승수는 다음 차이 "
               "때문에만 달라집니다: ") + "; ".join(s3_changes) + "."
    else:
        s3 = L(f"**S3 applies the same change in G/Y ({shock}) to both (A) and (B)**; nothing "
               "else differs, so their multipliers are identical.",
               f"**S3는 같은 G/Y 변화({shock})를 (A)와 (B) 모두에 적용**합니다. 다른 차이가 없으므로 "
               "두 승수는 같습니다.")
    st.markdown(s12 + "  \n" + s3)

    head = ("<tr><th class='item'>" + L("Item", "항목") + "</th><th>" + L("(A) Benchmark", "(A) 기준 경제")
            + (L(" (your own)", " (직접 설정)") if "bench" in st.session_state else "")
            + "</th><th>" + L("(B) Current settings", "(B) 현재 설정") + "</th><th>"
            + L("Change, (B) − (A)", "변화, (B) − (A)") + "</th></tr>")
    body = "".join(
        f"<tr class='{'chg' if chg else ''}'><td class='item'>{item}</td>"
        f"<td>{a}</td><td>{'<b>' + b + '</b>' if chg else b}</td>"
        f"<td class='delta'>{'<b>' + chg + '</b>' if chg else '—'}</td></tr>"
        for item, a, b, chg, _ in rows)
    st.markdown(
        "<style>"
        ".cmp-table{width:100%;border-collapse:collapse;font-size:0.92rem;}"
        ".cmp-table th,.cmp-table td{padding:0.3rem 0.6rem;text-align:center;}"
        ".cmp-table .item{text-align:left;}"
        ".cmp-table tr.chg td{background:rgba(255,170,0,0.22) !important;}"
        ".cmp-table tr.chg td.item{box-shadow:inset 4px 0 0 #f0a000;font-weight:600;}"
        ".cmp-table tr.chg td.delta{color:#e08600;}"
        "</style>"
        f"<table class='cmp-table'>{head}{body}</table>", unsafe_allow_html=True)
    st.caption(L("Highlighted rows differ from the benchmark. The table shows the settings "
               "last applied with ▶ Run; items rescaled to 100% are shown after rescaling.", "강조된 행은 기준 경제와 다른 항목입니다. 표는 마지막으로 ▶ 실행으로 적용한 설정을 "
                 "보여 주며, 100%로 재조정된 항목은 재조정 후의 값으로 표시됩니다."))


st.subheader(L("What Is Being Compared", "무엇을 비교하는가"))
settings_comparison()

st.info(
    L("**What this page compares.** **S1** and **S2** compare two economies: **(A) the "
    "benchmark**, a fixed reference economy (described under S1; change it with "
    "⚙ Benchmark), and **(B) the economy under the sidebar's current settings** (items "
    "A-F), with G/Y = A1 + C1. S1 compares their long-run equilibria; S2 follows the "
    "economy year by year as it moves from (A) to (B). **S3** changes only government "
    "spending, by item C (a rise or a cut, split as in item C3, for the time set in item "
    "C2), in both (A) and "
    "the current settings at A1, and compares how much each variable changes per dollar "
    "of the change in spending (the multiplier).", "**이 페이지가 비교하는 것.** **S1**과 **S2**는 두 경제를 비교합니다: **(A) 기준 경제**, "
      "즉 고정된 기준 경제(S1에 설명되어 있으며 ⚙ 기준 경제로 바꿀 수 있음)와 **(B) 사이드바의 현재 "
      "설정(항목 A-F)에 따른 경제**이며, G/Y = A1 + C1입니다. S1은 두 경제의 장기균형을 비교하고, "
      "S2는 경제가 (A)에서 (B)로 옮겨 가는 과정을 해마다 따라갑니다. **S3**는 (A)와 A1에서의 현재 "
      "설정 모두에서 정부지출만 항목 C만큼(증가 또는 삭감, 항목 C3처럼 나누어, 항목 C2에서 정한 "
      "기간 동안) 바꾸고, 지출 변화 1원당 각 변수가 얼마나 변하는지(승수)를 비교합니다.")
)
st.subheader(L("S1. Comparison between Old and New Equilibrium", "S1. 기존 균형과 새 균형의 비교"))
st.write(L("Exact, closed-form solution of the model's long-run (“great ratios”) "
         f"equilibrium: the **benchmark scenario** (tax revenue {BENCH_f_LS_pct:.0f}% lump-sum, "
         f"{BENCH_f_Y_pct:.0f}% income tax, {BENCH_f_C_pct:.0f}% consumption tax; "
         f"θ_G={BENCH_theta_G:.2f}, r={BENCH_r_pct}%, G/Y={BENCH_s_G_pct:.0f}% split into "
         f"{BENCH_f_IG_pct:.0f}% public investment, {BENCH_f_GC_pct:.0f}% in-kind transfer and "
         f"{BENCH_f_GT_pct:.0f}% cash transfer, φ={BENCH_phi:.2f}, hand-to-mouth share "
         f"λ={BENCH_lam:.2f}; θ_N=0.58 and δ=10%) vs. "
         "**whatever the sidebar is currently set to**.", f"모형의 장기(“대비율”) 균형에 대한 정확한 닫힌 형태의 해: **기준 시나리오**(세수 정액세 "
           f"{BENCH_f_LS_pct:.0f}%, 소득세 {BENCH_f_Y_pct:.0f}%, 소비세 {BENCH_f_C_pct:.0f}%; "
           f"θ_G={BENCH_theta_G:.2f}, r={BENCH_r_pct}%, G/Y={BENCH_s_G_pct:.0f}%를 공공투자 "
           f"{BENCH_f_IG_pct:.0f}%, 현물이전 {BENCH_f_GC_pct:.0f}%, 현금이전 {BENCH_f_GT_pct:.0f}%로 "
           f"나눔, φ={BENCH_phi:.2f}, 유동성 제약 가계 비중 λ={BENCH_lam:.2f}; θ_N=0.58, δ=10%) 대 "
           "**사이드바의 현재 설정**."))
if not permanent:
    st.info(L(f"**The change in item C1 is temporary (item C2).** G/Y is A1 + C1 = "
            f"{s_G_new_pct + dG_pct:.1f}% for {duration_years} year(s) and then returns to "
            f"A1's {s_G_new_pct:.1f}%, while the other current settings stay. So column (B) "
            "is the equilibrium the economy ends at: the current settings with G/Y = A1. The "
            "years don't change that equilibrium, but they do change the path to it and so "
            "the accumulated welfare rows, which add up the same path as S2.", f"**항목 C1의 변화는 일시적입니다(항목 C2).** G/Y는 {duration_years}년 동안 A1 + C1 = "
              f"{s_G_new_pct + dG_pct:.1f}%였다가 A1의 {s_G_new_pct:.1f}%로 돌아가고, 다른 현재 설정은 "
              "그대로 유지됩니다. 따라서 열 (B)는 경제가 최종적으로 도달하는 균형, 즉 G/Y = A1인 현재 "
              "설정입니다. 기간은 그 균형을 바꾸지 않지만, 그 균형으로 가는 경로를 바꾸므로 S2와 같은 "
              "경로를 합산하는 누적 후생 행을 바꿉니다."))

if benchmark_error:
    st.error(L("Could not compute the benchmark steady state: ", "기준 경제의 정상상태를 계산할 수 없습니다: ") + explain_failure(benchmark_error))
else:
    bench_left_label = L("(A) Benchmark's initial equilibrium", "(A) 기준 경제의 초기 균형")
    bench_right_label = (L("(B) Current settings' long-run equilibrium", "(B) 현재 설정의 장기균형")
                         if permanent else
                         L(f"(B) Current settings' long-run equilibrium, G/Y back at A1 = {s_G_new_pct:.1f}%",
                           f"(B) 현재 설정의 장기균형, G/Y는 A1 = {s_G_new_pct:.1f}%로 복귀"))
    # With a temporary change (item C2) G/Y returns to A1, so the economy settles at
    # ss_reverted: the current settings at G/Y = A1, as in S2.
    ss_B = ss_current if permanent else ss_reverted
    bench_pct_label = L("(C) % or %p change", "(C) % 또는 %p 변화")

    # Household-type rows need hand-to-mouth households in both scenarios.
    show_types = ss_benchmark.lam > 0 and ss_B.lam > 0

    bench_rows = equilibrium_rows(ss_benchmark, show_types)
    current_rows = equilibrium_rows(ss_B, show_types)
    if show_types:
        # Welfare as an index, (A) = 100: (B) is 100 plus the consumption-equivalent gain of
        # living in steady state (B) rather than (A), so the % change column is that gain.
        out_bench = household_outcomes(ss_benchmark, np.zeros((6, 1)))
        gains_ss = welfare_gains(out_bench, household_outcomes(ss_B, np.zeros((6, 1))),
                                 1.0 / (1.0 + r_v), theta_L_bench, phi_v, long_run=True, last_year=0)
        # Accumulated: lifetime welfare along the move from (A) to (B), years of
        # adjustment included, permanent or temporary per item C2 (the same path and
        # sum as S2's accumulated panels).
        try:
            s1_path = regime_transition_path(ss_benchmark, ss_current, ss_reverted=ss_reverted,
                                             permanent=permanent, duration_years=duration_years,
                                             T_sim=200)
            gains_acc = welfare_gains(out_bench, household_outcomes(ss_B, s1_path.state),
                                      1.0 / (1.0 + r_v), theta_L_bench, phi_v)
        except Exception:  # noqa: BLE001
            gains_acc = {"O": np.nan, "H": np.nan, "all": np.nan}
        for label, k in ((L("per optimizer", "최적화 가계 1인당"), "O"),
                         (L("per hand-to-mouth household", "유동성 제약 가계 1인당"), "H"),
                         (L("per person, average", "전체 1인당 평균"), "all")):
            for part, gains in ((L("new equilibrium", "새 균형"), gains_ss),
                                (L("accumulated, old to new equilibrium", "누적, 기존 균형에서 새 균형까지"),
                                 gains_acc)):
                var = L(f"Welfare index, {label}: {part} (A = 100)", f"후생지수, {label}: {part} (A = 100)")
                bench_rows.append(("Welfare", var, 100.0))
                current_rows.append(("Welfare", var, 100.0 + gains[k]))
    bench_table = pd.DataFrame({
        "Category": [cat for cat, _, _ in bench_rows],
        "Variable": numbered(bench_rows),
        bench_left_label: [x for _, _, x in bench_rows],
        bench_right_label: [x for _, _, x in current_rows],
    })
    bench_both_zero = (bench_table[bench_left_label] == 0) & (bench_table[bench_right_label] == 0)
    bench_table[bench_pct_label] = 100 * (bench_table[bench_right_label] / bench_table[bench_left_label].replace(0, np.nan) - 1)
    bench_table.loc[bench_both_zero, bench_pct_label] = 0.0
    # The bar chart below keeps the % change of every row. In the table, rates measured
    # in % (interest, rental and tax rates) show their change in percentage points, and
    # the Gini rows show the difference (B) − (A), since a % change of a rate or of a
    # Gini coefficient is hard to read.
    bench_pct_change = bench_table[bench_pct_label].copy()
    pp_rows = (bench_table["Variable"].str.contains(" rate")
               & bench_table["Variable"].str.strip().str.endswith("(%)"))
    gini_rows = bench_table["Variable"].str.contains("Gini coefficient")
    diff_rows = pp_rows | gini_rows
    bench_table.loc[diff_rows, bench_pct_label] = (bench_table.loc[diff_rows, bench_right_label]
                                                   - bench_table.loc[diff_rows, bench_left_label])

    bench_table["Category"] = bench_table["Category"].map(tr)
    bench_table["Variable"] = bench_table["Variable"].map(tr)
    bench_table = bench_table.rename(columns={"Category": L("Category", "구분"),
                                              "Variable": L("Variable", "변수")})
    st.dataframe(
        bench_table.style
        .format("{:.4f}", subset=[bench_left_label, bench_right_label], na_rep="n/a")
        .format("{:+.2f}%", subset=pd.IndexSlice[~diff_rows, [bench_pct_label]], na_rep="n/a")
        .format("{:+.2f}%p", subset=pd.IndexSlice[pp_rows, [bench_pct_label]], na_rep="n/a")
        .format("{:+.4f}", subset=pd.IndexSlice[gini_rows, [bench_pct_label]], na_rep="n/a"),
        hide_index=True,
        use_container_width=True,
    )

    def row_numbers(rows):
        return ", ".join(v.split(".")[0].strip() for v in bench_table.loc[rows, L("Variable", "변수")])

    note = L("Column (C) shows the % change, or the change in percentage points (%p) for the "
             f"rates measured in % (rows {row_numbers(pp_rows)}).",
             f"열 (C)는 % 변화를 보여 주며, %로 측정되는 비율(행 {row_numbers(pp_rows)})은 %p 변화를 "
             "보여 줍니다.")
    if gini_rows.any():
        note += L(f" **Exception:** for the Gini coefficients (rows {row_numbers(gini_rows)}), "
                  "it shows the difference (B) − (A).",
                  f" **예외:** 지니계수(행 {row_numbers(gini_rows)})는 차이 (B) − (A)를 보여 줍니다.")
    st.caption(note)
    if show_types:
        st.caption(L(
            "**Inequality** compares the two household types in each steady state; higher "
            "means more inequality. **Welfare** is an index with (A) = 100: (B) is 100 plus "
            "a consumption-equivalent gain, the % rise in (A)'s consumption, every year, that "
            "would make a household as happy as under (B). So its % change is that gain. "
            "**New equilibrium** compares the two steady states only: living in (B) rather "
            "than (A). **Accumulated, old to new equilibrium** counts the whole move instead: "
            "lifetime utility from year 0, when the economy still has (A)'s capital, through "
            f"the years of adjustment (summed to year {WELFARE_LAST_YEAR}, then held), "
            "discounted with β = 1/(1+r). S2's Welfare tab shows both year by year. All are "
            "valued with the current φ (item D).",
            "**불평등**은 각 정상상태에서 두 가계 유형을 비교하며, 값이 클수록 불평등이 큽니다. "
            "**후생**은 (A) = 100인 지수입니다. (B)는 100에 소비등가 이득, 즉 가계가 (B)에서만큼 "
            "행복해지도록 (A)의 소비를 매년 몇 % 늘려야 하는지를 더한 값이므로, % 변화가 곧 그 "
            "이득입니다. **새 균형**은 두 정상상태만 비교합니다: (A) 대신 (B)에서 사는 것. **누적, "
            "기존 균형에서 새 균형까지**는 이동 전체를 셉니다: 경제가 아직 (A)의 자본을 가진 0년차부터 "
            f"조정 기간을 거치는 생애 효용(최대 {WELFARE_LAST_YEAR}년차까지 합산한 뒤 그 값을 유지)을 "
            "β = 1/(1+r)로 할인합니다. S2의 후생 탭은 둘 다 해마다 보여 줍니다. 모두 현재의 φ(항목 "
            "D)로 평가합니다."
        ))

    # One bar for every row of the table above, in the same order.
    bench_bar_vars = bench_table[L("Variable", "변수")].str.strip().tolist()
    # Rounded so floating-point noise (e.g. -3e-14% when (B) equals (A)) draws no bar.
    bench_bar_heights = bench_pct_change.fillna(0.0).round(8).values + 0.0
    bench_bar_text = [("n/a" if pd.isna(v) else f"{v:+.2f}%") for v in bench_pct_change.values]
    fig_bench_bar = go.Figure(go.Bar(x=bench_bar_vars, y=bench_bar_heights,
                                      marker_color=["#2563eb" if v >= 0 else "#dc2626" for v in bench_bar_heights],
                                      text=bench_bar_text, textposition="outside"))
    fig_bench_bar.update_layout(title=L("% change from the benchmark scenario", "기준 시나리오 대비 % 변화"),
                                 yaxis_title=L("% change", "% 변화"), height=520, margin=dict(t=50, b=20))
    st.plotly_chart(fig_bench_bar, use_container_width=True)

    st.subheader(L("S2. Transition from Old to New Equilibrium", "S2. 기존 균형에서 새 균형으로의 이행"))
    st.write(L("Perfect-foresight transition path, imagining the "
             "economy starts with the benchmark's capital stocks and this new "
             "regime -- tax mix, composition, φ, θ_G, and household types -- is put permanently in "
             "place at year 0. **G/Y specifically respects the Duration control "
             "(item C2)**: Permanent means it jumps to A1 + C1 and stays; Temporary means it "
             f"is A1 + C1 for the chosen number of years and then returns to A1's "
             f"{s_G_new_pct:.1f}% (everything else stays at current settings). "
             "Every chart shows **levels, in the same units as S1's table**. In each "
             "chart the dotted gray line is the benchmark level (column A) and the dashed "
             "line is the level the path settles at in the new equilibrium.", "완전예견 이행 경로입니다. 경제가 기준 경제의 자본스톡에서 출발하고, 이 새로운 체제(조세 "
               "구성, 지출 구성, φ, θ_G, 가계 유형)가 0년차에 영구적으로 도입된다고 상정합니다. **G/Y만은 "
               "지속 기간 설정(항목 C2)을 따릅니다**: 영구적이면 A1 + C1로 뛰어올라 머물고, 일시적이면 "
               f"선택한 기간 동안 A1 + C1이었다가 A1의 {s_G_new_pct:.1f}%로 돌아갑니다(나머지는 현재 설정 "
               "그대로). 모든 그래프는 **S1의 표와 같은 단위의 수준**을 보여 줍니다. 각 그래프에서 회색 "
               "점선은 기준 경제의 수준(열 A), 파선은 경로가 새 균형에서 도달하는 수준입니다."))
    try:
        cumulative_path = regime_transition_path(ss_benchmark, ss_current, ss_reverted=ss_reverted,
                                                  permanent=permanent, duration_years=duration_years,
                                                  T_sim=200)
    except Exception as exc:  # noqa: BLE001
        cumulative_path = None
        # The same failure as Section S3's path is explained once, at the top of the page.
        st.error(L("Could not compute the cumulative transition path: ", "누적 이행 경로를 계산할 수 없습니다: ") +
                 (L(f"{exc} The reason is explained at the top of the page.", f"{exc} 이유는 페이지 맨 위에 설명되어 있습니다.")
                  if path_error and str(exc) == path_error else explain_failure(str(exc))))

if not benchmark_error and cumulative_path is not None:
    cp = cumulative_path
    ss_end = ss_current if permanent else ss_reverted  # the equilibrium the path settles at
    # Exact levels along the path (taxes, R, incomes, inequality, welfare).
    perf = household_outcomes(ss_end, cp.state)
    perf_bench = household_outcomes(ss_benchmark, np.zeros((6, 1)))
    perf_bad = ~np.isfinite(perf["Y"]) | ~np.isfinite(perf["income_O"])
    if show_types:
        perf_bad |= ~np.isfinite(perf["CH"])
    perf_warning = L(
        f"In {int(perf_bad.sum())} year(s) of the transition (from year "
        f"{int(np.argmax(perf_bad))}) the model's exact equations have no solution: "
        "the economy starts so far from its new steady state (for example, with far "
        "more capital than it needs) that some household would have to work negative "
        "hours. Those years are left blank and welfare cannot be computed.\n\n"
        "**Why this fails, in economic terms.** The path is computed by approximating "
        "the economy around its new steady state, which is accurate for small changes. "
        "Here the economy starts far from that steady state, so the approximate path "
        "gives optimizers so much consumption relative to their after-tax wage, or "
        "leaves hand-to-mouth households so little, that the exact labor-leisure "
        "condition θ_L·(C + φ·Gᶜ)/(1 − N) = after-tax wage/(1+τᶜ) would need negative "
        "hours. In reality households would adjust gradually, but this approximation "
        "cannot follow them that far from the steady state.\n\n"
        "**What to change.** Make the policy change smaller: a smaller C1, or current "
        "settings closer to the benchmark.",
        f"이행 기간 중 {int(perf_bad.sum())}개 연도({int(np.argmax(perf_bad))}년차부터)에서 모형의 "
        "정확한 방정식에 해가 없습니다. 경제가 새 정상상태에서 너무 멀리(예: 필요한 것보다 훨씬 많은 "
        "자본을 가지고) 출발해 어떤 가계는 음의 시간을 일해야 하기 때문입니다. 그 연도는 비워 두며 "
        "후생은 계산할 수 없습니다.\n\n"
        "**경제학적으로 왜 실패하는가.** 경로는 새 정상상태 주변에서 경제를 근사하여 계산하며, 이는 "
        "작은 변화에 대해 정확합니다. 여기서는 경제가 그 정상상태에서 멀리 출발하므로, 근사 경로가 "
        "최적화 가계에게 세후 임금에 비해 너무 많은 소비를 주거나 유동성 제약 가계에게 너무 적게 남겨, "
        "정확한 노동-여가 조건 θ_L·(C + φ·Gᶜ)/(1 − N) = 세후 임금/(1+τᶜ)이 음의 노동시간을 "
        "요구하게 됩니다. 현실에서는 가계가 점진적으로 조정하겠지만, 이 근사는 정상상태에서 그렇게 "
        "멀리까지 따라가지 못합니다.\n\n"
        "**무엇을 바꿀 것인가.** 정책 변화를 작게 하세요: 더 작은 C1, 또는 기준 경제에 더 가까운 "
        "현재 설정.")
    if perf_bad.any():
        st.warning(perf_warning)

    def from_bench(dev, bench_level):
        """Levels along the path from % (log) deviations from the benchmark level."""
        return bench_level * np.exp(np.asarray(dev, dtype=float) / 100.0)

    b, e = ss_benchmark, ss_end
    R_bench = b.theta_K * b.Y / b.K
    s1b_tabs = {
        # Output from the model's exact equations along the path, like the other
        # exact series (taxes, R, incomes), so year 0 is the exact impact on output.
        "Commodity market": ([("Output Y", perf["Y"], "#2563eb", b.Y),
                             ("Consumption C", from_bench(cp.C, b.C), "#16a34a", b.C),
                             ("Investment I", from_bench(cp.I, b.I), "#f59e0b", b.I),
                             ("Government spending share G/Y (%)", perf["G"] / perf["Y"] * 100,
                              "#7c3aed", b.G / b.Y * 100)],
                            L("Here the \"shock\" is the *entire* gap between the benchmark and the "
                            "sidebar's current settings, not a single isolated policy lever. "
                            "G/Y is government spending as a share of output in each year: it "
                            "moves with both the spending path and output.",
 "여기서 \"충격\"은 하나의 정책 수단이 아니라 기준 경제와 사이드바의 현재 설정 사이의 "
                              "*전체* 차이입니다. G/Y는 매년 산출 대비 정부지출의 비중으로, 지출 경로와 산출 "
                              "모두에 따라 움직입니다.")),
        "Capital market": ([("Private capital K", from_bench(cp.K, b.K), "#2563eb", b.K),
                                     ("Public capital Kᴳ", from_bench(cp.KG, b.KG), "#16a34a", b.KG),
                                     ("Real interest rate r (%)", (e.r + cp.r_bp / 10000.0) * 100,
                                      "#7c3aed", b.r * 100),
                                     ("Rental rate of capital R (%)", perf["R"] * 100, "#f59e0b",
                                      R_bench * 100)],
                                    L("Watch how far and how fast private (and, if θ_G>0, public) "
                                    "capital has to move to reach the new regime's steady state. "
                                    "**r is fixed only in steady state**: there 1 + r = 1/β, so every "
                                    "steady state (the benchmark, the current settings, the end of "
                                    "the path) has the same r. **Along the path r is the market "
                                    "return** and moves: the Euler equation sets "
                                    "rₜ = (1−τʸₜ₊₁)·Rₜ₊₁ − δ, the after-tax return on capital "
                                    "next year. At year 0 capital is stuck at its old level while "
                                    "hours jump, so R, and with it r, jumps; as capital adjusts, r "
                                    "returns to the benchmark's. R need not return: in steady state "
                                    "(1−τʸ)R = r + δ, so R moves with the income-tax rate. R comes "
                                    "from the model's exact equations along the path.",
 "새 체제의 정상상태에 이르기 위해 민간자본(θ_G>0이면 공공자본도)이 얼마나 멀리, "
                                      "얼마나 빨리 움직여야 하는지 보세요. **r은 정상상태에서만 고정됩니다**: "
                                      "거기서는 1 + r = 1/β이므로 모든 정상상태(기준 경제, 현재 설정, 경로의 "
                                      "끝)의 r이 같습니다. **경로 위에서 r은 시장 수익률**이며 움직입니다: 오일러 "
                                      "방정식이 rₜ = (1−τʸₜ₊₁)·Rₜ₊₁ − δ, 즉 다음 해 자본의 세후 수익률을 정합니다. "
                                      "0년차에는 자본이 예전 수준에 묶여 있는 반면 노동시간이 뛰므로 R과 함께 r도 "
                                      "뛰고, 자본이 조정되면서 r은 기준 경제의 값으로 돌아갑니다. R은 돌아갈 필요가 "
                                      "없습니다: 정상상태에서 (1−τʸ)R = r + δ이므로 R은 소득세율과 함께 움직입니다. "
                                      "R은 경로를 따라 모형의 정확한 방정식에서 구합니다.")),
        "Labor market": ([("Total Hours N (% of time)", from_bench(cp.N, b.N * 100), "#2563eb", b.N * 100),
                          ("Real wage w", from_bench(cp.W, b.w), "#dc2626", b.w),
                          ("Labor productivity Y/N (output per hour)", from_bench(cp.Y - cp.N, b.Y / b.N),
                           "#16a34a", b.Y / b.N)],
                         L("Labor and the wage jump immediately to reflect the new regime's prices; "
                         "only capital is predetermined and adjusts gradually. Labor productivity "
                         "rises when capital per hour rises -- private capital K through saving, "
                         "public capital Kᴳ through public investment. With a fixed labor share, "
                         "the wage is that share of labor productivity, w = θ_N·Y/N, so the two "
                         "move together.",
 "노동과 임금은 새 체제의 가격을 반영해 즉시 뛰고, 자본만 미리 정해져 있어 점진적으로 "
                           "조정됩니다. 노동생산성은 시간당 자본이 늘 때 오릅니다. 민간자본 K는 저축을 통해, "
                           "공공자본 Kᴳ는 공공투자를 통해 늘어납니다. 노동소득분배율이 고정되어 있으므로 "
                           "임금은 노동생산성의 그 비율, w = θ_N·Y/N이고, 둘은 함께 움직입니다.")),
        "Gov't expenditure": ([("Government spending G (total)", perf["G"], "#6b7280", b.G),
                                 ("Public investment Iᴳ", perf["IG"], "#2563eb", b.IG),
                                 ("In-kind transfer Gᶜ", perf["GC"], "#16a34a", b.GC),
                                 ("Cash transfer Gᵀ", perf["GT"], "#db2777", b.GT)],
                                L("Each part of G moves to its level in the new equilibrium; a "
                                "temporary change (item C2) moves each part by its own amount "
                                "(item C3) for the chosen years.",
 "G의 각 부분은 새 균형의 수준으로 옮겨 갑니다. 일시적 변화(항목 C2)는 선택한 "
                                  "기간 동안 각 부분을 각자의 크기(항목 C3)만큼 움직입니다.")),
        "Gov't revenue": ([("Government revenue (total)", government_revenue(perf), "#6b7280",
                            government_revenue(perf_bench)[0]),
                           ("Income-tax rate τʸ (%)", perf["tau_y"] * 100, "#2563eb", b.tau_y * 100),
                           ("Consumption-tax rate τᶜ (%)", perf["tau_c"] * 100, "#16a34a",
                            b.tau_c * 100),
                           ("Lump-sum tax T (per person)", perf["T"], "#f59e0b", b.T)],
                  L("Each tax raises its share of G (item B) every year: the lump-sum tax T moves "
                  "with G, and the income- and consumption-tax rates adjust as their bases move. "
                  "So total revenue, T + τʸ·(optimizers' labor and capital income) + τᶜ·C, "
                  "equals government spending G every year (a balanced budget). They come from "
                  "the model's exact equations along the path.",
 "각 조세는 매년 자기 몫의 G(항목 B)를 거둡니다. 정액세 T는 G와 함께 움직이고, "
                    "소득세율과 소비세율은 과세 기반이 움직이면 조정됩니다. 그래서 총세수 "
                    "T + τʸ·(최적화 가계의 노동·자본소득) + τᶜ·C는 매년 정부지출 G와 같습니다(균형재정). "
                    "이 값들은 경로를 따라 모형의 정확한 방정식에서 구합니다.")),
    }
    if show_types:
        group_note = L("Per person is one household of the type; group total is the type's part "
                       "of the economy's total, e.g. (1−λ)·Cᴼ. The two types' group totals add up "
                       "to the economy's total: (1−λ)·Cᴼ + λ·Cᴴ = C and (1−λ)·Nᴼ + λ·Nᴴ = N. "
                       "So group totals of hours are in the same unit as N, % of time, and add up "
                       "to N, not to 100.",
                       "1인당은 해당 유형의 가계 하나이고, 집단 합계는 경제 전체 중 그 유형의 몫입니다(예: "
                       "(1−λ)·Cᴼ). 두 유형의 집단 합계를 더하면 경제 전체가 됩니다: (1−λ)·Cᴼ + λ·Cᴴ = C, "
                       "(1−λ)·Nᴼ + λ·Nᴴ = N. 따라서 노동시간의 집단 합계는 N과 같은 단위(시간 대비 %)이며, "
                       "더하면 100이 아니라 N이 됩니다.")
        CO, NO = from_bench(cp.CO, b.CO), from_bench(cp.NO, b.NO * 100)
        CH = from_bench(cp.CH, b.CH)
        o_b, o_e, h_b, h_e = 1 - b.lam, 1 - e.lam, b.lam, e.lam
        nh_works = b.NH > 0 and e.NH > 0
        NH = from_bench(cp.NH, b.NH * 100)
        # The former "Optimizers" and "Hand-to-mouth" tabs in one: optimizers' charts in
        # the left column, hand-to-mouth households' in the right, row by row.
        opt_specs = [("Optimizers: consumption Cᴼ (per person)", CO, "#0d9488", b.CO),
                     ("Optimizers: consumption (1−λ)·Cᴼ (group total)", o_e * CO, "#2563eb", o_b * b.CO),
                     ("Optimizers: hours Nᴼ (% of time, per person)", NO, "#f59e0b", b.NO * 100),
                     ("Optimizers: hours (1−λ)·Nᴼ (% of time, group total)", o_e * NO, "#dc2626",
                      o_b * b.NO * 100)]
        htm_specs = [("Hand-to-mouth: consumption Cᴴ (per person)", CH, "#db2777", b.CH),
                     ("Hand-to-mouth: consumption λ·Cᴴ (group total)", h_e * CH, "#2563eb", h_b * b.CH)]
        if nh_works:
            htm_specs += [("Hand-to-mouth: hours Nᴴ (% of time, per person)", NH, "#f59e0b", b.NH * 100),
                          ("Hand-to-mouth: hours λ·Nᴴ (% of time, group total)", h_e * NH, "#dc2626",
                           h_b * b.NH * 100)]
        s1b_tabs["Optimizers vs Hand-to-mouth"] = (
            [spec for pair in zip(opt_specs, htm_specs) for spec in pair] + opt_specs[len(htm_specs):],
            L("Optimizers (share 1−λ) on the left, hand-to-mouth households (share λ) on the right. ",
              "왼쪽은 최적화 가계(비중 1−λ), 오른쪽은 유동성 제약 가계(비중 λ)입니다. ")
            + group_note
            + ("" if nh_works else L(" Hand-to-mouth households do not work in at least one "
               "scenario, so the path of their hours is not computed and is left out.",
               " 적어도 한 시나리오에서 유동성 제약 가계가 일하지 않으므로 이들의 노동시간 경로는 "
               "계산하지 않고 생략합니다.")))

    years_to_show = st.slider(L("Years to display", "표시할 연수"), 5, 100, 50, 5, key=wkey("years_to_show_cumulative"))
    yrs = cp.years[:years_to_show]
    if show_types:
        def gini(out, lam):
            return two_group_gini(lam, out["income_H"], out["income_O"])

        def market(out):  # market income (labor + capital) per optimizer, per hand-to-mouth household
            return out["labor_O"] + out["capital_O"], out["labor_H"]

        (m_O, m_H), (mb_O, mb_H) = market(perf), market(perf_bench)
        s1b_tabs["Household's Income"] = (
            [(name, perf[k], color, perf_bench[k][0]) for name, k, color in (
                ("Labor income, average wN", "labor", "#2563eb"),
                ("Labor income per optimizer wNᴼ", "labor_O", "#0d9488"),
                ("Labor income per hand-to-mouth household wNᴴ", "labor_H", "#db2777"),
                ("Capital income per optimizer RKᴼ", "capital_O", "#7c3aed"))]
            + [("Market income per optimizer wNᴼ + RKᴼ (per person)", m_O, "#0d9488", mb_O[0]),
               ("Market income of optimizers (1−λ)·(wNᴼ + RKᴼ) (group total)", (1 - e.lam) * m_O,
                "#0d9488", (1 - b.lam) * mb_O[0]),
               ("Market income per hand-to-mouth household wNᴴ (per person)", m_H, "#db2777", mb_H[0]),
               ("Market income of hand-to-mouth households λ·wNᴴ (group total)", e.lam * m_H,
                "#db2777", b.lam * mb_H[0])]
            + [(name, perf[k], color, perf_bench[k][0]) for name, k, color in (
                ("Disposable income per optimizer yᴼ", "income_O", "#0d9488"),
                ("Disposable income per hand-to-mouth household yᴴ", "income_H", "#db2777"))],
            L("Labor income is the wage times hours; capital income is the rental rate times "
            "the capital stock. Only optimizers own capital, so all capital income is theirs: "
            "each optimizer owns Kᴼ = K/(1−λ). **Market income** is labor plus capital income "
            "before taxes and without cash transfer; the two group totals add up to wN + RK. "
            "**Disposable income** is what each household "
            "can spend, the right-hand side of its budget constraint (Appendix A.3-A.4): for "
            "optimizers, labor and capital income after the income tax τʸ, minus the lump-sum "
            "tax; for hand-to-mouth households, their wage income plus cash transfer, minus the "
            "lump-sum tax. Both then pay the consumption tax on what they consume out of it. "
            "These come "
            "from the model's exact equations along the path.",
            "노동소득은 임금 곱하기 노동시간이고, 자본소득은 임대료율 곱하기 자본스톡입니다. 최적화 "
            "가계만 자본을 소유하므로 자본소득은 모두 이들의 것이며, 최적화 가계 하나는 Kᴼ = K/(1−λ)를 "
            "소유합니다. **시장소득**은 세전, 현금이전 제외 노동소득과 자본소득의 합이며, 두 집단 합계를 "
            "더하면 wN + RK가 됩니다. **가처분소득**은 각 가계가 쓸 수 있는 금액, 즉 예산제약의 "
            "우변입니다(부록 A.3-A.4): 최적화 가계는 소득세 τʸ를 낸 뒤의 노동·자본소득에서 정액세를 뺀 "
            "것이고, 유동성 제약 가계는 임금소득과 현금이전에서 정액세를 뺀 것입니다. 두 유형 모두 그 "
            "가운데 소비하는 부분에 소비세를 냅니다. 이 값들은 경로를 따라 모형의 정확한 방정식에서 "
            "구합니다."))
        s1b_tabs["Inequality"] = (
            [("Gini coefficient of market income", two_group_gini(e.lam, m_H, m_O), "#f59e0b",
              two_group_gini(b.lam, mb_H, mb_O)[0]),
             ("Gini coefficient of disposable income", gini(perf, e.lam), "#dc2626",
              gini(perf_bench, b.lam)[0]),
             ("Disposable income ratio yᴼ/yᴴ (per person)", perf["income_O"] / perf["income_H"],
              "#2563eb", perf_bench["income_O"][0] / perf_bench["income_H"][0]),
             ("Consumption ratio Cᴼ/Cᴴ (per person)", perf["CO"] / perf["CH"], "#16a34a",
              perf_bench["CO"][0] / perf_bench["CH"][0]),
             ("Hours gap Nᴼ − Nᴴ (percentage points of time)", 100 * (perf["NO"] - perf["NH"]),
              "#6b7280", 100 * (perf_bench["NO"][0] - perf_bench["NH"][0]))],
            L("Two ways to measure inequality between the two household types; higher means "
            "more inequality. The ratios compare an average optimizer with an average "
            "hand-to-mouth household (2 means twice as much). The Gini coefficient runs from 0 "
            "(equal) to 1; with two groups it equals λ(1−λ)·|yᴼ − yᴴ| / (average income), so it "
            "also depends on the groups' sizes, and it ignores inequality within each group. "
            "Comparing the Gini of market income (before taxes and cash transfer) with that of "
            "disposable income shows how much taxes and transfers reduce inequality. "
            "Optimizers' disposable income includes what they save, so the consumption ratio "
            "is often a better guide to living standards. Both types face the same wage, so "
            "the hours gap comes from differences in wealth and taxes: cash transfer and a "
            "lower lump-sum tax make hand-to-mouth households work less, while the income tax, "
            "which only optimizers pay, and their capital income make optimizers work less. A "
            "positive gap means optimizers work more.",
            "두 가계 유형 간 불평등을 재는 두 가지 방법이며, 값이 클수록 불평등이 큽니다. 비율은 평균적인 "
            "최적화 가계와 평균적인 유동성 제약 가계를 비교합니다(2는 두 배라는 뜻). 지니계수는 0(평등)에서 "
            "1까지이며, 두 집단의 경우 λ(1−λ)·|yᴼ − yᴴ| / (평균 소득)과 같으므로 집단의 크기에도 달려 "
            "있고 집단 내부의 불평등은 무시합니다. 시장소득(세전, 현금이전 제외)의 지니계수와 가처분소득의 "
            "지니계수를 비교하면 조세와 이전이 불평등을 얼마나 줄이는지 알 수 있습니다. 최적화 가계의 "
            "가처분소득에는 저축하는 부분이 포함되므로 소비 비율이 생활 수준을 더 잘 보여 주는 경우가 "
            "많습니다. 두 유형은 같은 임금을 받으므로 노동시간 격차는 부와 조세의 차이에서 옵니다: "
            "현금이전과 정액세 인하는 유동성 제약 가계를 덜 일하게 하고, 최적화 가계만 내는 소득세와 "
            "이들의 자본소득은 최적화 가계를 덜 일하게 합니다. 격차가 양수이면 최적화 가계가 더 많이 "
            "일한다는 뜻입니다."))
        beta_w = 1.0 / (1.0 + r_v)
        yearly = period_welfare_gains(perf_bench, perf, theta_L_bench, phi_v)
        gains_acc = welfare_gains(perf_bench, perf, beta_w, theta_L_bench, phi_v)
        # Accumulated through year t: the discounted average of utility over years 0..t,
        # as a consumption-equivalent gain. It approaches the lifetime value gains_acc,
        # which is appended as the last element so the dashed line sits at it.
        disc = beta_w ** np.arange(100)
        acc = consumption_equivalent(
            perf_bench,
            {i: np.cumsum(disc * period_utility(perf["C" + i], perf["N" + i], perf["GC"], theta_L_bench,
                                                phi_v)[:100]) / np.cumsum(disc)
             for i in ("O", "H")},
            perf["lam"], theta_L_bench, phi_v)
        welfare_types = ((L("per optimizer", "최적화 가계 1인당"), "O", "#0d9488"),
                         (L("per hand-to-mouth household", "유동성 제약 가계 1인당"), "H", "#db2777"),
                         (L("per person, average", "전체 1인당 평균"), "all", "#2563eb"))
        s1b_tabs["Welfare"] = (
            [spec for label, k, color in welfare_types for spec in (
                (L(f"{label.capitalize()}: each year (A = 100)", f"{label}: 연도별 (A = 100)"),
                 100.0 + yearly[k], color, 100.0),
                (L(f"{label.capitalize()}: accumulated (A = 100)", f"{label}: 누적 (A = 100)"),
                 100.0 + np.append(acc[k], gains_acc[k]), color, 100.0))],
            L("Welfare as an index with the benchmark = 100, as in S1's table: 100 plus the % "
            "rise in the benchmark's consumption that would make a household exactly as happy, "
            "counting own consumption, in-kind transfer and leisure through utility "
            "ln(C + φGᶜ) + θ_L·ln(1 − N). **Each year** (left) values that year alone; its "
            "dashed line is the **new equilibrium** (S1's new-equilibrium value). **Accumulated** (right) values years 0 to the year on the axis "
            "together, discounted with β = 1/(1+r): the same gain every year that would add up "
            "to the same utility. Its dashed line is the whole move, years of adjustment "
            "included (S1's accumulated value): ",
            "S1의 표처럼 기준 경제 = 100인 후생지수입니다: 100에, 가계를 정확히 같은 만큼 행복하게 "
            "만드는 기준 경제 소비의 % 증가분을 더한 값이며, 자기 소비, 현물이전, 여가를 효용 "
            "ln(C + φGᶜ) + θ_L·ln(1 − N)으로 셉니다. **연도별**(왼쪽)은 그 해 하나만 평가하며, 파선은 "
            "**새 균형**(S1의 새 균형 값)입니다. **누적**(오른쪽)은 0년차부터 축의 연도까지를 "
            "β = 1/(1+r)로 할인해 함께 평가합니다: 같은 효용이 되도록 매년 똑같이 주어지는 이득입니다. "
            "파선은 조정 기간을 포함한 이동 전체(S1의 누적 값)입니다: ")
            + ", ".join(f"{100 + gains_acc[k]:.2f} {label}" for label, k, _ in welfare_types)
            + L(". Both the benchmark and the policy are valued with the current φ (item D).",
                ". 기준 경제와 정책 모두 현재의 φ(항목 D)로 평가합니다."))
    for tab, (tab_name, (series, caption)) in zip(st.tabs([tr(t) for t in s1b_tabs]), s1b_tabs.items()):
        with tab:
            st.plotly_chart(level_panels(series, yrs), use_container_width=True, key=f"s1b_{tab_name}")
            st.caption(caption)
    if not show_types:
        st.caption(L("The household-type, Household's Income, Inequality and Welfare tabs appear only when both the "
                   "benchmark and the current settings have hand-to-mouth households (λ>0 in item E).", "가계 유형, 가계소득, 불평등, 후생 탭은 기준 경제와 현재 설정 모두에 유동성 제약 가계가 "
                     "있을 때(항목 E에서 λ>0)만 나타납니다."))

# --------------------------------------------------------------------------
# S3. Multiplier effect of government spending in (A) the benchmark and (B) the
# current settings: in each, G/Y changes by item C1 and every other setting stays.
# (B) reuses ss_old/ss_new/path from the ΔG/Y experiment above.
# --------------------------------------------------------------------------

st.subheader(L("S3. Multiplier Effect of Government Spending", "S3. 정부지출의 승수효과"))
change_word = "raising" if dG_pct > 0 else "cutting"
duration_text = "permanently" if permanent else f"for {duration_years} year(s) (item C2)"
st.write(L(f"Simulates **{change_word} G/Y by {abs(dG_pct):.1f} percentage points (item C1), "
         f"{duration_text}**, split {dX_pct[0]:+.2f}, {dX_pct[1]:+.2f} and {dX_pct[2]:+.2f} "
         "percentage points across public investment, in-kind transfer and cash transfer "
         "(item C3), in both of S1's economies, holding everything else fixed: in "
         f"**(A) the benchmark** G/Y goes from {BENCH_s_G_pct:.1f}% to "
         f"{BENCH_s_G_pct + dG_pct:.1f}%, and in **(B) the current settings** from "
         f"{s_G_new_pct:.1f}% to {s_G_new_pct + dG_pct:.1f}%. For each of S1's variables X, "
         r"the table gives the **multiplier** $\Delta X/\Delta G$, the change in X per dollar "
         "of the change in government spending, in each economy and the difference: "
         "**long-run** (the new steady state vs the starting one) and **on impact** (year 0, "
         "when the change starts and capital has not moved yet). The difference shows how the "
         "sidebar's settings change the effect of spending. For a cut, ΔG is negative, so a "
         "positive multiplier means X falls with the cut. A small change (about 1 point) "
         "measures the effect of a marginal dollar at each economy's current size of "
         "government; a larger one gives the average effect over the whole change. Variables "
         "keep S1's numbers and units, so rates, hours and other percentages change in "
         "percentage points per unit of G.",
         f"S1의 두 경제 모두에서 다른 모든 것을 고정한 채 **G/Y를 {abs(dG_pct):.1f}%p "
         f"{'올리는' if dG_pct > 0 else '낮추는'} 경우(항목 C1), "
         f"{'영구적으로' if permanent else f'{duration_years}년 동안(항목 C2)'}**를 시뮬레이션하며, "
         f"변화는 공공투자, 현물이전, 현금이전에 {dX_pct[0]:+.2f}, {dX_pct[1]:+.2f}, {dX_pct[2]:+.2f}%p로 "
         f"나뉩니다(항목 C3). **(A) 기준 경제**에서는 G/Y가 {BENCH_s_G_pct:.1f}%에서 "
         f"{BENCH_s_G_pct + dG_pct:.1f}%로, **(B) 현재 설정**에서는 {s_G_new_pct:.1f}%에서 "
         f"{s_G_new_pct + dG_pct:.1f}%로 바뀝니다. 표는 S1의 각 변수 X에 대해 **승수** "
         r"$\Delta X/\Delta G$, 즉 정부지출 변화 1원당 X의 변화를 각 경제와 그 차이에 대해 보여 줍니다: "
         "**장기**(새 정상상태 대 출발 정상상태)와 **충격 시점**(변화가 시작되고 자본이 아직 움직이지 "
         "않은 0년차). 차이는 사이드바의 설정이 지출의 효과를 어떻게 바꾸는지 보여 줍니다. 삭감이면 "
         "ΔG가 음수이므로, 양의 승수는 삭감과 함께 X가 줄어든다는 뜻입니다. 작은 변화(약 1%p)는 각 "
         "경제의 현재 정부 규모에서 한계적인 1원의 효과를, 큰 변화는 변화 전체에 걸친 평균 효과를 "
         "측정합니다. 변수는 S1의 번호와 단위를 그대로 쓰므로, 비율, 노동시간 등 %로 된 변수는 G 한 "
         "단위당 %p로 변합니다."))
if dG_pct == 0:
    st.info(L("Item C1 is 0, so G/Y does not change and there is nothing to divide by, so no "
            "multipliers are shown. Set C1 above or below 0 (and click ▶ Run) to compute them.", "항목 C1이 0이어서 G/Y가 변하지 않으므로 나눌 값이 없어 승수를 표시하지 않습니다. "
              "승수를 계산하려면 C1을 0보다 크거나 작게 설정하고 ▶ 실행을 누르세요."))


def spending_experiment(r, A, theta_G, s_G, f_IG, f_GC, f_GT, tax_mix, phi, lam):
    f_new = changed_composition(s_G, f_IG, f_GC, f_GT)
    """S3's ΔG/Y experiment in one economy: G/Y from s_G changed by item C1. Returns
    (ss_old, ss_new, path); path is None when the saddle path cannot be solved."""
    kw = dict(r=r, A=A, theta_G=theta_G, f_IG=f_IG, f_GT=f_GT, f_GC=f_GC, phi=phi, lam=lam)
    try:
        e = run_experiment(theta_N=theta_N_v, delta=delta_v, s_G_old=s_G, s_G_new=s_G + dG_pct / 100.0,
                           N_target=N_target_v, financing=tax_mix, permanent=permanent,
                           duration_years=duration_years, T_sim=200, theta_L=theta_L_bench,
                           f_new=f_new, **kw)
        return e.ss_old, e.ss_new, e.path
    except RuntimeError:  # the saddle path only: the steady states are still fine
        return tuple(steady_state_for_policy(theta_N_v, delta_v, r, A, theta_G, sg, f[0], f[2],
                                             theta_L_bench, tax_mix, f_GC=f[1], phi=phi, lam=lam)
                     for sg, f in ((s_G, (f_IG, f_GC, f_GT)), (s_G + dG_pct / 100.0, f_new))) + (None,)


def year0_economy(ss0, ss1, pth):
    """The economy in year 0 of a ΔG/Y path, with S1's fields: capital and G from
    the path's state, everything else from that year's static equations, solved exactly."""
    base = ss1 if permanent else ss0  # the steady state the path is built around
    out = household_outcomes(base, pth.state[:, :1])
    k, kg = pth.state[0, 0], pth.state[5, 0]
    lam = base.lam
    CO, CH = out["CO"][0], out["CH"][0]
    eco = SimpleNamespace(
        Y=out["Y"][0], C=(1 - lam) * CO + (lam * CH if lam > 0 else 0.0),
        I=ss0.I * np.exp(pth.I[0] / 100.0),  # pth.I is a % deviation from ss0
        K=base.K * np.exp(k), KG=base.KG * np.exp(kg), r=ss0.r + pth.r_bp[0] / 1e4,
        theta_K=base.theta_K, N=out["N"][0], w=out["w"][0],
        G=out["G"][0], IG=out["IG"][0], GC=out["GC"][0], GT=out["GT"][0],
        tau_y=out["tau_y"][0], tau_c=out["tau_c"][0], T=out["T"][0], lam=lam,
        CO=CO, NO=out["NO"][0], CH=CH, NH=out["NH"][0])
    return eco, out


def multipliers(ss0, ss1, pth, show):
    """S1-style rows and their long-run and impact ΔX/ΔG for one economy."""
    dG = ss1.G - ss0.G
    rows0 = equilibrium_rows(ss0, show, inequality=False)
    rows1 = equilibrium_rows(ss1, show, inequality=False)
    if pth is not None:
        eco0, out0 = year0_economy(ss0, ss1, pth)
        rows_imp = equilibrium_rows(eco0, show, out0, inequality=False)
    else:
        rows_imp = [(c, v, float("nan")) for c, v, _ in rows0]

    def per_dollar(x0, x):
        return (x - x0) / dG if abs(dG) > 1e-12 else float("nan")

    return (rows0, [per_dollar(x0, x1) for (_, _, x0), (_, _, x1) in zip(rows0, rows1)],
            [per_dollar(x0, x1) for (_, _, x0), (_, _, x1) in zip(rows0, rows_imp)])


# Household-type rows need hand-to-mouth households in both economies, as in S1.
show_types_s3 = BENCH_lam > 0 and lam_v > 0
try:
    exp_A = spending_experiment(BENCH_r_pct / 100.0, A_bench, BENCH_theta_G, BENCH_s_G, BENCH_f_IG,
                                BENCH_f_GC, BENCH_f_GT, BENCH_tax_mix, BENCH_phi, BENCH_lam)
except Exception as exc:  # noqa: BLE001 -- the benchmark's own steady state is infeasible
    exp_A = None
    st.error(L("Could not compute the benchmark's multipliers: ", "기준 경제의 승수를 계산할 수 없습니다: ") + explain_failure(str(exc)))
rows_s3, lr_B, imp_B = multipliers(ss_old, ss_new, path, show_types_s3)
if exp_A is not None:
    _, lr_A, imp_A = multipliers(*exp_A, show_types_s3)
else:
    lr_A = imp_A = [float("nan")] * len(rows_s3)
missing = [name for name, pth in (("(A)", exp_A[2] if exp_A else None), ("(B)", path)) if pth is None]
if missing:
    st.info(L(f"Impact multipliers are unavailable for {' and '.join(missing)} at these settings "
              "(the transition path cannot be computed there; see the explanation at the top "
              "of the page) -- only long-run multipliers are shown there.",
              f"이 설정에서는 {', '.join(missing)}의 충격 승수를 구할 수 없습니다(그곳의 이행 경로를 "
              "계산할 수 없음, 페이지 맨 위의 설명 참조). 그곳에는 장기 승수만 표시합니다."))

# Long-run and year-0 (impact) multipliers in (A) and (B), and their differences.
mult_cols = {
    "(A)'s LR": lr_A, "(B)'s LR": lr_B, "(B)-(A) in LR ME": [d - c for c, d in zip(lr_A, lr_B)],
    "(A)'s Year0": imp_A, "(B)'s Year0": imp_B, "(B)-(A) in Year0 ME": [f - e for e, f in zip(imp_A, imp_B)],
}
MULT_COL_KO = {"(A)'s LR": "(A) 장기", "(B)'s LR": "(B) 장기",
               "(B)-(A) in LR ME": "장기 승수 차이 (B)-(A)", "(A)'s Year0": "(A) 0년차",
               "(B)'s Year0": "(B) 0년차", "(B)-(A) in Year0 ME": "0년차 승수 차이 (B)-(A)"}


def mult_col_name(col):
    """A multiplier column's name in the current language."""
    return L(col, MULT_COL_KO[col])


mult_table = pd.DataFrame({"Category": [cat for cat, _, _ in rows_s3], "Variable": numbered(rows_s3),
                           **mult_cols})

if dG_pct != 0:
    st.markdown(L(
        "Columns: **(A)'s LR** long-run multiplier in (A) the benchmark · **(B)'s LR** "
        "long-run multiplier in (B) the current settings · **(B)-(A) in LR ME** their "
        "difference · **(A)'s Year0** impact (year-0) multiplier in (A) · **(B)'s Year0** "
        "impact multiplier in (B) · **(B)-(A) in Year0 ME** their difference. Every "
        "multiplier (ME, multiplier effect) is ΔX/ΔG.",
        "열: **(A) 장기** (A) 기준 경제의 장기 승수 · **(B) 장기** (B) 현재 설정의 장기 승수 · "
        "**장기 승수 차이 (B)-(A)** 그 차이 · **(A) 0년차** (A)의 충격(0년차) 승수 · **(B) 0년차** "
        "(B)의 충격 승수 · **0년차 승수 차이 (B)-(A)** 그 차이. 모든 승수는 ΔX/ΔG입니다."))
    mult_show = mult_table.assign(Category=mult_table["Category"].map(tr),
                                  Variable=mult_table["Variable"].map(tr))
    mult_show = mult_show.rename(columns={"Category": L("Category", "구분"),
                                          "Variable": L("Variable", "변수"),
                                          **{c: mult_col_name(c) for c in mult_cols}})
    st.dataframe(
        mult_show,
        hide_index=True,
        use_container_width=True,
        column_config={mult_col_name(col): st.column_config.NumberColumn(format="%+.4f")
                       for col in mult_cols},
    )
if not permanent:
    st.info(
        L("**The change is temporary (item C2).** The long-run columns compare two "
        "steady states, so they show what a *permanent* change would do. With a temporary "
        f"change G/Y returns after {duration_years} year(s) and each economy ends back "
        "where it started, so its actual long-run change is zero. Only the impact columns "
        "reflect C2.", f"**변화는 일시적입니다(항목 C2).** 장기 열은 두 정상상태를 비교하므로 *영구적* 변화의 "
          f"효과를 보여 줍니다. 일시적 변화에서는 {duration_years}년 뒤 G/Y가 돌아가고 각 경제가 출발한 "
          "곳으로 되돌아오므로, 실제 장기 변화는 0입니다. 충격 열만 C2를 반영합니다.")
    )
if dG_pct != 0:
    st.write(L(f"**Output multiplier ΔY/ΔG:** long-run {lr_A[0]:+.2f} in (A) and {lr_B[0]:+.2f} in "
             f"(B); on impact {imp_A[0]:+.2f} in (A) and {imp_B[0]:+.2f} in (B).", f"**산출 승수 ΔY/ΔG:** 장기 (A) {lr_A[0]:+.2f}, (B) {lr_B[0]:+.2f}; "
               f"충격 시점 (A) {imp_A[0]:+.2f}, (B) {imp_B[0]:+.2f}."))

# One group of bars for every row of the table above, in the same order. Rows in %
# (percentage points per unit of G) get their own chart, since on one axis their
# much larger numbers would flatten the other bars.
is_pp = mult_table["Variable"].str.contains("%")
for rows, title, height in () if dG_pct == 0 else (
        (mult_table[~is_pp], L("Multipliers ΔX/ΔG: change in each variable per dollar of change in government spending", "승수 ΔX/ΔG: 정부지출 변화 1원당 각 변수의 변화"), 560),
        (mult_table[is_pp], L("Rates and hours: percentage-point change per dollar of change in government spending", "비율과 노동시간: 정부지출 변화 1원당 %p 변화"), 480)):
    fig_mult = go.Figure()
    for name, col, color in (("(A)'s LR", "(A)'s LR", "#93c5fd"),
                             ("(B)'s LR", "(B)'s LR", "#2563eb"),
                             ("(A)'s Year0", "(A)'s Year0", "#fcd34d"),
                             ("(B)'s Year0", "(B)'s Year0", "#d97706")):
        fig_mult.add_trace(go.Bar(name=mult_col_name(name), x=rows["Variable"].str.strip().map(tr),
                                  y=rows[col], marker_color=color))
    fig_mult.add_hline(y=0, line_dash="dot", line_color="gray")
    fig_mult.update_layout(barmode="group", title=title,
                            yaxis_title="ΔX / ΔG", height=height, margin=dict(t=50, b=20))
    st.plotly_chart(fig_mult, use_container_width=True)

st.caption(L(
    "A multiplier above +1.00 for Output means a marginal dollar of government "
    "spending raises long-run output by more than a dollar. This can happen when "
    "public investment directly raises productivity (θ_G>0) and labor supply rises from "
    "the negative wealth effect of higher taxes (above all the lump-sum tax). Below 0, the "
    "higher income- and consumption-tax rates that pay for the spending depress work "
    "effort and capital formation by more than the spending's direct resource cost. Capital is fixed on impact, "
    "so its impact multiplier is zero, while investment's can be large: capital starts "
    "moving toward its new steady state (the accelerator), and in the long run investment "
    "only needs to sustain the new capital stock. Group totals of the two household types "
    "add up to the aggregate rows, e.g. (1−λ)·ΔCᴼ + λ·ΔCᴴ = ΔC. Inequality and welfare, "
    "which have no natural per-dollar reading, are left out. For a cut in spending, "
    "read the same numbers the other way: a multiplier of +0.80 means each dollar cut "
    "lowers X by 0.80.",
    "산출의 승수가 +1.00보다 크면 한계적인 정부지출 1원이 장기 산출을 1원보다 많이 늘린다는 "
    "뜻입니다. 이는 공공투자가 생산성을 직접 높이고(θ_G>0) 더 높은 조세(무엇보다 정액세)의 음의 "
    "부(富)효과로 노동공급이 늘 때 일어날 수 있습니다. 0보다 작으면, 지출을 충당하는 더 높은 "
    "소득세율과 소비세율이 지출의 직접적 자원 비용보다 더 크게 근로 의욕과 자본 형성을 위축시킨 "
    "것입니다. 자본은 충격 시점에 고정되어 있어 충격 승수가 0인 반면, 투자의 충격 승수는 클 수 "
    "있습니다: 자본이 새 정상상태를 향해 움직이기 시작하고(가속도 원리), 장기에는 투자가 새 "
    "자본스톡을 유지하기만 하면 되기 때문입니다. 두 가계 유형의 집단 합계를 더하면 총량 행이 "
    "됩니다(예: (1−λ)·ΔCᴼ + λ·ΔCᴴ = ΔC). 1원당 해석이 자연스럽지 않은 불평등과 후생은 "
    "제외합니다. 지출 삭감이면 같은 숫자를 반대로 읽으세요: 승수 +0.80은 1원을 삭감할 때마다 X가 "
    "0.80 줄어든다는 뜻입니다."
))

# --------------------------------------------------------------------------
# Footer / methodology note
# --------------------------------------------------------------------------

METHOD_KO = """
- **정상상태 / 균형**은 정확하게 풉니다(닫힌 형태이며, θ_G>0이면 공공자본 Kᴳ=Iᴳ/δ가 Y에
  의존하므로 작은 고정점 반복을 더함). 수치적 근 찾기가 실패하는 일이 없습니다.
- **이행 동학**은 정상상태 주변의 표준적인 로그선형화를 축약형 이행 행렬의 고유값 분해로
  풉니다(King-Plosser-Rebelo / Blanchard-Kahn 방법). 공공자본의 운동법칙은 민간자본/소비의
  안장 경로와 분리되므로(외생적인 지출 경로를 바로 따름) 고유값 분해를 3변수로 일반화할
  필요가 없습니다.
- **조세 구성(항목 B)**: 세 가지 조세가 함께 매년 정부지출 총액 G와 같은 세수를 거두며, 각각
  그 고정된 비중을 맡습니다(기본 기준 경제: 정액세 50%, 소득세 20%, 소비세 30%). 그렇게 되도록
  세율이 해마다 조정됩니다. 정액세는 왜곡이 없는 진정한 인두세입니다. 최적화 가계만 내는
  소득세는 노동-여가 선택과 저축(오일러) 선택 모두에 (1-τʸ)의 쐐기를 박습니다. 소비세는
  노동-여가 선택에만 1/(1+τᶜ)의 쐐기를 박습니다: 한 시간 노동으로 살 수 있는 것을 줄이지만,
  시간에 걸쳐 일정한 세율은 저축을 왜곡하지 않습니다. 쐐기는 순세수가 아니라 *한계*에
  작용하므로, 조세 구성만 바꿔도 정상상태 전체가 달라집니다.
- **지출 구성(항목 A2)**: 정부지출 총액 G/Y는 공공투자 Iᴳ(Kᴳ로 축적되며 θ_G>0이면 생산성을
  높임; Kᴳ는 기준 경제 공공자본의 약 절반인 고정된 기준값 K̄ᴳ에 대한 (Kᴳ/K̄ᴳ)^θG로 생산에
  들어가므로 θ_G가 높을수록 산출이 늘고, θ_G>0이면 Iᴳ의 비중이 양수여야 함), 현물이전
  Gᶜ(정부소비, 가계가 C+φ·Gᶜ로 평가), 현금이전 Gᵀ(가계에 지급되는 이전)로 나뉩니다. 세 비중은
  %로 입력하며, 합이 100%가 아니면 비례적으로 재조정됩니다. Iᴳ와 Gᶜ는 산출을
  사용하고(Y=C+I+Iᴳ+Gᶜ), Gᵀ는 소득을 가계로 옮길 뿐입니다. φ=0이면 Gᶜ는 순수한 낭비이고,
  φ=1이면 민간소비를 일대일로 구축합니다.
- **가계 유형(항목 E)**: 가계 중 λ의 비중은 유동성 제약 근로 가계(자본 없음, 저축 없음, 소득세
  없음, 현금이전 Gᵀ 전부 수령)이고, 나머지는 최적화 가계(자본 소유, 소득세 납부, 현금이전
  없음)입니다. 모두가 같은 1인당 정액세와 소비세를 냅니다. 두 유형 모두 Gᶜ의 혜택을 받습니다.
  이행 경로는 정상상태 주변에서 *수치적으로* 선형화합니다. 부록 A.3-A.4를 참조하세요.
- **S1(기존 균형과 새 균형의 비교)**은 기준 시나리오(기본값은 앱의 시나리오이며 "⚙ 기준 경제"로
  바꿀 수 있음: 세수 정액세 50%, 소득세 20%, 소비세 30%; θ_G=0.10, r=6.5%, G/Y=20%를 공공투자,
  현물이전, 현금이전에 20/50/30으로 나눔, φ=0.10, λ=0.3; θ_N=0.58, δ=10%, 목표 노동시간 20%)를
  사이드바의 *현재* 설정과 비교합니다. 현재 설정의 G/Y = A1 + C1(항목 C2가 변화를 일시적으로
  하면 장기에는 A1로 복귀)이므로, 모든 설정(조세 구성, 지출 구성, φ, θ_G, G/Y, 가계 유형)이
  그 차이로 나타납니다. 조세 구성만 바꿔도 마찬가지인데, 소득세와 소비세의 쐐기가 순세수와
  무관하게 가계의 선택을 왜곡하기 때문입니다.
- **S2(기존 균형에서 새 균형으로의 이행)**는 경제가 기준 경제의 자본스톡에서 출발하고 현재
  체제가 영구적으로 도입된다고 상정합니다.
- **소득, 불평등, 후생**은 S1에서는 두 정상상태에 대해, S2의 가계소득, 불평등, 후생 탭에서는
  해마다 나타납니다: 가계 유형별 노동, 자본, 시장, 가처분소득; 소득과 소비의 비율, 노동시간
  격차, 시장소득과 가처분소득의 두 집단 지니계수; 그리고 새 균형과 기존 균형에서 새 균형으로의
  이동 동안 누적된 값으로 나눈 후생지수(기준 경제 = 100; S2에서는 연도별과 해마다의 누적).
  경로 위에서 이 값들은 경로의 자본과 최적화 가계 소비에서 각 연도의 정태 방정식을 정확히 풀어
  구합니다. 후생은 두 시나리오 모두 현재의 φ를 쓰고 β = 1/(1+r)로 할인합니다. 누적 값은
  0년차부터 49년차까지(50년) 합산하고, 그 이후 매년은 마지막 해의 값으로 셉니다.
- **S3(정부지출의 승수효과)**는 (A) 기준 경제와 (B) G/Y = A1인 현재 설정에서, 다른 모든 설정은
  그대로 둔 채 G/Y를 항목 C1만큼(증가 또는 삭감, 항목 C2에 따라 영구적 또는 일시적) 바꿉니다.
  불평등과 후생을 제외한 S1의 각 변수 X에 대해 승수 ΔX/ΔG, 즉 정부지출 변화 1원당 X의 변화를
  장기(두 정상상태로부터)와 충격 시점(이행 경로의 0년차, 그 정태 방정식을 정확히 풂)에 대해
  보고합니다: (A) 장기와 0년차, (B) 장기와 0년차, 그리고 장기 승수 차이 (B)-(A)와 0년차 승수
  차이 (B)-(A).
"""

st.divider()
with st.expander(L("ℹ️ Methodology notes", "ℹ️ 방법론 노트")):
    st.markdown(L(
        """
- **Steady state / equilibrium** is solved exactly (closed form, plus a small
  fixed-point iteration when θ_G>0 since public capital Kᴳ=Iᴳ/δ depends on Y) -- no
  numerical root-finding failure modes.
- **Transition dynamics** are the standard log-linearization around a steady state,
  solved via eigen-decomposition of the reduced-form transition matrix
  (King-Plosser-Rebelo / Blanchard-Kahn method); public capital's own law of motion
  decouples from the private-capital/consumption saddle path (it follows the exogenous
  spending path directly) so no 3-variable generalization of the eigen-decomposition is
  needed.
- **Tax mix (item B)**: three taxes together raise revenue equal to total government
  spending G every year, each a fixed share of it (the default benchmark: 50% lump-sum,
  20% income tax, 30% consumption tax); their rates adjust year by year so that they do.
  The lump-sum tax is a true non-distorting poll tax. The income tax, paid by optimizers
  only, puts a (1-τʸ) wedge on both the labor-leisure and the saving (Euler) margin. The
  consumption tax puts a
  1/(1+τᶜ) wedge on the labor-leisure margin only: it lowers what an hour of work
  buys, while a rate that stays constant over time leaves saving undistorted. Because
  the wedges sit on the *margin*, not on net revenue, changing the tax mix alone
  reshapes the whole steady state.
- **Composition (item A2)**: total government spending G/Y is split into public
  investment Iᴳ (accumulates into Kᴳ, productivity-enhancing if θ_G>0; Kᴳ enters
  production as (Kᴳ/K̄ᴳ)^θG relative to a fixed reference K̄ᴳ of about half the
  benchmark's public capital, so a higher θ_G raises output, and θ_G>0 needs a
  positive Iᴳ share), in-kind
  transfer Gᶜ (government consumption, valued by households through C+φ·Gᶜ), and cash
  transfer Gᵀ (transfers paid to households). The three shares are typed in as
  percentages; if they don't add up to 100% they are rescaled proportionally. Iᴳ and
  Gᶜ use up output (Y=C+I+Iᴳ+Gᶜ); Gᵀ only moves income to households. With φ=0, Gᶜ
  is a pure drain; with φ=1 it crowds out private consumption one-for-one.
- **Household types (item E)**: a share λ of households are hand-to-mouth working
  families (no capital, no saving, no income tax, all of the cash transfer Gᵀ); the
  rest are optimizers (own the capital, pay the income tax, no cash transfer).
  Everyone pays the same per-person lump-sum tax and the consumption tax. Both types
  benefit from Gᶜ.
  Transition paths are linearized *numerically* around the steady state. See Appendix
  A.3-A.4.
- **S1 (Comparison between Old and New Equilibrium)** compares a benchmark scenario (by default the app's, which "Set benchmark
  economy" can replace: tax revenue 50% lump-sum, 20% income tax, 30% consumption tax; θ_G=0.10, r=6.5%, G/Y=20% split
  20/50/30 into public investment,
  in-kind transfer and cash transfer, φ=0.10, λ=0.3; θ_N=0.58, δ=10% and 20% target
  hours) against whatever the sidebar is *currently*
  set to, with G/Y = A1 + C1 (back at A1 in the long run if item C2 makes the change
  temporary), so every control (tax mix, composition, φ, θ_G, G/Y, household types)
  shows up as a difference there -- including the tax mix alone, since the income-
  and consumption-tax wedges distort households' margins independent of net revenue.
- **S2 (Transition from Old to New Equilibrium)** imagines the economy starting at the benchmark's capital stocks with the
  current regime put permanently in place.
- **Incomes, inequality and welfare** appear in S1 for the two steady states and in
  S2's Household's Income, Inequality and Welfare tabs year by year: labor, capital,
  market and disposable income by household type; income and consumption ratios, the
  hours gap and two-group Ginis of market and disposable income; and welfare indexes (benchmark = 100) split into the new
  equilibrium and the value accumulated over the move from the old to the new
  equilibrium (in S2, each year and accumulated year by year). Along the path these
  come from solving each year's static equations exactly at the path's capital and
  optimizers' consumption. Welfare uses the current φ for both scenarios and
  discounts with β = 1/(1+r); the accumulated value adds up years 0 to
  49 (50 years) and counts the last one for every year after that.
- **S3 (Multiplier Effect of Government Spending)** changes G/Y by the amount in
  item C1 (a rise or a cut, permanent or temporary per item C2) in (A) the benchmark
  and in (B) the current settings at G/Y = A1,
  while every other setting stays as it is. For each of S1's variables X except
  inequality and welfare, it reports the multiplier ΔX/ΔG -- the change in X per dollar
  of the change in government spending -- long-run (from the two steady states) and on
  impact (year 0 of the transition path, whose static equations are solved exactly):
  (A)'s LR and Year0, (B)'s LR and Year0, and the differences (B)-(A) in LR ME and
  (B)-(A) in Year0 ME.
        """, METHOD_KO))

# --------------------------------------------------------------------------
# Appendix: opens in its own browser window (?view=appendix, see appendix.py),
# so students can keep it beside the main page
# --------------------------------------------------------------------------

st.divider()
APPENDIX_QUERY = "?view=appendix" + ("&lang=ko" if lang() == "ko" else "")
components.html(
    """
<button id="open" style="width:100%; padding:14px; font-size:22px; font-weight:600;
  font-family:'Source Sans Pro',sans-serif; color:#fff; background:#1f6feb;
  border:none; border-radius:8px; cursor:pointer;">
  📖 __LABEL__ &nbsp;↗
</button>
<script>
document.getElementById("open").onclick = () => {
  let url = "__QUERY__";
  try {
    const u = new URL(window.parent.location.href);
    u.search = "__QUERY__"; u.hash = "";
    url = u.href;
  } catch (e) {}
  window.open(url, "bk_appendix", "popup,width=900,height=1000");
};
</script>
""".replace("__LABEL__", L("Appendix: The model, agent by agent", "부록: 경제주체별로 살펴보는 모형"))
     .replace("__QUERY__", APPENDIX_QUERY),
    height=72,
)
st.caption(L(f"Opens in a separate window you can place beside this page. If nothing opens, "
             f"allow pop-ups for this site, or use [this link]({APPENDIX_QUERY}).",
             f"이 페이지 옆에 둘 수 있는 별도 창으로 열립니다. 아무것도 열리지 않으면 이 사이트의 팝업을 "
             f"허용하거나 [이 링크]({APPENDIX_QUERY})를 사용하세요."))

st.divider()
_emblem_path = Path(__file__).parent / "kgu_emblem.png"
if _emblem_path.exists():
    _, _emblem_col, _ = st.columns([1, 1, 1])
    with _emblem_col:
        st.image(str(_emblem_path), use_container_width=True)
