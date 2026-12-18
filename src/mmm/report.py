"""Excel workbook and PowerPoint summary of the marketing mix model."""
from __future__ import annotations

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

from . import config

NAVY_HEX = "1F3A5F"


def coefficient_table(fit) -> pd.DataFrame:
    o = fit.ols
    return pd.DataFrame({"term": o.params.index, "coef": o.params.values, "std_err_hac": o.bse.values,
                         "t": o.tvalues.values, "p_value": o.pvalues.values})


def build_excel(r: dict, path=None) -> str:
    path = path or config.EXCEL_DIR / "mmm_results.xlsx"
    path.parent.mkdir(parents=True, exist_ok=True)
    m_full, m_hold = r["fit"].metrics, r["holdout_fit"].metrics
    summary = pd.DataFrame([
        ("Weeks of data", len(r["df"]), ""),
        ("R-squared (full fit)", m_full["r2_train"], "in-sample"),
        ("MAPE (full fit)", m_full["mape_train"], "mean absolute % error"),
        ("Durbin-Watson (full fit)", m_full["durbin_watson"], "about 2 means no residual autocorrelation"),
        ("Holdout weeks", m_hold["n_test_weeks"], "last 26 weeks, model fitted on first 130"),
        ("Holdout MAPE", m_hold["mape_test"], "out-of-sample"),
        ("Holdout R-squared", m_hold["r2_test"], "out-of-sample"),
        ("Gross margin assumption", config.GROSS_MARGIN, "converts sales uplift into margin"),
        ("Media + promotion share of sales", r["uplift_share"], "full period"),
    ], columns=["metric", "value", "note"])
    sheets = {
        "Model Summary": summary,
        "Coefficients": coefficient_table(r["fit"]),
        "Parameter Recovery": r["recovery"],
        "Recovery Study (5 seeds)": r["study_summary"] if r["study_summary"] is not None else pd.DataFrame(),
        "Channel ROI": r["roi"],
        "Budget Scenarios": r["scenarios"],
        "Scenario Spend Mix": r["spend_mix"],
        "Efficient Frontier": r["frontier"],
        "Response Curves": r["curves"],
        "Weekly Decomposition": pd.concat([r["df"][["week", "sales"]], r["fit"].contributions()], axis=1),
        "Input Data": r["df"][["week", "sales", "cny", "xmas"] + [f"spend_{c}" for c in config.CHANNELS]],
    }
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, d in sheets.items():
            d.to_excel(xw, sheet_name=name, index=False)
    wb = load_workbook(path)
    for name, d in sheets.items():
        ws = wb[name]
        for j, col in enumerate(d.columns, start=1):
            c = ws.cell(row=1, column=j)
            c.fill, c.font = PatternFill("solid", fgColor=NAVY_HEX), Font(bold=True, color="FFFFFF")
            ws.column_dimensions[get_column_letter(j)].width = min(max(12, len(str(col)) + 2), 34)
            low = str(col).lower()
            fmt = None
            if any(w in low for w in ("roi", "decay", "shape", "r2", "coef", "std_err", "t", "p_value")):
                fmt = "0.000"
            if any(w in low for w in ("error", "share", "change", "mape")):
                fmt = "0.0%"
            if any(w in low for w in ("spend", "sales", "budget", "margin", "contribution", "baseline", "profit",
                                      "half_sat", "beta")) and "share" not in low and "change" not in low:
                fmt = "#,##0.0"
            if fmt:
                for rr in range(2, len(d) + 2):
                    ws.cell(row=rr, column=j).number_format = fmt
        ws.freeze_panes = "B2"
    ws = wb["Model Summary"]
    ws.column_dimensions["A"].width, ws.column_dimensions["C"].width = 36, 50
    for rr, name in enumerate(summary.metric, start=2):
        ws.cell(row=rr, column=2).number_format = "0.0%" if any(
            w in name for w in ("MAPE", "share", "margin")) else ("0.000" if "R-sq" in name or "Durbin" in name else "0")
    wb.save(path)
    return str(path)


# ---------------------------------------------------------------- deck
NAVY = RGBColor(0x1F, 0x3A, 0x5F)
DARK = RGBColor(0x19, 0x19, 0x19)
GREY = RGBColor(0x66, 0x66, 0x66)
LIGHT = RGBColor(0xF3, 0xF5, 0xF8)
ACCENT = RGBColor(0xF2, 0xA6, 0x00)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def _tb(s, x, y, w, h, paras, size=14, color=DARK, bold=False, align=PP_ALIGN.LEFT):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, p in enumerate(paras if isinstance(paras, list) else [paras]):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        head, sep, rest = p.partition("::")
        run = para.add_run()
        run.text = head + (":" if sep else "")
        run.font.size, run.font.color.rgb, run.font.bold = Pt(size), color, bold or bool(sep)
        if sep:
            r2 = para.add_run()
            r2.text = " " + rest.strip()
            r2.font.size, r2.font.color.rgb = Pt(size), color
        para.space_after = Pt(9)
    return tb


def _rect(s, x, y, w, h, color):
    r = s.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    r.fill.solid()
    r.fill.fore_color.rgb = color
    r.line.fill.background()
    return r


def _table(s, df, x, y, w, h, size=11):
    t = s.shapes.add_table(df.shape[0] + 1, df.shape[1], Inches(x), Inches(y), Inches(w), Inches(h)).table
    for j, c in enumerate(df.columns):
        cell = t.cell(0, j)
        cell.text = str(c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        run = cell.text_frame.paragraphs[0].runs[0]
        run.font.size, run.font.bold, run.font.color.rgb = Pt(size), True, WHITE
    for i, (_, row) in enumerate(df.iterrows(), start=1):
        for j, v in enumerate(row):
            cell = t.cell(i, j)
            cell.text = str(v)
            cell.fill.solid()
            cell.fill.fore_color.rgb = LIGHT if i % 2 else WHITE
            cell.text_frame.paragraphs[0].runs[0].font.size = Pt(size)


def build_deck(r: dict, path=None) -> str:
    path = path or config.DECK_DIR / "mmm_budget_tradeoffs.pptx"
    path.parent.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    n = [0]

    def slide(title, sub=None):
        s = prs.slides.add_slide(blank)
        n[0] += 1
        _rect(s, 0, 0, 13.333, 0.12, NAVY)
        _tb(s, 0.6, 0.35, 12.2, 0.8, title, size=26, color=NAVY, bold=True)
        if sub:
            _tb(s, 0.6, 1.05, 12.2, 0.5, sub, size=14, color=GREY)
        _tb(s, 0.6, 7.0, 9, 0.3, "Simulated data with known true effects. Marketing mix model, weekly, 2023 to 2025.",
            size=9, color=GREY)
        _tb(s, 12.2, 7.0, 0.6, 0.3, str(n[0]), size=9, color=GREY, align=PP_ALIGN.RIGHT)
        return s

    def img(s, name, x, y, w):
        s.shapes.add_picture(str(config.CHART_DIR / name), Inches(x), Inches(y), width=Inches(w))

    roi, scen, mh, mf = r["roi"], r["scenarios"].set_index("scenario"), r["holdout_fit"].metrics, r["fit"].metrics
    best = roi.sort_values("roi", ascending=False).iloc[0]
    worst = roi.sort_values("roi").iloc[0]
    re30 = scen.loc["Reallocate, guardrails +/-30%"]
    wide = scen.loc["Reallocate, wide guardrails (0.25x to 2.5x)"]
    up20 = scen.loc["Budget +20%, optimised"]
    dn20 = scen.loc["Budget -20%, optimised"]
    cur = scen.loc["Current mix"]
    mix = r["spend_mix"].set_index("scenario")
    chg = (mix.loc["Reallocate, guardrails +/-30%"] / mix.loc["Current mix"] - 1)

    # 1 title
    s = prs.slides.add_slide(blank)
    n[0] += 1
    _rect(s, 0, 0, 13.333, 7.5, NAVY)
    _tb(s, 0.9, 2.2, 11.5, 1.2, "Promotion Effectiveness and Marketing Mix", size=40, color=WHITE, bold=True)
    _tb(s, 0.9, 3.3, 11.5, 0.9, "What drives sales, what each channel returns, and how to reallocate the budget",
        size=20, color=RGBColor(0xDD, 0xE6, 0xF0))
    _tb(s, 0.9, 5.6, 11.5, 0.9, ["Pustak Poudel", "Weekly data, 156 weeks, simulated with known true effects"],
        size=14, color=RGBColor(0xDD, 0xE6, 0xF0))

    # 2 summary
    s = slide("Summary for the commercial team")
    _tb(s, 0.6, 1.5, 12.2, 5.3, [
        f"Baseline carries the business::{1 - r['uplift_share']:.0%} of sales would happen without any media or "
        f"promotion; the four levers add {r['uplift_share']:.1%}.",
        f"{best.channel} returns the most::HKD {best.roi:.2f} of sales per HKD 1 (last 52 weeks). "
        f"{worst.channel} returns the least (HKD {worst.roi:.2f}).",
        f"Reallocating the same budget adds {re30.sales_change_vs_current:+.1%} uplift with +/-30% guardrails, "
        f"{wide.sales_change_vs_current:+.1%} with wider ones::the main move is {chg.idxmin()} {chg.min():+.0%}.",
        f"The trade-off::at a {config.GROSS_MARGIN:.0%} gross margin a channel needs ROI above "
        f"{1 / config.GROSS_MARGIN:.2f} to pay back in the short term. "
        + (f"On the model only {', '.join(roi[roi.roi > 1 / config.GROSS_MARGIN].channel)} clears it, and only just"
           if (roi.roi > 1 / config.GROSS_MARGIN).any() else "No channel clears it")
        + (f" (the model overstates its ROI: true value {roi.loc[roi.roi > 1 / config.GROSS_MARGIN, 'true_roi'].iloc[0]:.2f})"
           if (roi.roi > 1 / config.GROSS_MARGIN).any() and not (roi.true_roi > 1 / config.GROSS_MARGIN).any() else "")
        + ". Growing volume and maximising short-term profit point in different directions.",
        f"The model is trustworthy enough to act on::holdout MAPE {mh['mape_test']:.1%}, and it recovers the "
        "known true ROIs within about 8 to 15% on average across 5 simulated datasets.",
    ], size=15)

    # 3 approach
    s = slide("Approach", "Regression on transformed media, fitted to 156 weeks of sales")
    steps = [
        ("Adstock", "Carry-over: a_t = spend_t + decay x a_(t-1). TV keeps working for weeks after a flight; "
                    "price discounts mostly do not."),
        ("Saturation", "Hill curve: effect = beta x a^S / (a^S + K^S). Each extra dollar buys less once a channel "
                       "is saturated."),
        ("Regression", "Sales = trend + seasonality + CNY and Christmas + channel effects. Transforms searched "
                       "with differential evolution; linear part by OLS with HAC errors."),
        ("Validation", "Holdout on the last 26 weeks, plus a check that the fit recovers the true effects "
                       "built into the simulation."),
        ("Optimisation", "SciPy SLSQP maximises predicted uplift subject to the budget and per-channel guardrails."),
    ]
    for i, (h, b) in enumerate(steps):
        y = 1.65 + i * 1.03
        _rect(s, 0.6, y, 12.1, 0.9, LIGHT)
        _rect(s, 0.6, y, 0.07, 0.9, ACCENT)
        _tb(s, 0.85, y + 0.17, 2.4, 0.6, h, size=16, color=NAVY, bold=True)
        _tb(s, 3.2, y + 0.12, 9.3, 0.8, b, size=13)

    # 4 fit
    s = slide("The model tracks sales closely, including weeks it has not seen",
              f"Trained on 130 weeks; R\u00b2 {mh['r2_train']:.2f}; holdout MAPE {mh['mape_test']:.1%} over the "
              f"last 26 weeks")
    img(s, "actual_vs_fitted.png", 0.6, 1.6, 12.0)

    # 5 decomposition
    s = slide("Baseline vs promotional uplift", "Weekly sales split into baseline and the contribution of each lever")
    img(s, "baseline_vs_uplift.png", 0.6, 1.55, 12.0)

    # 6 ROI
    s = slide("Channel ROI", "Incremental sales per HKD 1 over the last 52 weeks; grey bars are the simulation's truth")
    img(s, "channel_roi.png", 0.5, 1.55, 7.4)
    t = roi[["channel", "roi", "profit_roi", "marginal_roi"]].copy()
    t.columns = ["Channel", "ROI", "Profit ROI", "Marginal ROI"]
    t["ROI"] = t["ROI"].map("{:.2f}".format)
    t["Profit ROI"] = t["Profit ROI"].map("{:+.0%}".format)
    t["Marginal ROI"] = t["Marginal ROI"].map("{:.2f}".format)
    _table(s, t, 8.1, 1.7, 4.8, 2.4, size=11)
    _tb(s, 8.1, 4.4, 4.8, 2.4, [
        f"Profit ROI = ROI x {config.GROSS_MARGIN:.0%} margin - 1 (short-term, excludes brand and halo effects).",
        "Marginal ROI = return on the next HKD 1 at today's spend; this, not average ROI, drives reallocation.",
    ], size=11, color=GREY)

    # 7 reallocation
    s = slide("Reallocating the same budget",
              f"Model: {re30.sales_change_vs_current:+.1%} uplift (+/-30% guardrails), "
              f"{wide.sales_change_vs_current:+.1%} (wide). Checked against the true response: "
              f"{re30.true_sales_change_vs_current:+.1%} and {wide.true_sales_change_vs_current:+.1%}")
    img(s, "budget_reallocation.png", 0.5, 1.6, 7.6)
    img(s, "response_curves.png", 8.2, 1.6, 4.8)

    # 8 trade-offs
    s = slide("Budget trade-offs for discussion", "Annual figures, HKD thousands, steady weekly spend")
    keep = ["Current mix", "Reallocate, guardrails +/-30%", "Reallocate, wide guardrails (0.25x to 2.5x)",
            "Budget -20%, optimised", "Budget +20%, optimised", "Profit-maximising budget"]
    tt = r["scenarios"].set_index("scenario").loc[keep].reset_index()
    tt = pd.DataFrame({
        "Scenario": tt.scenario,
        "Annual spend": tt.annual_spend.map("{:,.0f}".format),
        "Incremental sales": tt.annual_incremental_sales.map("{:,.0f}".format),
        "vs current": tt.sales_change_vs_current.map("{:+.1%}".format),
        "Margin less spend": tt.annual_net_profit_after_media.map("{:,.0f}".format),
    })
    _table(s, tt, 0.6, 1.6, 7.3, 3.4, size=10)
    img(s, "efficient_frontier.png", 8.1, 1.6, 4.9)
    _tb(s, 0.6, 5.45, 12.2, 1.5, [
        f"Volume::+20% budget buys {up20.sales_change_vs_current:+.1%} uplift; -20% costs "
        f"{dn20.sales_change_vs_current:+.1%}. Returns diminish as spend rises.",
        "Profit::on short-term margin alone most spend does not pay back, so the profit-maximising budget is far "
        "smaller. That ignores long-term brand effects, store traffic and basket halo, and supplier funding of "
        "promotions; test before cutting.",
    ], size=13)

    # 9 recommendations
    s = slide("Recommendations and caveats")
    _tb(s, 0.6, 1.5, 6.1, 5.3, [
        f"Shift money out of {chg.idxmin()}::its marginal return is the lowest; move it toward the channels with "
        "higher marginal ROI within +/-30% guardrails.",
        ("Keep TV in flights::the fitted TV curve is S-shaped (shape "
         f"{r['fit'].params['tv'].shape:.1f}), so concentrated bursts beat a thin always-on weight."
         if r["fit"].params["tv"].shape > 1 else
         "TV saturates early::the fitted curve is concave, so spread TV weight rather than bursting it."),
        "Run a geo or store holdout test::validate the reallocation in a few stores for 8 weeks before rolling out.",
        "Refresh quarterly::refit as new weeks arrive and track holdout error.",
    ], size=14)
    _tb(s, 7.0, 1.5, 5.8, 5.3, [
        "Caveats",
        "Simulated data: real data adds confounding (for example, promotions timed with demand peaks).",
        "Half-saturation points are constrained to the observed spend range; a channel that is saturated at every "
        "observed level cannot be separated from baseline.",
        "Short-term effects only: no long-term brand building, competitor activity or cross-category halo.",
        "Optimiser assumes steady weekly spend; real plans are flighted.",
        "Uncertainty: coefficient errors are conditional on the fitted transforms; a Bayesian MMM would give full "
        "credible intervals.",
    ], size=12)
    prs.save(path)
    return str(path)
