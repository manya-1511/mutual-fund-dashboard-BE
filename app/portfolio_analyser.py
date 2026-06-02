from __future__ import annotations

import math
from typing import List, Tuple

from .models import (
    AllocationAnalysis,
    FundSuggestion,
    PortfolioAnalysisRequest,
    PortfolioAnalysisResponse,
    PortfolioFund,
)


def compute_allocation_percentages(
    funds: List[PortfolioFund],
    total_value: float,
) -> Tuple[float, float, float]:
    buckets: dict[str, float] = {"Equity": 0.0, "Debt": 0.0, "Hybrid": 0.0}

    for fund in funds:
        value = fund.current_value if fund.current_value > 0 else fund.total_invested
        key = fund.fund_type if fund.fund_type in buckets else "Equity"
        buckets[key] += value

    if total_value <= 0:
        return 0.0, 0.0, 0.0

    return (
        round(buckets["Equity"] / total_value * 100, 1),
        round(buckets["Debt"] / total_value * 100, 1),
        round(buckets["Hybrid"] / total_value * 100, 1),
    )


def build_allocation_analysis(eq_pct: float, debt_pct: float, hybrid_pct: float) -> AllocationAnalysis:
    verdict, recommendation = _allocation_verdict(eq_pct, debt_pct, hybrid_pct)
    return AllocationAnalysis(
        equity_pct=eq_pct,
        debt_pct=debt_pct,
        hybrid_pct=hybrid_pct,
        verdict=verdict,
        recommendation=recommendation,
    )


def _allocation_verdict(eq: float, debt: float, hybrid: float) -> Tuple[str, str]:
    if eq >= 85:
        return (
            "High Equity Concentration ⚠️",
            "Your portfolio is heavily equity-oriented. Consider adding 10–20% in Debt or "
            "Hybrid funds to dampen volatility, especially if your investment horizon is under 5 years.",
        )
    if debt >= 70:
        return (
            "Debt-Heavy Portfolio",
            "Your portfolio is defensively positioned. If your horizon is 5+ years, increasing "
            "equity to 50–60% could meaningfully improve long-term real returns.",
        )
    if 50 <= eq <= 75 and debt >= 10:
        return (
            "Well-Balanced Allocation ✓",
            "Your equity-debt mix is healthy. Maintain this balance and review annually or after major life events.",
        )
    if hybrid >= 40:
        return (
            "Hybrid-Focused Portfolio",
            "Hybrid funds provide built-in balance. Evaluate whether you also need dedicated "
            "equity/debt exposure for finer control over your risk profile.",
        )
    return (
        "Moderate Allocation",
        "Your allocation is reasonably diversified. Consider aligning more closely with your "
        "risk appetite and time horizon for optimal returns.",
    )


def compute_cagr(invested: float, current_value: float, years: float = 3.0) -> float:
    if invested <= 0 or current_value <= 0 or years <= 0:
        return 0.0
    return round(((current_value / invested) ** (1.0 / years) - 1) * 100, 2)


def compute_portfolio_volatility(funds: List[PortfolioFund]) -> float:
    returns = []
    for f in funds:
        if f.total_invested > 0 and f.current_value > 0:
            returns.append((f.current_value - f.total_invested) / f.total_invested * 100)

    if len(returns) < 2:
        return 0.0

    mean = sum(returns) / len(returns)
    variance = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
    return round(math.sqrt(variance) * math.sqrt(12), 2)


def compute_sharpe_ratio(
    portfolio_return_pct: float,
    volatility: float,
    risk_free_rate_pct: float = 6.5,
) -> float:
    if volatility <= 0:
        return 0.0
    return round((portfolio_return_pct - risk_free_rate_pct) / volatility, 2)


def compute_max_drawdown(funds: List[PortfolioFund]) -> float:
    max_dd = 0.0
    for f in funds:
        if f.avg_cost_nav > 0 and f.live_nav > 0 and f.live_nav < f.avg_cost_nav:
            dd = (f.avg_cost_nav - f.live_nav) / f.avg_cost_nav * 100
            if dd > max_dd:
                max_dd = dd
    return round(max_dd, 2)


def compute_alpha_vs_benchmark(
    portfolio_return_pct: float,
    benchmark_return_pct: float = 12.0,
) -> float:
    return round(portfolio_return_pct - benchmark_return_pct, 2)


_SCORE_WEIGHTS = {
    "returns": 30,
    "diversification": 20,
    "risk_balance": 20,
    "fund_count": 10,
    "expense_efficiency": 10,
    "drawdown_risk": 10,
}


def compute_portfolio_score(
    funds: List[PortfolioFund],
    pnl_pct: float,
    eq_pct: float,
    debt_pct: float,
    hybrid_pct: float,
    max_drawdown: float,
    volatility: float,
) -> float:
    score = 0.0

    if pnl_pct >= 20:
        score += 30
    elif pnl_pct >= 15:
        score += 25
    elif pnl_pct >= 10:
        score += 20
    elif pnl_pct >= 5:
        score += 12
    elif pnl_pct >= 0:
        score += 6
    else:
        score += max(0, 6 + pnl_pct)

    active_buckets = sum([eq_pct > 5, debt_pct > 5, hybrid_pct > 5])
    score += active_buckets * 6
    if active_buckets >= 2:
        score += 2

    if 50 <= eq_pct <= 75 and debt_pct >= 10:
        score += 20
    elif 40 <= eq_pct < 50 and debt_pct >= 15:
        score += 16
    elif eq_pct >= 85:
        score += 6
    elif debt_pct >= 70:
        score += 8
    else:
        score += 12

    n = len(funds)
    if 3 <= n <= 6:
        score += 10
    elif n == 7:
        score += 7
    elif n < 3:
        score += 3
    else:
        score += max(0, 10 - (n - 7) * 2)

    nav_drifts = []
    for f in funds:
        if f.avg_cost_nav > 0 and f.live_nav > 0:
            nav_drifts.append(abs(f.live_nav - f.avg_cost_nav) / f.avg_cost_nav * 100)
    avg_drift = sum(nav_drifts) / len(nav_drifts) if nav_drifts else 50.0

    if avg_drift <= 5:
        score += 10
    elif avg_drift <= 15:
        score += 7
    elif avg_drift <= 30:
        score += 4
    else:
        score += 2

    if max_drawdown == 0:
        score += 10
    elif max_drawdown <= 5:
        score += 8
    elif max_drawdown <= 15:
        score += 5
    elif max_drawdown <= 25:
        score += 2

    return min(max(round(score, 1), 0.0), 100.0)


def score_to_verdict(score: float) -> str:
    if score >= 80:
        return "Excellent Portfolio 🌟"
    if score >= 65:
        return "Strong Portfolio 💪"
    if score >= 50:
        return "Decent Portfolio — Room to Improve"
    if score >= 35:
        return "Needs Attention ⚠️"
    return "High Risk — Immediate Review Needed 🔴"


def _fund_pnl_pct(fund: PortfolioFund) -> float:
    if fund.total_invested > 0 and fund.current_value > 0:
        return (fund.current_value - fund.total_invested) / fund.total_invested * 100
    return 0.0


def generate_fund_suggestions(funds: List[PortfolioFund]) -> List[FundSuggestion]:
    suggestions: List[FundSuggestion] = []
    type_counter: dict[str, int] = {}

    for fund in funds:
        pnl_pct = _fund_pnl_pct(fund)
        type_counter[fund.fund_type] = type_counter.get(fund.fund_type, 0) + 1

        if pnl_pct < -10:
            suggestions.append(FundSuggestion(
                fund_name=fund.fund_name,
                issue=f"Severe loss of {pnl_pct:.1f}%",
                suggestion=(
                    "This fund has fallen significantly below your cost. Evaluate the fund "
                    "manager's strategy and benchmark tracking. If underperformance has persisted "
                    "for 3+ years, consider switching to a better-rated peer in the same category."
                ),
                priority="high",
            ))
        elif pnl_pct < -5:
            suggestions.append(FundSuggestion(
                fund_name=fund.fund_name,
                issue=f"Significant loss of {pnl_pct:.1f}%",
                suggestion=(
                    "Review whether this fund's category aligns with your goals. If underperformance "
                    "persists beyond 2 years against its benchmark, switch to a stronger peer."
                ),
                priority="high",
            ))
        elif pnl_pct < 0:
            suggestions.append(FundSuggestion(
                fund_name=fund.fund_name,
                issue=f"Slight loss of {pnl_pct:.1f}%",
                suggestion=(
                    "Short-term negative returns in equity are normal. Monitor for 2 more quarters "
                    "and act only if the underperformance trend continues."
                ),
                priority="medium",
            ))

        if fund.live_nav > 0 and fund.avg_cost_nav > 0:
            nav_loss_pct = (fund.avg_cost_nav - fund.live_nav) / fund.avg_cost_nav * 100
            if nav_loss_pct >= 20:
                suggestions.append(FundSuggestion(
                    fund_name=fund.fund_name,
                    issue=(
                        f"Current NAV ₹{fund.live_nav:.2f} is {nav_loss_pct:.1f}% below "
                        f"your average cost ₹{fund.avg_cost_nav:.2f}"
                    ),
                    suggestion=(
                        "This fund is deeply underwater. If macroeconomic or sector fundamentals "
                        "are still intact, this may be a strong SIP top-up opportunity. Otherwise, "
                        "consider switching to a category leader."
                    ),
                    priority="high",
                ))
            elif nav_loss_pct >= 10:
                suggestions.append(FundSuggestion(
                    fund_name=fund.fund_name,
                    issue=(
                        f"Current NAV ₹{fund.live_nav:.2f} is {nav_loss_pct:.1f}% below "
                        f"your average cost ₹{fund.avg_cost_nav:.2f}"
                    ),
                    suggestion=(
                        "This fund is underwater. Review benchmark performance. If its category is "
                        "in a cyclical downturn, hold; if it's structural, consider switching."
                    ),
                    priority="medium",
                ))

    for fund_type, count in type_counter.items():
        if fund_type == "Equity" and count >= 3:
            suggestions.append(FundSuggestion(
                fund_name=f"Multiple {fund_type} Funds ({count})",
                issue=f"You hold {count} equity funds — high overlap risk",
                suggestion=(
                    "Multiple equity funds in the same category often hold identical stocks, "
                    "diluting diversification. Use a portfolio overlap tool and consolidate funds "
                    "with >60% overlap into 3–4 high-conviction choices."
                ),
                priority="medium",
            ))
        elif fund_type == "Debt" and count >= 3:
            suggestions.append(FundSuggestion(
                fund_name=f"Multiple {fund_type} Funds ({count})",
                issue=f"You hold {count} debt funds — consider simplifying",
                suggestion=(
                    "Too many debt funds increases monitoring complexity without proportional benefit. "
                    "Consolidate into 1–2 high-quality debt funds matching your duration preference."
                ),
                priority="low",
            ))

    return suggestions


def assess_diversification(
    funds: List[PortfolioFund],
    eq_pct: float,
    debt_pct: float,
    hybrid_pct: float,
) -> List[str]:
    concerns: List[str] = []
    n = len(funds)

    if n == 1:
        concerns.append(
            "Single-fund portfolio — you have 100% concentration risk; "
            "add at least 2 more funds across different categories."
        )
    if n > 8:
        concerns.append(
            f"Over-diversified: {n} funds can dilute alpha and inflate monitoring costs. "
            "Aim for 4–6 well-selected funds."
        )
    if eq_pct >= 90:
        concerns.append(
            "Near-100% equity allocation exposes you to severe short-term drawdowns. "
            "Consider adding 10–15% in debt or liquid funds as a buffer."
        )
    if sum([eq_pct > 5, debt_pct > 5, hybrid_pct > 5]) == 1:
        concerns.append(
            "All your investment is concentrated in a single asset class. "
            "True diversification requires exposure across Equity, Debt, and/or Hybrid funds."
        )

    return concerns


def compute_risk_score(
    eq_pct: float,
    volatility: float,
    max_drawdown: float,
    num_funds: int,
) -> Tuple[float, str]:
    risk = 0.0
    risk += min(eq_pct / 100 * 40, 40)
    risk += min(volatility / 50 * 30, 30)
    risk += min(max_drawdown / 40 * 20, 20)
    if num_funds == 1:
        risk += 10

    risk = round(min(risk, 100), 1)

    if risk >= 70:
        label = "High Risk 🔴"
    elif risk >= 45:
        label = "Moderate Risk 🟡"
    else:
        label = "Low-Moderate Risk 🟢"

    return risk, label


def generate_risk_explanation(
    risk_score: float,
    risk_label: str,
    eq_pct: float,
    max_drawdown: float,
    volatility: float,
) -> List[str]:
    if risk_score < 45:
        return []

    explanations = []
    if eq_pct >= 80:
        explanations.append(
            f"Equity allocation of {eq_pct:.0f}% amplifies both upside and downside — "
            "expect periodic drawdowns of 20–40% during bear markets."
        )
    if max_drawdown >= 15:
        explanations.append(
            f"Your worst fund is currently {max_drawdown:.1f}% below average cost — "
            "significant unrealised losses indicate elevated drawdown risk."
        )
    if volatility >= 20:
        explanations.append(
            f"Cross-fund return dispersion (volatility proxy: {volatility:.1f}%) is high — "
            "some funds are significantly outperforming or underperforming peers."
        )
    return explanations


def generate_action_items(
    funds: List[PortfolioFund],
    eq_pct: float,
    debt_pct: float,
    pnl_pct: float,
    risk_score: float,
    num_suggestions: int,
) -> List[str]:
    items: List[str] = []

    if debt_pct < 10 and eq_pct >= 70:
        items.append(
            "🔵 Add a Liquid or Short Duration Debt fund (10–15% allocation) to act as an "
            "emergency buffer and reduce portfolio volatility."
        )
    if len(funds) > 7:
        items.append(
            "🔵 Consolidate your fund count to 4–6: review for overlapping equity schemes and "
            "remove the weakest performers in each category."
        )
    if pnl_pct >= 25:
        items.append(
            "🟡 Consider booking partial profits (10–20% of units) in your top-performing funds "
            "to lock in gains and rebalance toward your target allocation."
        )
    if risk_score >= 70:
        items.append(
            "🔴 High risk detected — review your equity allocation and consider switching a "
            "portion of aggressive equity funds to balanced/hybrid funds."
        )
    if num_suggestions > 0:
        items.append(
            f"🟡 Address the {num_suggestions} fund-level issue(s) flagged above — "
            "prioritise 'high' priority items first."
        )
    items.append(
        "🟢 Review your portfolio every 6 months and rebalance if any asset class drifts "
        "by more than 10% from your target allocation."
    )
    items.append(
        "🟢 Before increasing SIP amounts, ensure you maintain an emergency fund covering "
        "3–6 months of living expenses in liquid assets."
    )
    return items


def build_portfolio_summary(
    funds: List[PortfolioFund],
    pnl: float,
    pnl_pct: float,
    eq_pct: float,
    debt_pct: float,
    hybrid_pct: float,
    cagr: float,
    sharpe: float,
    risk_label: str,
    max_drawdown: float,
) -> str:
    direction = "gained" if pnl >= 0 else "lost"
    cagr_note = f" (est. CAGR: {cagr:.1f}%)" if cagr != 0 else ""

    if sharpe >= 1:
        sharpe_note = f" Sharpe ratio of {sharpe:.2f} suggests good risk-adjusted returns."
    elif sharpe >= 0:
        sharpe_note = f" Sharpe ratio of {sharpe:.2f} suggests moderate risk-adjusted performance."
    else:
        sharpe_note = (
            f" Sharpe ratio of {sharpe:.2f} suggests poor risk-adjusted performance — "
            "consider reviewing riskier holdings."
        )

    drawdown_note = (
        f" Maximum fund-level drawdown vs cost is {max_drawdown:.1f}%." if max_drawdown > 0 else ""
    )

    return (
        f"Your portfolio of {len(funds)} fund{'s' if len(funds) != 1 else ''} has "
        f"{direction} ₹{abs(pnl):,.0f} ({pnl_pct:+.2f}%){cagr_note}. "
        f"Asset allocation: {eq_pct}% Equity, {debt_pct}% Debt, {hybrid_pct}% Hybrid. "
        f"Risk profile: {risk_label}.{sharpe_note}{drawdown_note}"
    )


def identify_strengths(
    funds: List[PortfolioFund],
    pnl_pct: float,
    eq_pct: float,
    debt_pct: float,
    cagr: float,
    sharpe: float,
) -> List[str]:
    strengths: List[str] = []

    if pnl_pct >= 15:
        strengths.append(f"Strong returns of {pnl_pct:.1f}% — significantly outpacing typical FD/savings rates")
    elif pnl_pct >= 5:
        strengths.append(f"Portfolio is comfortably in profit ({pnl_pct:.1f}%)")
    elif pnl_pct >= 0:
        strengths.append(f"Portfolio is in the green ({pnl_pct:.1f}%)")

    if cagr >= 12:
        strengths.append(f"Estimated CAGR of {cagr:.1f}% is in line with or above equity benchmark returns")

    if sharpe >= 1.0:
        strengths.append(f"Sharpe ratio of {sharpe:.2f} indicates healthy risk-adjusted returns")

    if 3 <= len(funds) <= 6:
        strengths.append(
            f"Well-managed fund count ({len(funds)}) — enough for diversification without over-complicating the portfolio"
        )

    if eq_pct > 0 and debt_pct > 0:
        strengths.append("Equity-debt mix provides balanced risk-reward exposure")

    if not strengths:
        strengths.append(
            "You have started investing in mutual funds — that is a meaningful first step toward long-term wealth creation."
        )

    return strengths


def identify_concerns(
    funds: List[PortfolioFund],
    pnl_pct: float,
    eq_pct: float,
    debt_pct: float,
    max_drawdown: float,
    risk_score: float,
    diversification_concerns: List[str],
) -> List[str]:
    concerns: List[str] = list(diversification_concerns)

    if pnl_pct < 0:
        concerns.append(
            f"Portfolio is currently at a loss of {abs(pnl_pct):.1f}% — "
            "review underlying fund performance before adding fresh investments."
        )
    if max_drawdown >= 20:
        concerns.append(
            f"One or more funds are over 20% below average cost (max drawdown: {max_drawdown:.1f}%) "
            "— this represents significant unrealised losses."
        )
    if risk_score >= 70:
        concerns.append(
            f"Overall risk score is high ({risk_score:.0f}/100) — consider de-risking "
            "by shifting some allocation to debt or hybrid funds."
        )
    if debt_pct == 0 and eq_pct >= 70:
        concerns.append(
            "No debt or liquid fund allocation — even a 10–15% debt buffer can cushion "
            "drawdowns and provide liquidity in emergencies."
        )

    return concerns


def analyze_portfolio_logic(req: PortfolioAnalysisRequest) -> PortfolioAnalysisResponse:
    funds = req.funds
    total_val = req.total_current_value if req.total_current_value > 0 else req.total_invested

    eq_pct, debt_pct, hybrid_pct = compute_allocation_percentages(funds, total_val)

    cagr = compute_cagr(req.total_invested, req.total_current_value, years=3.0)
    volatility = compute_portfolio_volatility(funds)
    max_dd = compute_max_drawdown(funds)
    sharpe = compute_sharpe_ratio(req.pnl_percentage, volatility)

    score = compute_portfolio_score(funds, req.pnl_percentage, eq_pct, debt_pct, hybrid_pct, max_dd, volatility)
    verdict = score_to_verdict(score)

    allocation = build_allocation_analysis(eq_pct, debt_pct, hybrid_pct)
    fund_suggestions = generate_fund_suggestions(funds)
    diversification_concerns = assess_diversification(funds, eq_pct, debt_pct, hybrid_pct)

    risk_score, risk_label = compute_risk_score(eq_pct, volatility, max_dd, len(funds))
    risk_explanations = generate_risk_explanation(risk_score, risk_label, eq_pct, max_dd, volatility)

    strengths = identify_strengths(funds, req.pnl_percentage, eq_pct, debt_pct, cagr, sharpe)
    concerns = identify_concerns(
        funds, req.pnl_percentage, eq_pct, debt_pct, max_dd, risk_score, diversification_concerns
    )
    concerns.extend(risk_explanations)

    action_items = generate_action_items(
        funds, eq_pct, debt_pct, req.pnl_percentage, risk_score, len(fund_suggestions)
    )

    summary = build_portfolio_summary(
        funds, req.pnl, req.pnl_percentage, eq_pct, debt_pct, hybrid_pct,
        cagr, sharpe, risk_label, max_dd,
    )

    return PortfolioAnalysisResponse(
        overall_score=score,
        overall_verdict=verdict,
        summary=summary,
        allocation_analysis=allocation,
        strengths=strengths,
        concerns=concerns,
        fund_suggestions=fund_suggestions,
        action_items=action_items,
        disclaimer=(
            "This analysis is generated algorithmically for informational purposes only. "
            "It does not constitute financial advice. Please consult a SEBI-registered "
            "investment advisor before making any investment decisions."
        ),
    )