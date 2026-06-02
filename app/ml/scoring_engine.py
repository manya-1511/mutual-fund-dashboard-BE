import random
import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Set
from typing import Optional
import numpy as np

from app.data.data_processor import DataProcessor
from app.ml.risk_calculator import RiskCalculator
from app.models import UserInput

# Shared executor for running blocking I/O without stalling the event loop
_executor = ThreadPoolExecutor(max_workers=10)


class ScoringEngine:
    """
    Scores and ranks mutual funds based on user profile.
    Uses concurrent NAV fetching to avoid sequential blocking I/O.
    """

    def __init__(self):
        self.processor = DataProcessor()
        self.risk_calc = RiskCalculator()

    def normalize_score(
        self,
        value: float,
        min_val: float,
        max_val: float,
        inverse: bool = False,
    ) -> float:
        if value is None or np.isnan(value):
            return 0.0
        if max_val <= min_val:
            return 0.5
        value = max(min(value, max_val), min_val)
        score = (value - min_val) / (max_val - min_val)
        return max(0.0, min(1.0, 1 - score if inverse else score))

    def allowed_categories_for_risk(self, user_input: UserInput) -> Set[str]:
        risk_value = user_input.risk_appetite.value

        if risk_value == "Low":
            return {"Debt", "Liquid", "Hybrid"}

        if risk_value == "Moderate":
            return {"Hybrid", "Equity - Large Cap", "Equity - Multi Cap"}

        return {
            "Equity - Large Cap",
            "Equity - Multi Cap",
            "Equity - Mid Cap",
            "Equity - Small Cap",
            "ELSS",
        }

    def calculate_fund_score(
        self,
        fund_metrics: Dict,
        user_input: UserInput,
        category_weights: Dict[str, float],
        rng: random.Random,
    ) -> float:
        """
        Composite score weighted across return, risk, and category fit.
        Accepts a Random instance for thread-safe tie-breaking.
        """
        score = 0.0

        if user_input.investment_term <= 2:
            cagr = fund_metrics.get("cagr_1y")
        else:
            cagr = fund_metrics.get("cagr_3y") or fund_metrics.get("cagr_1y")

        score += self.normalize_score(cagr or 0, -10, 30) * 0.35
        score += self.normalize_score(fund_metrics.get("sharpe_ratio") or 0, -1, 3) * 0.25
        score += self.normalize_score(fund_metrics.get("volatility") or 0, 0, 35, inverse=True) * 0.20
        score += self.normalize_score(fund_metrics.get("max_drawdown") or 0, 0, 50, inverse=True) * 0.15
        score += min(category_weights.get(fund_metrics.get("category", ""), 0.0), 1.0) * 0.05
        score += rng.uniform(-0.005, 0.005)

        return round(score * 100, 2)

    def get_target_allocation(self, user_input: UserInput) -> Dict[str, tuple]:
        risk_value = user_input.risk_appetite.value

        if risk_value == "Low":
            return {"Debt": (0.6, 0.8), "Hybrid": (0.2, 0.4)}

        if risk_value == "Moderate":
            return {"Equity": (0.4, 0.6), "Hybrid": (0.3, 0.4), "Debt": (0.1, 0.2)}

        return {"Equity": (0.7, 0.8), "Hybrid": (0.1, 0.2), "Debt": (0.0, 0.1)}

    def _fetch_and_score(
        self,
        scheme_code: str,
        allowed_categories: Set[str],
        category_weights: Dict[str, float],
        user_input: UserInput,
        rng: random.Random,
    ) -> Optional[Dict]:
        """Blocking call — runs in thread pool, not the event loop."""
        metrics = self.processor.enrich_scheme_with_metrics(scheme_code)
        if not metrics:
            return None
        if metrics["category"] not in allowed_categories:
            return None
        if user_input.investment_term >= 7:
            cagr_3y = metrics.get("cagr_3y")
            if cagr_3y is None or cagr_3y < 10:
                return None
        metrics["score"] = self.calculate_fund_score(metrics, user_input, category_weights, rng)
        return metrics

    async def get_top_funds(self, user_input: UserInput, top_n: int = 3) -> List[Dict]:
        """
        Fetch and score funds concurrently, then apply multi-phase selection.

        Phase 1: Best fund per allocation bucket (enforces AMC diversity)
        Phase 2: Fill remaining slots from scored pool (unique AMC)
        Phase 3: Relax AMC constraint if still short
        """
        seed = user_input.age + user_input.investment_term * 7 + int(user_input.investment_amount)
        rng = random.Random(seed)  # thread-safe, isolated Random instance

        allocation = self.get_target_allocation(user_input)
        allowed_categories = self.allowed_categories_for_risk(user_input)

        bucket_map = {
            "Equity": ["Equity - Large Cap", "Equity - Multi Cap", "Equity - Mid Cap", "Equity - Small Cap"],
            "Hybrid": ["Hybrid"],
            "Debt": ["Debt", "Liquid"],
        }

        # Gather all scheme codes across all relevant buckets (deduplicated)
        all_scheme_codes: List[tuple] = []  # (bucket, scheme_code, category_weights)
        for bucket, (min_pct, max_pct) in allocation.items():
            categories = [c for c in bucket_map.get(bucket, []) if c in allowed_categories]
            if not categories:
                continue
            codes = self.processor.get_eligible_schemes(category_filter=categories)[:10]
            cat_weights = {c: 1.0 for c in categories}
            for code in codes:
                all_scheme_codes.append((bucket, min_pct, max_pct, code, cat_weights))

        # Fetch all NAV data concurrently in the thread pool
        loop = asyncio.get_event_loop()

        async def fetch_one(bucket, min_pct, max_pct, code, cat_weights):
            metrics = await loop.run_in_executor(
                _executor,
                self._fetch_and_score,
                code,
                allowed_categories,
                cat_weights,
                user_input,
                rng,
            )
            return (bucket, min_pct, max_pct, metrics)

        results = await asyncio.gather(
            *[fetch_one(b, lo, hi, code, cw) for b, lo, hi, code, cw in all_scheme_codes],
            return_exceptions=True,
        )

        # Group by bucket, filter failures
        bucket_funds: Dict[str, List] = {}
        all_scored: List[Dict] = []

        for result in results:
            if isinstance(result, Exception) or result is None:
                continue
            bucket, min_pct, max_pct, metrics = result
            if metrics is None:
                continue
            metrics["_bucket_range"] = f"{int(min_pct * 100)}–{int(max_pct * 100)}%"
            bucket_funds.setdefault(bucket, []).append(metrics)
            all_scored.append(metrics)

        # Sort each bucket by score
        for bucket in bucket_funds:
            bucket_funds[bucket].sort(key=lambda x: x["score"], reverse=True)
        all_scored.sort(key=lambda x: x["score"], reverse=True)

        selected: List[Dict] = []
        used_amcs: set = set()

        # Phase 1: one best fund per bucket
        for bucket, (min_pct, max_pct) in allocation.items():
            for fund in bucket_funds.get(bucket, []):
                if fund["amc_name"] in used_amcs:
                    continue
                fund["allocation_range"] = fund.pop("_bucket_range", "—")
                selected.append(fund)
                used_amcs.add(fund["amc_name"])
                break

        # Phase 2: fill from full pool, unique AMC
        for fund in all_scored:
            if len(selected) >= top_n:
                break
            if fund["amc_name"] in used_amcs or fund in selected:
                continue
            fund.setdefault("allocation_range", "—")
            selected.append(fund)
            used_amcs.add(fund["amc_name"])

        # Phase 3: relax AMC constraint
        for fund in all_scored:
            if len(selected) >= top_n:
                break
            if fund in selected:
                continue
            fund.setdefault("allocation_range", "—")
            selected.append(fund)

        return selected[:top_n]

    def explain_score_components(self, fund_metrics: Dict, user_input: UserInput) -> List[Dict]:
        explanations = []

        cagr = fund_metrics.get("cagr_3y")
        if cagr and cagr > 12:
            explanations.append({
                "factor": "Strong Returns",
                "explanation": f"Delivered {cagr:.1f}% CAGR, indicating strong historical performance.",
            })

        sharpe = fund_metrics.get("sharpe_ratio")
        if sharpe and sharpe > 1:
            explanations.append({
                "factor": "Risk-Adjusted Performance",
                "explanation": f"Sharpe ratio of {sharpe:.2f} shows efficient risk-adjusted returns.",
            })

        explanations.append({
            "factor": "Portfolio Allocation",
            "explanation": (
                f"Allocated as part of a {fund_metrics.get('allocation_range', '—')} "
                f"{fund_metrics['category']} strategy aligned to your "
                f"{user_input.investment_term}-year horizon."
            ),
        })

        explanations.append({
            "factor": "Diversification",
            "explanation": (
                "Selected to avoid over-exposure to a single fund house and "
                "improve overall portfolio balance."
            ),
        })

        return explanations

from typing import Optional  