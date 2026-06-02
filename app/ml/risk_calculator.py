from typing import Dict

from app.models import RiskAppetite


class RiskCalculator:
    """
    Risk assessment, category allocation, and SEBI-style disclosure generator.
    """

    @staticmethod
    def calculate_risk_capacity(
        age: int,
        salary: float,
        investment_amount: float,
        investment_term: int,
    ) -> float:
        age = max(18, min(age, 70))
        investment_term = max(1, investment_term)
        salary = max(0, salary)
        investment_amount = max(0, investment_amount)

        age_score = max(0.0, (65 - age) / 45) * 30
        horizon_score = min(investment_term / 20, 1.0) * 40

        annual_income = salary * 12
        if annual_income > 0:
            investment_ratio = min(max(investment_amount / annual_income, 0), 1)
        else:
            investment_ratio = 1.0

        ratio_score = (1 - investment_ratio) * 30
        return round(min(max(age_score + horizon_score + ratio_score, 0), 100), 2)

    @staticmethod
    def get_suitable_categories(
        risk_appetite: RiskAppetite,
        investment_term: int,
    ) -> Dict[str, float]:
        investment_term = max(1, investment_term)

        if risk_appetite == RiskAppetite.LOW:
            if investment_term <= 3:
                weights = {"Debt": 0.7, "Liquid": 0.2, "Hybrid": 0.1}
            else:
                weights = {"Debt": 0.6, "Hybrid": 0.3, "Equity - Large Cap": 0.1}

        elif risk_appetite == RiskAppetite.MODERATE:
            if investment_term <= 3:
                weights = {"Hybrid": 0.5, "Equity - Large Cap": 0.3, "Debt": 0.2}
            elif investment_term <= 7:
                weights = {"Equity - Large Cap": 0.4, "Equity - Multi Cap": 0.3, "Hybrid": 0.3}
            else:
                weights = {
                    "Equity - Large Cap": 0.35,
                    "Equity - Multi Cap": 0.35,
                    "Equity - Mid Cap": 0.2,
                    "Hybrid": 0.1,
                }

        else:  # HIGH
            if investment_term <= 3:
                weights = {
                    "Equity - Large Cap": 0.5,
                    "Equity - Multi Cap": 0.3,
                    "Equity - Mid Cap": 0.2,
                }
            elif investment_term <= 7:
                weights = {
                    "Equity - Multi Cap": 0.4,
                    "Equity - Mid Cap": 0.3,
                    "Equity - Small Cap": 0.2,
                    "Equity - Large Cap": 0.1,
                }
            else:
                weights = {
                    "Equity - Multi Cap": 0.3,
                    "Equity - Mid Cap": 0.3,
                    "Equity - Small Cap": 0.3,
                    "ELSS": 0.1,
                }

        total = sum(weights.values())
        return {k: round(v / total, 4) for k, v in weights.items()}

    @staticmethod
    def assess_fund_risk(
        volatility: float,
        max_drawdown: float,
        category: str,
    ) -> str:
        if volatility is None or max_drawdown is None:
            return "Moderate"

        volatility = max(0.0, volatility)
        max_drawdown = max(0.0, max_drawdown)
        category_lower = category.lower()

        if "debt" in category_lower or "liquid" in category_lower:
            if volatility < 2 and max_drawdown < 3:
                return "Low"
            if volatility < 5 and max_drawdown < 7:
                return "Moderate"
            return "High"

        if "hybrid" in category_lower:
            if volatility < 8 and max_drawdown < 10:
                return "Low"
            if volatility < 12 and max_drawdown < 15:
                return "Moderate"
            return "High"

        if volatility < 15 and max_drawdown < 20:
            return "Low"
        if volatility < 20 and max_drawdown < 30:
            return "Moderate"
        return "High"

    @staticmethod
    def get_risk_disclosure(category: str, fund_risk: str) -> str:
        base = (
            "Mutual Fund investments are subject to market risks. "
            "Please read all scheme-related documents carefully before investing. "
        )
        category_lower = category.lower()
        fund_risk_lower = fund_risk.lower()

        if "equity" in category_lower:
            base += (
                f"This is an equity-oriented fund with {fund_risk_lower} risk. "
                "Equity investments are subject to market volatility and "
                "past performance may not be sustained in the future. "
            )
        elif "debt" in category_lower:
            base += (
                f"This is a debt-oriented fund with {fund_risk_lower} risk. "
                "Debt funds are subject to interest rate risk, credit risk, and liquidity risk. "
            )
        elif "hybrid" in category_lower:
            base += (
                f"This is a hybrid fund with {fund_risk_lower} risk, "
                "investing in a mix of equity and debt instruments. "
            )

        if fund_risk == "High":
            base += (
                "This fund carries a high level of risk and may experience significant "
                "fluctuations in value. It is suitable only for investors with a high risk "
                "tolerance and long-term investment horizon."
            )

        return base