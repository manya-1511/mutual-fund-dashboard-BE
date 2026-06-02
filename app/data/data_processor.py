from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from app.data.amfi_ingestion import AMFIDataIngestion


class DataProcessor:
    """
    Calculates performance metrics (CAGR, volatility, Sharpe, max drawdown)
    from historical NAV data. Supports time ranges: 6M, 1Y, 3Y, MAX.
    """

    def __init__(self):
        self.ingestion = AMFIDataIngestion()

    def filter_nav_by_range(self, nav_history: pd.DataFrame, range_key: str) -> pd.DataFrame:
        if nav_history is None or nav_history.empty:
            return nav_history

        nav_history = nav_history.sort_values("date")

        if range_key == "MAX":
            return nav_history

        range_to_days = {"6M": 182, "1Y": 365, "3Y": 1095}
        days = range_to_days.get(range_key, 1095)
        cutoff = nav_history["date"].iloc[-1] - pd.Timedelta(days=days)
        return nav_history[nav_history["date"] >= cutoff]

    def downsample_nav(self, nav_history: pd.DataFrame) -> pd.DataFrame:
        if nav_history is None or nav_history.empty:
            return nav_history

        nav_history = nav_history.sort_values("date")
        nav_history["week"] = nav_history["date"].dt.to_period("W")

        downsampled = (
            nav_history
            .groupby("week", as_index=False)
            .last()
            .drop(columns=["week"])
        )

        return downsampled

    def calculate_cagr(self, nav_history: pd.DataFrame, years: float) -> Optional[float]:
        if nav_history is None or nav_history.empty or len(nav_history) < 30:
            return None

        nav_history = nav_history.sort_values("date")
        days_required = int(years * 365)
        available_days = (nav_history["date"].iloc[-1] - nav_history["date"].iloc[0]).days

        if available_days < (days_required - int(days_required * 0.25)):
            return None

        start_nav = nav_history.iloc[0]["nav"]
        end_nav = nav_history.iloc[-1]["nav"]

        if start_nav <= 0 or end_nav <= 0:
            return None

        actual_years = available_days / 365.25
        if actual_years <= 0:
            return None

        if years <= 0.5:
            simple_return = ((end_nav / start_nav) - 1) * 100
            return round(simple_return / actual_years, 2)

        cagr = (((end_nav / start_nav) ** (1 / actual_years)) - 1) * 100
        return round(cagr, 2)

    def calculate_volatility(self, nav_history: pd.DataFrame) -> float:
        if nav_history is None or len(nav_history) < 10:
            return 0.0
        returns = nav_history["nav"].pct_change().dropna()
        if returns.empty:
            return 0.0
        return round(returns.std() * np.sqrt(252) * 100, 2)

    def calculate_max_drawdown(self, nav_history: pd.DataFrame) -> float:
        if nav_history is None or nav_history.empty:
            return 0.0
        nav_history = nav_history.sort_values("date")
        returns = nav_history["nav"].pct_change().fillna(0)
        cumulative = (1 + returns).cumprod()
        peak = cumulative.cummax()
        drawdown = (cumulative - peak) / peak
        return round(abs(drawdown.min()) * 100, 2)

    def calculate_sharpe_ratio(
        self, nav_history: pd.DataFrame, risk_free_rate: float = 0.06
    ) -> Optional[float]:
        if nav_history is None or len(nav_history) < 30:
            return None

        returns = nav_history["nav"].pct_change().dropna()
        if returns.empty:
            return None

        available_days = (nav_history["date"].iloc[-1] - nav_history["date"].iloc[0]).days
        if available_days < 30:
            return None

        years = available_days / 365.25
        start_nav = nav_history["nav"].iloc[0]
        end_nav = nav_history["nav"].iloc[-1]

        if start_nav <= 0:
            return None

        annual_return = ((end_nav / start_nav) ** (1 / years)) - 1
        annual_vol = returns.std() * np.sqrt(252)

        if annual_vol <= 0:
            return None

        return round((annual_return - risk_free_rate) / annual_vol, 2)

    def enrich_scheme_with_metrics(
        self, scheme_code: str, nav_range: str = "3Y"
    ) -> Optional[Dict]:
        scheme_info = self.ingestion.get_scheme_details(scheme_code)
        if not scheme_info:
            return None

        full_nav_history = self.ingestion.fetch_historical_nav(scheme_code)
        if full_nav_history is None or len(full_nav_history) < 10:
            return None

        nav_history = self.filter_nav_by_range(full_nav_history, nav_range)
        if nav_history is None or nav_history.empty:
            return None

        nav_for_metrics = nav_history.copy()
        if nav_range in ("3Y", "MAX"):
            nav_for_metrics = self.downsample_nav(nav_for_metrics)

        range_to_years = {"6M": 0.5, "1Y": 1.0, "3Y": 3.0, "MAX": None}
        cagr_years = range_to_years.get(nav_range, 3.0)

        if cagr_years is not None:
            cagr_selected = self.calculate_cagr(nav_for_metrics, cagr_years)
        else:
            cagr_selected = self.calculate_cagr(nav_for_metrics, 3.0)

        full_nav_1y = self.filter_nav_by_range(full_nav_history, "1Y")
        full_nav_3y = self.filter_nav_by_range(full_nav_history, "3Y")

        return {
            "scheme_code": scheme_code,
            "scheme_name": scheme_info["scheme_name"],
            "amc_name": scheme_info["amc_name"],
            "category": scheme_info["category"],
            "nav_current": scheme_info["nav"],
            "cagr_6m": self.calculate_cagr(
                self.filter_nav_by_range(full_nav_history, "6M"), 0.5
            ) if nav_range != "6M" else cagr_selected,
            "cagr_1y": self.calculate_cagr(full_nav_1y, 1.0),
            "cagr_3y": self.calculate_cagr(self.downsample_nav(full_nav_3y), 3.0),
            "volatility": self.calculate_volatility(nav_for_metrics),
            "sharpe_ratio": self.calculate_sharpe_ratio(nav_for_metrics),
            "max_drawdown": self.calculate_max_drawdown(nav_for_metrics),
            "expense_ratio": scheme_info.get("expense_ratio"),
            "aum": scheme_info.get("aum"),
            "nav_history": nav_history.to_dict("records"),
        }

    def get_eligible_schemes(self, category_filter: Optional[List[str]] = None) -> List[str]:
        df = self.ingestion.load_or_fetch_data()
        if df is None or df.empty:
            return []
        if category_filter:
            df = df[df["category"].isin(category_filter)]
        df = df.drop_duplicates(subset=["scheme_name"])
        return df["scheme_code"].tolist()