import os
import pickle
from datetime import datetime
from typing import Dict, Optional

import pandas as pd
import requests

from app.config import get_settings


class AMFIDataIngestion:
    """
    Fetches and caches mutual fund data from AMFI (NAVAll.txt) and mfapi.in.
    All operations are synchronous. Caching minimises repeated network calls.
    """

    def __init__(self):
        self.settings = get_settings()
        os.makedirs(self.settings.AMFI_CACHE_PATH, exist_ok=True)

        self.cache_file = os.path.join(self.settings.AMFI_CACHE_PATH, "amfi_data.pkl")
        self.last_fetch_file = os.path.join(self.settings.AMFI_CACHE_PATH, "last_fetch.txt")
        self.nav_cache_path = os.path.join(self.settings.AMFI_CACHE_PATH, "nav_history")

        os.makedirs(self.nav_cache_path, exist_ok=True)
        self.headers = {"User-Agent": "AI-MutualFund-Engine/1.0"}

    def should_refresh(self) -> bool:
        if not os.path.exists(self.last_fetch_file):
            return True
        try:
            with open(self.last_fetch_file, "r") as f:
                last_fetch = datetime.fromisoformat(f.read().strip())
            hours_elapsed = (datetime.now() - last_fetch).total_seconds() / 3600
            return hours_elapsed >= self.settings.DATA_REFRESH_HOURS
        except (ValueError, OSError):
            return True

    def fetch_nav_data(self) -> pd.DataFrame:
        response = requests.get(self.settings.AMFI_NAV_URL, headers=self.headers, timeout=30)
        response.raise_for_status()

        rows = []
        current_amc = None

        for line in response.text.splitlines():
            line = line.strip()
            if not line:
                continue
            if ";" not in line:
                current_amc = line
                continue

            parts = line.split(";")
            if len(parts) < 6:
                continue

            scheme_code, _, _, scheme_name, nav, date = parts[:6]
            if not scheme_code.isdigit():
                continue

            try:
                nav_value = float(nav)
                date_value = pd.to_datetime(date, format="%d-%b-%Y", errors="coerce")
            except (ValueError, TypeError):
                continue

            if pd.isna(date_value):
                continue

            rows.append({
                "scheme_code": scheme_code,
                "scheme_name": scheme_name.strip(),
                "amc_name": current_amc,
                "nav": nav_value,
                "date": date_value,
            })

        df = pd.DataFrame(rows)
        return df.drop_duplicates(subset=["scheme_code", "date"], keep="last")

    def fetch_historical_nav(self, scheme_code: str) -> pd.DataFrame:
        cache_file = os.path.join(self.nav_cache_path, f"{scheme_code}.pkl")

        if os.path.exists(cache_file):
            try:
                with open(cache_file, "rb") as f:
                    cached = pickle.load(f)
                if (datetime.now() - cached["fetched_at"]).total_seconds() < 86400:
                    return cached["data"]
            except (pickle.UnpicklingError, KeyError, OSError):
                pass

        try:
            response = requests.get(f"https://api.mfapi.in/mf/{scheme_code}", timeout=15)
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError):
            return pd.DataFrame()

        if "data" not in payload or not payload["data"]:
            return pd.DataFrame()

        rows = []
        for item in payload["data"]:
            try:
                rows.append({
                    "date": pd.to_datetime(item["date"], format="%d-%m-%Y"),
                    "nav": float(item["nav"]),
                })
            except (KeyError, ValueError, TypeError):
                continue

        df = pd.DataFrame(rows)
        if df.empty:
            return df

        df = df.sort_values("date").reset_index(drop=True)

        try:
            with open(cache_file, "wb") as f:
                pickle.dump({"fetched_at": datetime.now(), "data": df}, f)
        except OSError:
            pass

        return df

    def categorize_scheme(self, scheme_name: str) -> str:
        name = scheme_name.lower()

        if "equity" in name:
            if "large cap" in name or "bluechip" in name:
                return "Equity - Large Cap"
            if "mid cap" in name:
                return "Equity - Mid Cap"
            if "small cap" in name:
                return "Equity - Small Cap"
            if "multi cap" in name or "flexi cap" in name:
                return "Equity - Multi Cap"
            return "Equity - Other"

        if any(k in name for k in ["debt", "bond", "income"]):
            return "Debt"
        if any(k in name for k in ["hybrid", "balanced"]):
            return "Hybrid"
        if any(k in name for k in ["liquid", "money market"]):
            return "Liquid"
        if "elss" in name or "tax" in name:
            return "ELSS"

        return "Other"

    def load_or_fetch_data(self, force_refresh: bool = False) -> pd.DataFrame:
        if not force_refresh and os.path.exists(self.cache_file) and not self.should_refresh():
            try:
                with open(self.cache_file, "rb") as f:
                    return pickle.load(f)
            except (pickle.UnpicklingError, OSError):
                pass

        df = self.fetch_nav_data()
        if df.empty:
            return df

        df["category"] = df["scheme_name"].apply(self.categorize_scheme)

        try:
            with open(self.cache_file, "wb") as f:
                pickle.dump(df, f)
            with open(self.last_fetch_file, "w") as f:
                f.write(datetime.now().isoformat())
        except OSError:
            pass

        return df

    def get_scheme_details(self, scheme_code: str) -> Optional[Dict]:
        df = self.load_or_fetch_data()
        if df.empty:
            return None
        rows = df[df["scheme_code"] == scheme_code]
        if rows.empty:
            return None
        return rows.iloc[0].to_dict()