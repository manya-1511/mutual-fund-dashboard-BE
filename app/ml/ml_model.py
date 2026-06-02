import os
import pickle
import numpy as np


class MLScorer:
    """
    ML-based fund scorer using a pre-trained XGBoost model.

    Improvements over original:
    - Extended feature set with derived metrics (calmar ratio, risk-adjusted sharpe)
    - Confidence score is multi-factor: data completeness + sharpe strength + vol penalty
    - Graceful fallback when model is not loaded
    - Feature names stored for forward-compatibility
    """

    FEATURE_NAMES = [
        "cagr_3y",
        "volatility",
        "sharpe_ratio",
        "max_drawdown",
        "calmar_ratio",
        "risk_adjusted_sharpe",
    ]

    def __init__(self, model_path: str = None):
        if model_path is None:
            model_path = os.path.join(os.path.dirname(__file__), "ml_model.pkl")

        self.model = None
        self.model_path = model_path

        if os.path.exists(model_path):
            try:
                with open(model_path, "rb") as f:
                    self.model = pickle.load(f)
            except Exception as e:
                print(f"⚠️ Failed to load ML model: {e}")

    def is_ready(self) -> bool:
        return self.model is not None

    def _build_features(self, fund_metrics: dict) -> np.ndarray:
        """
        Build enriched feature vector from fund metrics.

        Adds derived features:
        - calmar_ratio: CAGR / max_drawdown (return per unit of worst loss)
        - risk_adjusted_sharpe: sharpe dampened by volatility level
        """
        cagr_3y     = fund_metrics.get("cagr_3y") or 0.0
        volatility  = fund_metrics.get("volatility") or 0.0
        sharpe      = fund_metrics.get("sharpe_ratio") or 0.0
        drawdown    = fund_metrics.get("max_drawdown") or 0.0

        
        calmar_ratio        = cagr_3y / abs(drawdown) if drawdown != 0 else 0.0
        risk_adjusted_sharpe = sharpe / (1.0 + volatility / 100.0)

        return np.array([[
            cagr_3y,
            volatility,
            sharpe,
            drawdown,
            calmar_ratio,
            risk_adjusted_sharpe,
        ]])

    def predict_score(self, fund_metrics: dict) -> float:
        """
        Predict 1Y forward return using ML model.

        Returns 0.0 if model not loaded.
        """
        if not self.is_ready():
            return 0.0

        try:
            features = self._build_features(fund_metrics)
            prediction = self.model.predict(features)[0]
            return round(float(prediction), 2)
        except Exception:
            return 0.0

    def confidence(self, fund_metrics: dict) -> float:
        """
        Multi-factor confidence score between 0.0 and 1.0.

        Components:
        1. data_completeness  (30%) — how many key fields are present and non-zero
        2. sharpe_strength     (40%) — normalized sharpe (0 → 0, 2.5+ → 1)
        3. vol_stability       (30%) — inverse volatility penalty (0% vol → 1, 50%+ → 0)

        Old formula was:  (sharpe/2) - (volatility/50)
        Problem: sharpe=1.0, vol=30 → 0.5 - 0.6 = -0.1 → clipped to 0
        New formula handles this correctly for real-world fund data.
        """
        if not self.is_ready():
            return 0.0

        cagr_3y    = fund_metrics.get("cagr_3y")
        volatility = fund_metrics.get("volatility")
        sharpe     = fund_metrics.get("sharpe_ratio")
        drawdown   = fund_metrics.get("max_drawdown")

        
        fields = [cagr_3y, volatility, sharpe, drawdown]
        present = sum(1 for f in fields if f is not None and f != 0)
        data_completeness = present / len(fields)  
    
        sharpe_val = sharpe if sharpe is not None else 0.0
        sharpe_strength = min(max(sharpe_val / 2.5, 0.0), 1.0)

        vol_val = volatility if volatility is not None else 0.0
        vol_stability = max(0.0, 1.0 - vol_val / 50.0)

        raw = (
            0.30 * data_completeness +
            0.40 * sharpe_strength +
            0.30 * vol_stability
        )

        return round(min(max(raw, 0.0), 1.0), 2)