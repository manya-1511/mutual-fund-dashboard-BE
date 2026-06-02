from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class RiskAppetite(str, Enum):
    LOW = "Low"
    MODERATE = "Moderate"
    HIGH = "High"


class UserInput(BaseModel):
    age: int = Field(..., ge=18, le=100)
    salary: float = Field(..., gt=0)
    investment_amount: float = Field(..., gt=0)
    investment_term: int = Field(..., ge=1, le=30)
    investment_goal: str = Field(..., min_length=3)
    risk_appetite: RiskAppetite

    @field_validator("investment_amount", mode="after")
    @classmethod
    def validate_investment_amount(cls, v, info):
        salary = info.data.get("salary")
        if salary and v > salary * 12 * 10:
            raise ValueError("Investment amount seems unrealistic compared to salary")
        return v


class FundMetrics(BaseModel):
    scheme_code: str
    scheme_name: str
    amc_name: str
    category: str
    nav_current: float
    cagr_6m: Optional[float] = None
    cagr_1y: Optional[float] = None
    cagr_3y: Optional[float] = None
    volatility: float
    sharpe_ratio: Optional[float] = None
    max_drawdown: float
    expense_ratio: Optional[float] = None
    aum: Optional[float] = None


class SentimentScore(BaseModel):
    fund_scheme_code: str
    amc_name: str
    sentiment_score: float = Field(..., ge=-1, le=1)
    news_count: int
    latest_news: List[str]


class RecommendationReason(BaseModel):
    factor: str
    explanation: str


class FundRecommendation(BaseModel):
    rank: int
    scheme_code: str
    scheme_name: str
    amc_name: str
    category: str
    score: float
    metrics: FundMetrics
    reasoning: List[RecommendationReason]
    risk_disclosure: str
    sentiment: Optional[SentimentScore] = None
    suitable_for: str


class RecommendationResponse(BaseModel):
    recommendations: List[FundRecommendation]
    user_profile_summary: str
    disclaimer: str


class NAVHistoryPoint(BaseModel):
    date: str
    nav: float


class FundDetailResponse(BaseModel):
    fund: FundMetrics
    nav_history: List[NAVHistoryPoint]
    sentiment: Optional[SentimentScore] = None
    risk_analysis: dict
    suitability_analysis: str
    performance_comparison: dict


class PortfolioFund(BaseModel):
    fund_name: str
    scheme_code: Optional[str] = None
    fund_type: str  # "Equity" | "Debt" | "Hybrid"
    total_invested: float
    current_value: float
    total_units: float
    live_nav: float
    avg_cost_nav: float


class PortfolioAnalysisRequest(BaseModel):
    funds: List[PortfolioFund]
    total_invested: float
    total_current_value: float
    pnl: float
    pnl_percentage: float


class FundSuggestion(BaseModel):
    fund_name: str
    issue: str
    suggestion: str
    priority: str  # "high" | "medium" | "low"


class AllocationAnalysis(BaseModel):
    equity_pct: float
    debt_pct: float
    hybrid_pct: float
    verdict: str
    recommendation: str


class PortfolioAnalysisResponse(BaseModel):
    overall_score: float
    overall_verdict: str
    summary: str
    allocation_analysis: AllocationAnalysis
    strengths: List[str]
    concerns: List[str]
    fund_suggestions: List[FundSuggestion]
    action_items: List[str]
    disclaimer: str