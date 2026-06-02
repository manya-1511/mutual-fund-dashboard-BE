import traceback
from typing import List

from fastapi import APIRouter, BackgroundTasks, HTTPException, Response, status

from app.data.data_processor import DataProcessor
from app.ml.risk_calculator import RiskCalculator
from app.ml.scoring_engine import ScoringEngine
from app.models import (
    FundDetailResponse,
    FundMetrics,
    FundRecommendation,
    NAVHistoryPoint,
    RecommendationReason,
    RecommendationResponse,
    SentimentScore,
    UserInput,
)
from app.portfolio_analyser import PortfolioAnalysisRequest, PortfolioAnalysisResponse, analyze_portfolio_logic
from app.rag.explainer import RAGExplainer
from app.sentiment.analyzer import SentimentAnalyzer

router = APIRouter(tags=["Recommendations"])

_scoring_engine: ScoringEngine = None
_risk_calculator: RiskCalculator = None
_sentiment_analyzer: SentimentAnalyzer = None
_rag_explainer: RAGExplainer = None
_data_processor: DataProcessor = None


def get_scoring_engine() -> ScoringEngine:
    global _scoring_engine
    if _scoring_engine is None:
        _scoring_engine = ScoringEngine()
    return _scoring_engine


def get_risk_calculator() -> RiskCalculator:
    global _risk_calculator
    if _risk_calculator is None:
        _risk_calculator = RiskCalculator()
    return _risk_calculator


def get_sentiment_analyzer() -> SentimentAnalyzer:
    global _sentiment_analyzer
    if _sentiment_analyzer is None:
        _sentiment_analyzer = SentimentAnalyzer()
    return _sentiment_analyzer


def get_rag_explainer() -> RAGExplainer:
    global _rag_explainer
    if _rag_explainer is None:
        _rag_explainer = RAGExplainer()
    return _rag_explainer


def get_data_processor() -> DataProcessor:
    global _data_processor
    if _data_processor is None:
        _data_processor = DataProcessor()
    return _data_processor


def _build_rag_background(funds: List[dict]):
    try:
        explainer = get_rag_explainer()
        if not explainer.vector_store:
            explainer.build_vector_store(funds_list=funds, force_rebuild=False)
    except Exception:
        pass


@router.options("/recommend")
async def options_recommend():
    return Response(status_code=status.HTTP_200_OK)


@router.post("/recommend", response_model=RecommendationResponse)
async def get_recommendations(user_input: UserInput, background_tasks: BackgroundTasks):
    """
    Generate top 3 personalised fund recommendations based on user's risk profile,
    investment horizon, and goals.
    """
    try:
        scoring_engine = get_scoring_engine()
        risk_calculator = get_risk_calculator()
        rag_explainer = get_rag_explainer()

        top_funds = await scoring_engine.get_top_funds(user_input, top_n=3)

        if not top_funds:
            raise HTTPException(
                status_code=404,
                detail="No suitable funds found for your profile",
            )

        background_tasks.add_task(_build_rag_background, top_funds)

        recommendations = []

        for rank, fund in enumerate(top_funds, start=1):
            user_profile = {
                "risk_appetite": user_input.risk_appetite.value,
                "investment_term": user_input.investment_term,
                "investment_goal": user_input.investment_goal,
            }

            try:
                suitable_for = rag_explainer.explain_fund_suitability(fund, user_profile)
            except Exception:
                suitable_for = (
                    f"This {fund['category']} fund aligns with your "
                    f"{user_input.risk_appetite.value.lower()} risk profile "
                    f"and {user_input.investment_term}-year horizon."
                )

            fund_risk = risk_calculator.assess_fund_risk(
                fund["volatility"], fund["max_drawdown"], fund["category"]
            )
            risk_disclosure = risk_calculator.get_risk_disclosure(fund["category"], fund_risk)

            reasoning = [
                RecommendationReason(**r)
                for r in scoring_engine.explain_score_components(fund, user_input)
            ]

            metrics = FundMetrics(
                scheme_code=fund["scheme_code"],
                scheme_name=fund["scheme_name"],
                amc_name=fund["amc_name"],
                category=fund["category"],
                nav_current=fund["nav_current"],
                cagr_1y=fund.get("cagr_1y"),
                cagr_3y=fund.get("cagr_3y"),
                volatility=fund["volatility"],
                sharpe_ratio=fund.get("sharpe_ratio"),
                max_drawdown=fund["max_drawdown"],
                expense_ratio=fund.get("expense_ratio"),
                aum=fund.get("aum"),
            )

            recommendations.append(
                FundRecommendation(
                    rank=rank,
                    scheme_code=fund["scheme_code"],
                    scheme_name=fund["scheme_name"],
                    amc_name=fund["amc_name"],
                    category=fund["category"],
                    score=fund["score"],
                    metrics=metrics,
                    reasoning=reasoning,
                    risk_disclosure=risk_disclosure,
                    sentiment=None,  # populated asynchronously by background task
                    suitable_for=suitable_for,
                )
            )

        profile_summary = (
            f"Based on your profile (Age: {user_input.age}, "
            f"Risk: {user_input.risk_appetite.value}, "
            f"Horizon: {user_input.investment_term} years, "
            f"Goal: {user_input.investment_goal}), "
            "we recommend funds aligned with your risk tolerance and goals."
        )

        disclaimer = (
            "Mutual fund investments are subject to market risks. "
            "Please read all scheme-related documents carefully before investing. "
            "Past performance is not indicative of future returns."
        )

        return RecommendationResponse(
            recommendations=recommendations,
            user_profile_summary=profile_summary,
            disclaimer=disclaimer,
        )

    except HTTPException:
        raise
    except Exception:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Error generating recommendations. Please try again.")


@router.get("/fund/{scheme_code}", response_model=FundDetailResponse)
async def get_fund_details(scheme_code: str, nav_range: str = "3Y"):
    """
    Retrieve detailed information for a specific fund including historical NAV,
    risk metrics, and suitability analysis.
    """
    try:
        data_processor = get_data_processor()
        sentiment_analyzer = get_sentiment_analyzer()
        rag_explainer = get_rag_explainer()

        fund = data_processor.enrich_scheme_with_metrics(scheme_code, nav_range=nav_range)

        if not fund:
            raise HTTPException(
                status_code=404,
                detail=f"Fund with scheme code {scheme_code} not found",
            )

        sentiment = None
        try:
            sentiment_data = sentiment_analyzer.analyze_fund_sentiment(
                fund["scheme_name"], fund["amc_name"]
            )
            sentiment = SentimentScore(
                fund_scheme_code=fund["scheme_code"],
                amc_name=fund["amc_name"],
                sentiment_score=sentiment_data["sentiment_score"],
                news_count=sentiment_data["news_count"],
                latest_news=sentiment_data["latest_news"],
            )
        except Exception:
            pass

        try:
            risk_analysis = rag_explainer.generate_risk_analysis(fund)
        except Exception:
            risk_analysis = {"risk_level": "Moderate", "overall_assessment": "Risk analysis unavailable"}

        metrics = FundMetrics(
            scheme_code=fund["scheme_code"],
            scheme_name=fund["scheme_name"],
            amc_name=fund["amc_name"],
            category=fund["category"],
            nav_current=fund["nav_current"],
            cagr_6m=fund.get("cagr_6m"),
            cagr_1y=fund.get("cagr_1y"),
            cagr_3y=fund.get("cagr_3y"),
            volatility=fund["volatility"],
            sharpe_ratio=fund.get("sharpe_ratio"),
            max_drawdown=fund["max_drawdown"],
            expense_ratio=fund.get("expense_ratio"),
            aum=fund.get("aum"),
        )

        nav_history = [
            NAVHistoryPoint(date=str(item["date"]), nav=float(item["nav"]))
            for item in fund.get("nav_history", [])
       ]

        return FundDetailResponse(
            fund=metrics,
            nav_history=nav_history,
            sentiment=sentiment,
            risk_analysis=risk_analysis,
            suitability_analysis=risk_analysis.get("overall_assessment", ""),
            performance_comparison={},
        )

    except HTTPException:
        raise
    except Exception:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Error fetching fund details. Please try again.")


@router.post("/analyze-portfolio", response_model=PortfolioAnalysisResponse)
async def analyze_portfolio(req: PortfolioAnalysisRequest):
    """
    Analyse a user's mutual fund portfolio and return scoring, allocation breakdown,
    strengths, concerns, and prioritised action items.
    """
    try:
        return analyze_portfolio_logic(req)
    except Exception:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Error analyzing portfolio. Please try again.")


@router.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "Mutual Fund Recommender API",
        "version": "1.0.0",
    }