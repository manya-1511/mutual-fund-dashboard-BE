from typing import Dict, List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentBuilder:
    """
    Builds structured text documents from fund metrics for RAG vector embedding.
    """

    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
        )

    def create_fund_document(self, fund_metrics: Dict) -> str:
        parts = []

        parts.append("Fund Overview")
        parts.append(f"Fund Name: {fund_metrics.get('scheme_name', 'N/A')}")
        parts.append(f"AMC: {fund_metrics.get('amc_name', 'N/A')}")
        parts.append(f"Category: {fund_metrics.get('category', 'N/A')}")
        parts.append(f"Scheme Code: {fund_metrics.get('scheme_code', 'N/A')}")

        parts.append("\nPerformance Metrics")
        nav = fund_metrics.get("nav_current")
        if nav is not None:
            parts.append(f"Current NAV: ₹{nav:.2f}")

        for label, key in [("1-Year CAGR", "cagr_1y"), ("3-Year CAGR", "cagr_3y")]:
            value = fund_metrics.get(key)
            if value is not None:
                parts.append(f"{label}: {value:.2f}%")

        parts.append("\nRisk Metrics")
        volatility = fund_metrics.get("volatility")
        max_drawdown = fund_metrics.get("max_drawdown")
        sharpe = fund_metrics.get("sharpe_ratio")

        if volatility is not None:
            parts.append(f"Volatility: {volatility:.2f}%")
        if max_drawdown is not None:
            parts.append(f"Maximum Drawdown: {max_drawdown:.2f}%")
        if sharpe is not None:
            parts.append(f"Sharpe Ratio: {sharpe:.2f}")

        parts.append("\nSuitability Assessment")
        category_lower = (fund_metrics.get("category") or "").lower()

        if "equity" in category_lower and volatility is not None:
            if volatility < 15:
                parts.append(
                    "Suitable for investors with moderate to high risk appetite "
                    "and long-term investment horizon (5+ years)."
                )
            elif volatility < 20:
                parts.append(
                    "Suitable for high risk appetite investors with a "
                    "long-term investment horizon (7+ years)."
                )
            else:
                parts.append(
                    "High-risk equity fund suitable only for aggressive investors "
                    "with a very long-term horizon (10+ years)."
                )
        elif "debt" in category_lower or "liquid" in category_lower:
            parts.append(
                "Suitable for conservative investors seeking capital preservation and stable returns."
            )
        elif "hybrid" in category_lower:
            parts.append(
                "Suitable for moderate risk investors seeking a balance "
                "between equity growth and debt stability."
            )

        parts.append("\nKey Investment Considerations")
        cagr_3y = fund_metrics.get("cagr_3y")
        if cagr_3y and cagr_3y > 15:
            parts.append("- Demonstrates strong long-term wealth creation potential.")
        if volatility is not None and volatility > 20:
            parts.append("- Higher volatility requires tolerance for market fluctuations.")
        if sharpe is not None and sharpe > 1:
            parts.append("- Strong risk-adjusted returns indicate efficient fund management.")

        return "\n".join(parts)

    def build_documents_for_embedding(self, funds_list: List[Dict]) -> List[Document]:
        documents = []
        for fund in funds_list:
            doc = Document(
                page_content=self.create_fund_document(fund),
                metadata={
                    "scheme_code": fund.get("scheme_code"),
                    "scheme_name": fund.get("scheme_name"),
                    "category": fund.get("category"),
                    "amc_name": fund.get("amc_name"),
                },
            )
            documents.append(doc)
        return self.text_splitter.split_documents(documents)

    def create_investment_guide(self, risk_appetite: str, investment_term: int) -> str:
        parts = [
            f"Investment Guide for {risk_appetite} Risk Investors",
            f"Recommended Investment Horizon: {investment_term} years\n",
        ]

        if risk_appetite == "Low":
            parts.extend([
                "Strategy Overview:",
                "- Focus on capital preservation and liquidity",
                "- Allocate primarily to debt and liquid funds",
                "- Limited equity exposure for longer horizons",
                "- Expected returns: approximately 6–9% annually",
                "- Volatility tolerance: Low (< 8%)",
            ])
        elif risk_appetite == "Moderate":
            parts.extend([
                "Strategy Overview:",
                "- Balance growth with stability",
                "- Mix equity and debt based on investment horizon",
                "- Prefer large-cap and diversified equity funds",
                "- Expected returns: approximately 10–14% annually",
                "- Volatility tolerance: Moderate (8–15%)",
            ])
        else:
            parts.extend([
                "Strategy Overview:",
                "- Focus on long-term wealth creation",
                "- Predominantly equity-oriented allocation",
                "- Diversify across market capitalizations",
                "- Expected returns: approximately 14–18% annually",
                "- Volatility tolerance: High (15–25%)",
            ])

        return "\n".join(parts)