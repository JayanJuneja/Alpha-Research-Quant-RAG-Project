"""
SEC EDGAR API client for downloading real financial filings.

Fetches 10-K, 10-Q, and 8-K filings by ticker symbol or CIK number.
Uses the free EDGAR Full-Text Search API (no API key required).
"""

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from config.logging_config import get_logger
from config.settings import settings

logger = get_logger(__name__)

# Ticker to CIK mapping for common companies
TICKER_CIK_MAP = {
    "AAPL": "0000320193",
    "MSFT": "0000789019",
    "GOOGL": "0001652044",
    "AMZN": "0001018724",
    "NVDA": "0001045810",
    "META": "0001326801",
    "TSLA": "0001318605",
    "JPM": "0000019617",
    "V": "0001403161",
    "JNJ": "0000200406",
    "WMT": "0000104169",
    "PG": "0000080424",
    "MA": "0001141391",
    "UNH": "0000731766",
    "HD": "0000354950",
    "BAC": "0000070858",
    "XOM": "0000034088",
    "PFE": "0000078003",
    "ABBV": "0001551152",
    "KO": "0000021344",
    "COST": "0000909832",
    "MRK": "0000310158",
    "AVGO": "0001649338",
    "PEP": "0000077476",
    "TMO": "0000097745",
    "LLY": "0000059478",
    "CSCO": "0000858877",
    "MCD": "0000063908",
    "ACN": "0001281761",
    "ABT": "0000001800",
    "DHR": "0000313616",
    "TXN": "0000097476",
    "NEE": "0000753308",
    "PM": "0001413329",
    "AMD": "0000002488",
    "INTC": "0000050863",
    "GS": "0000886982",
    "MS": "0000895421",
    "BLK": "0001364742",
}


@dataclass
class FilingInfo:
    """Metadata about a discovered SEC filing."""

    company_name: str
    ticker: str
    cik: str
    filing_type: str
    filing_date: str
    accession_number: str
    document_url: str
    description: str = ""

    @property
    def filename(self) -> str:
        """Generate a clean filename for saving."""
        date_clean = self.filing_date.replace("-", "")
        return f"{self.ticker}_{self.filing_type}_{date_clean}.htm"


class SECEdgarClient:
    """
    Client for the SEC EDGAR API.

    Rate limited to 10 requests/second as per SEC guidelines.
    Uses the EDGAR Full-Text Search System (EFTS) for searching
    and the EDGAR Archives for downloading actual filings.
    """

    SEARCH_URL = "https://efts.sec.gov/LATEST/search-index"
    COMPANY_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
    ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data"

    def __init__(self):
        self.user_agent = settings.sec.user_agent
        self._last_request_time = 0.0
        self._min_interval = 1.0 / settings.sec.rate_limit_per_second

    def _get_headers(self) -> dict[str, str]:
        return {
            "User-Agent": self.user_agent,
            "Accept": "application/json",
        }

    def _rate_limit(self) -> None:
        """Enforce SEC rate limits."""
        elapsed = time.time() - self._last_request_time
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_request_time = time.time()

    def search_filings(
        self,
        ticker: str,
        filing_type: str = "10-K",
        count: int = 5,
    ) -> list[FilingInfo]:
        """
        Search for filings by ticker symbol.

        Args:
            ticker: Company ticker symbol (e.g., "AAPL").
            filing_type: Filing type (10-K, 10-Q, 8-K).
            count: Maximum number of filings to return.

        Returns:
            List of FilingInfo objects.
        """
        ticker = ticker.upper()
        cik = self._resolve_cik(ticker)

        if not cik:
            logger.warning(f"Could not resolve CIK for ticker: {ticker}")
            return []

        logger.info(f"Searching {filing_type} filings for {ticker} (CIK: {cik})")

        try:
            self._rate_limit()
            cik_padded = cik.lstrip("0").zfill(10)
            url = self.COMPANY_URL.format(cik=cik_padded)

            with httpx.Client(timeout=30) as client:
                response = client.get(url, headers=self._get_headers())
                response.raise_for_status()
                data = response.json()

            company_name = data.get("name", ticker)
            filings = data.get("filings", {}).get("recent", {})

            results = []
            forms = filings.get("form", [])
            dates = filings.get("filingDate", [])
            accessions = filings.get("accessionNumber", [])
            primary_docs = filings.get("primaryDocument", [])

            for i in range(min(len(forms), 100)):
                if forms[i] == filing_type and len(results) < count:
                    accession_clean = accessions[i].replace("-", "")
                    doc_url = (
                        f"{self.ARCHIVE_URL}/{cik_padded}/{accession_clean}"
                        f"/{primary_docs[i]}"
                    )

                    results.append(
                        FilingInfo(
                            company_name=company_name,
                            ticker=ticker,
                            cik=cik,
                            filing_type=filing_type,
                            filing_date=dates[i],
                            accession_number=accessions[i],
                            document_url=doc_url,
                        )
                    )

            logger.info(f"Found {len(results)} {filing_type} filings for {ticker}")
            return results

        except Exception as e:
            logger.error(f"Failed to search filings for {ticker}: {e}")
            return []

    def download_filing(
        self,
        filing: FilingInfo,
        save_dir: Path | None = None,
    ) -> Path | None:
        """
        Download a filing document.

        Args:
            filing: FilingInfo object with document URL.
            save_dir: Directory to save the file.

        Returns:
            Path to the downloaded file, or None on failure.
        """
        save_dir = save_dir or settings.paths.upload_dir
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / filing.filename

        if save_path.exists():
            logger.info(f"Filing already downloaded: {save_path}")
            return save_path

        try:
            self._rate_limit()
            logger.info(f"Downloading: {filing.document_url}")

            with httpx.Client(timeout=60) as client:
                response = client.get(
                    filing.document_url,
                    headers=self._get_headers(),
                    follow_redirects=True,
                )
                response.raise_for_status()

            save_path.write_bytes(response.content)
            logger.info(f"Saved filing: {save_path} ({len(response.content)} bytes)")
            return save_path

        except Exception as e:
            logger.error(f"Failed to download filing: {e}")
            return None

    def _resolve_cik(self, ticker: str) -> str:
        """Resolve a ticker symbol to a CIK number."""
        # Check local mapping first
        if ticker in TICKER_CIK_MAP:
            return TICKER_CIK_MAP[ticker]

        # Try EDGAR company search
        try:
            self._rate_limit()
            url = f"https://efts.sec.gov/LATEST/search-index?q=%22{ticker}%22&dateRange=custom&startdt=2020-01-01&forms=10-K"

            with httpx.Client(timeout=30) as client:
                response = client.get(url, headers=self._get_headers())
                if response.status_code == 200:
                    data = response.json()
                    hits = data.get("hits", {}).get("hits", [])
                    if hits:
                        entity_name = hits[0].get("_source", {}).get("entity_name", "")
                        # Try to extract CIK from the hit
                        cik = hits[0].get("_source", {}).get("file_num", "")
                        if cik:
                            return cik
        except Exception:
            pass

        return ""

    def get_available_tickers(self) -> list[str]:
        """Get list of tickers with known CIK mappings."""
        return sorted(TICKER_CIK_MAP.keys())
