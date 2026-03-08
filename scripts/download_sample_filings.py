"""
Download sample SEC filings for demonstration and testing.

Usage: python scripts/download_sample_filings.py
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_sources.sec_edgar import SECEdgarClient


SAMPLE_TICKERS = [
    ("AAPL", "10-K", 1),
    ("MSFT", "10-K", 1),
    ("NVDA", "10-Q", 1),
]


def main():
    client = SECEdgarClient()
    save_dir = Path("data/sample_docs")
    save_dir.mkdir(parents=True, exist_ok=True)

    print("📥 Downloading sample SEC filings...\n")

    for ticker, filing_type, count in SAMPLE_TICKERS:
        print(f"  Searching {ticker} {filing_type}...")
        filings = client.search_filings(ticker, filing_type, count)

        for filing in filings:
            print(f"  📄 {filing.company_name} - {filing.filing_type} ({filing.filing_date})")
            path = client.download_filing(filing, save_dir)
            if path:
                print(f"     ✅ Saved: {path}")
            else:
                print(f"     ❌ Download failed")

        print()

    print(f"✅ Done. Files saved to {save_dir}/")


if __name__ == "__main__":
    main()
