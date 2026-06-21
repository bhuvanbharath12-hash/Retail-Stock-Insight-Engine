"""
Model Context Protocol (MCP) Server for Data Ingestion
Course: Kaggle AI Agents Intensive Vibe Coding Capstone Project
Track: Business Track - Retail Stock Insight Engine

This server acts as an MCP server providing tools to ingest news and historical prices
using the Yahoo Finance API (yfinance). It supports both direct execution and MCP-compliant 
Stdio transport protocols for seamless multi-agent integration.
"""

import sys
import json
import logging
from datetime import datetime
import yfinance as yf

# Configure logging to stderr so it does not interfere with MCP stdout communication
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    stream=sys.stderr
)
logger = logging.getLogger("mcp_server")

# Use fastmcp from mcp SDK if available, otherwise fallback gracefully
try:
    from mcp.server.fastmcp import FastMCP
    mcp = FastMCP("Retail Stock Insight Server")
    logger.info("FastMCP initialized successfully.")
except ImportError:
    mcp = None
    logger.warning("mcp SDK not installed. Running mcp_server in fallback library mode.")

def get_stock_news(ticker: str) -> str:
    """
    Ingests the 5 most recent news headlines and summaries for a given stock ticker.
    This serves as the raw intelligence input for the Sentiment Analyst agent.
    
    Args:
        ticker (str): The stock symbol (e.g., 'AAPL', 'NVDA', 'TSLA').
        
    Returns:
        str: JSON formatted string containing the top 5 news articles.
    """
    logger.info(f"Fetching recent news for ticker: {ticker.upper()}")
    try:
        stock = yf.Ticker(ticker)
        # yfinance news returns a list of dictionaries containing news metadata
        raw_news = stock.news
        
        if not raw_news:
            logger.warning(f"No news found for ticker {ticker}.")
            return json.dumps({"status": "error", "message": f"No news found for {ticker.upper()}"})
            
        processed_news = []
        # Get up to 5 articles
        for article in raw_news[:5]:
            # Handle timestamps gracefully
            pub_time = article.get("providerPublishTime", 0)
            date_str = datetime.fromtimestamp(pub_time).strftime('%Y-%m-%d %H:%M:%S') if pub_time else "Unknown Date"
            
            processed_news.append({
                "title": article.get("title", "No Title"),
                "publisher": article.get("publisher", "Unknown Publisher"),
                "published_at": date_str,
                "link": article.get("link", ""),
                "summary": article.get("summary", "No summary available.")
            })
            
        return json.dumps({
            "ticker": ticker.upper(),
            "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "news": processed_news
        }, indent=2)
        
    except Exception as e:
        logger.error(f"Error fetching news for {ticker}: {str(e)}")
        return json.dumps({"status": "error", "message": f"Exception occurred: {str(e)}"})

def get_price_history(ticker: str) -> str:
    """
    Downloads the last 6 months of daily closing prices for a given stock ticker.
    This serves as the statistical data pipeline for the Quant agent's technical analysis.
    
    Args:
        ticker (str): The stock symbol (e.g., 'AAPL', 'NVDA', 'TSLA').
        
    Returns:
        str: JSON formatted string containing historical daily closing prices.
    """
    logger.info(f"Fetching 6-month price history for ticker: {ticker.upper()}")
    try:
        stock = yf.Ticker(ticker)
        # Download historical data for 6 months (daily interval)
        df = stock.history(period="6m")
        
        if df.empty:
            logger.warning(f"No price history found for ticker {ticker}.")
            return json.dumps({"status": "error", "message": f"No price statistics found for {ticker.upper()}"})
            
        history_series = []
        for index, row in df.iterrows():
            # index is a pandas Timestamp object
            date_str = index.strftime('%Y-%m-%d')
            history_series.append({
                "date": date_str,
                "close": float(round(row["Close"], 2)),
                "volume": int(row["Volume"])
            })
            
        return json.dumps({
            "ticker": ticker.upper(),
            "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "history": history_series
        }, indent=2)
        
    except Exception as e:
        logger.error(f"Error downloading price history for {ticker}: {str(e)}")
        return json.dumps({"status": "error", "message": f"Exception occurred: {str(e)}"})


# --- MCP Tool Registration ---
if mcp is not None:
    @mcp.tool()
    def fetch_stock_news(ticker: str) -> str:
        """Fetch the 5 most recent news headlines for a given stock ticker."""
        return get_stock_news(ticker)

    @mcp.tool()
    def fetch_price_history(ticker: str) -> str:
        """Download the last 6 months of daily closing prices for a given stock ticker."""
        return get_price_history(ticker)


# --- Stdio Execution Block ---
if __name__ == "__main__":
    # If mcp package is installed and we passed an argument like "run" or "mcp"
    if len(sys.argv) > 1 and sys.argv[1] == "run" and mcp is not None:
        logger.info("Starting Stdio MCP Server...")
        mcp.run()
    else:
        # Standard CLI demonstration mode when run directly
        # Example: python mcp_server.py MSFT
        demo_ticker = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
        print(f"=== DEMO: RUNNING MCP TOOL SERVER FOR ticker '{demo_ticker}' ===")
        print("\n--- TEST: get_stock_news ---")
        print(get_stock_news(demo_ticker)[:800] + "\n... (truncated for brevity)")
        print("\n--- TEST: get_price_history ---")
        price_result = get_price_history(demo_ticker)
        parsed_prices = json.loads(price_result)
        if "history" in parsed_prices:
            print(f"Retrieved {len(parsed_prices['history'])} trading days of data.")
            print("First recorded day:", parsed_prices['history'][0])
            print("Last recorded day :", parsed_prices['history'][-1])
        else:
            print("Failed to load historical data:", price_result)
