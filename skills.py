"""
Agent Skills for Quantitative calculations
Course: Kaggle AI Agents Intensive Vibe Coding Capstone Project
Track: Business Track - Retail Stock Insight Engine

This module provides quantitative analysis tools for financial data. It uses pandas 
to compute 50-day and 200-day Simple Moving Averages (SMAs) from JSON datasets,
safely handling edge cases like missing values, invalid formats, and size limitations.
"""

import json
import logging
import pandas as pd

logger = logging.getLogger("agent_skills")

def calculate_moving_averages(price_data_json: str) -> str:
    """
    Loads price history from a JSON string, loads it into a pandas DataFrame, 
    calculates the 50-day and 200-day Simple Moving Averages (SMA), 
    and returns a summary of the technical indicator calculations.
    
    Architectural Warning: A 6-month historical period contains approximately 
    126 trading days. Calculating a true 200-day SMA requires 200 historical 
    datapoints. This function gracefully handles situations where insufficient 
    datapoints are provided by issuing notice warnings and calculating fallback 
    indicators (e.g., 20-day or 100-day SMAs).
    
    Args:
        price_data_json (str): The raw JSON string containing price history 
                               (structured like {"history": [{"date": "...", "close": ...}]}).
                               
    Returns:
        str: JSON string containing the technical analysis results, indicators,
             and alert signals.
    """
    logger.info("Initializing quantitative calculations using pandas DataFrame.")
    try:
        data = json.loads(price_data_json)
        
        # Check standard layout
        history = data.get("history", [])
        if not history:
            return json.dumps({
                "status": "error",
                "message": "Invalid data format: 'history' array not found or empty."
            })
            
        # Create pandas DataFrame
        df = pd.DataFrame(history)
        
        # Ensure correct column types
        df["date"] = pd.to_datetime(df["date"])
        df["close"] = pd.to_numeric(df["close"])
        
        # Sort values chronologically to compute rolling averages correctly
        df = df.sort_values("date").reset_index(drop=True)
        total_days = len(df)
        
        # Current price info
        current_price = float(df.iloc[-1]["close"])
        current_date = df.iloc[-1]["date"].strftime('%Y-%m-%d')
        
        # Calculate Simple Moving Averages
        # pandas .rolling(window) is used for SMA calculations
        df["SMA_50"] = df["close"].rolling(window=50).mean()
        df["SMA_200"] = df["close"].rolling(window=200).mean()
        
        # Fallbacks for shorter periods
        df["SMA_20"] = df["close"].rolling(window=20).mean()
        
        # Extract latest calculations
        latest_row = df.iloc[-1]
        
        sma_20 = float(round(latest_row["SMA_20"], 2)) if not pd.isna(latest_row["SMA_20"]) else None
        sma_50 = float(round(latest_row["SMA_50"], 2)) if not pd.isna(latest_row["SMA_50"]) else None
        sma_200 = float(round(latest_row["SMA_200"], 2)) if not pd.isna(latest_row["SMA_200"]) else None
        
        # Set up a warning if SMA_200 is NaN due to 6-month data limitation (approx. 126 trading days)
        warning_msg = None
        if sma_200 is None:
            warning_msg = (
                f"Note: Current ingestion fetched {total_days} active trading days (approx. 6 calendar months). "
                "A true 200-day SMA calculation requires at least 200 data rows. "
                "Provided SMA_20 (20-day) and SMA_50 (50-day) as active trading indicators in the interim. "
                "To resolve, request 10-12 months of price data in the MCP ingestion server."
            )
            
        # Detect technical signals
        # Technical trend classification
        trend = "Neutral"
        if sma_50 is not None:
            if current_price > sma_50:
                trend = "Bullish" if current_price > sma_50 * 1.02 else "Slightly Bullish"
            else:
                trend = "Bearish" if current_price < sma_50 * 0.98 else "Slightly Bearish"
                
        # Golden Cross / Death Cross logic
        crossover_info = "Insufficient data for 50/200-day crossover analysis"
        if sma_50 is not None and sma_200 is not None:
            if sma_50 > sma_200:
                crossover_info = "Golden Cross active (50 SMA is above 200 SMA) - Long-term Bullish Indicator."
            else:
                crossover_info = "Death Cross active (50 SMA is below 200 SMA) - Long-term Bearish Indicator."
        elif sma_20 is not None and sma_50 is not None:
            if sma_20 > sma_50:
                crossover_info = "Shorter-term crossover: 20-day SMA is above 50-day SMA (Short-term Bullish momentum)."
            else:
                crossover_info = "Shorter-term crossover: 20-day SMA is below 50-day SMA (Short-term Bearish momentum)."
                
        # Statistical summaries
        min_price = float(df["close"].min())
        max_price = float(df["close"].max())
        pct_change_6m = float(round(((current_price - float(df.iloc[0]["close"])) / float(df.iloc[0]["close"])) * 100, 2))
        
        result_payload = {
            "ticker": data.get("ticker", "UNKNOWN"),
            "execution_time": current_date,
            "total_trading_days": total_days,
            "current_price": current_price,
            "metrics": {
                "sma_20": sma_20,
                "sma_50": sma_50,
                "sma_200": sma_200,
                "6m_low": min_price,
                "6m_high": max_price,
                "6m_perf_pct": pct_change_6m
            },
            "signals": {
                "medium_term_trend": trend,
                "crossover_status": crossover_info
            }
        }
        
        if warning_msg:
            result_payload["warning"] = warning_msg
            
        return json.dumps(result_payload, indent=2)
        
    except Exception as e:
        logger.error(f"Error calculating technical averages: {str(e)}")
        return json.dumps({
            "status": "error",
            "message": f"Computational error: {str(e)}"
        })


# --- Local Demonstration Block ---
if __name__ == "__main__":
    # Create sample price data for demonstration
    print("=== DEMO: RUNNING SKILLS MODULE ===")
    import random
    
    # Generate mock prices (150 days) simulating an upward bullish trend
    mock_base = 100.0
    mock_history = []
    start_date_ordinal = datetime(2026, 1, 1).toordinal()
    
    for i in range(150):
        date_str = datetime.fromordinal(start_date_ordinal + i).strftime('%Y-%m-%d')
        # Simulate slight random walks with upward bias
        mock_base += random.uniform(-1.5, 2.5)
        mock_history.append({
            "date": date_str,
            "close": round(mock_base, 2),
            "volume": random.randint(100000, 500000)
        })
        
    sample_json = json.dumps({
        "ticker": "AAPL",
        "history": mock_history
    })
    
    analysis_output = calculate_moving_averages(sample_json)
    print("\nCalculed Technical Indicators From 150 Days of Mock Data:")
    print(analysis_output)
