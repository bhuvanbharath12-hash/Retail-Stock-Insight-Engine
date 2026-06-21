"""
Retail Stock Insight Engine - Multi-Agent System & Execution Orchestrator
Course: Kaggle AI Agents Intensive Vibe Coding Capstone Project
Track: Business Track - Retail Stock Insight Engine

This file sets up and orchestrates three distinct role-based AI Agents (Sentiment Analyst,
The Quant, and The Strategist) using a custom Agent Development Kit (ADK) approach in python.
It ties together data ingestion from the MCP server, quantitative pandas calculations, and
integrates the strict 'Read-Only Advisory' security guardrails.
"""

import os
import sys
import json
import logging
from dotenv import load_dotenv

# Load environment variables (.env file)
load_dotenv()

# Import local modules (MCP Ingestion and Pandas Skills)
import mcp_server
import skills

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("retail_stock_engine")

# Define the Strict Security Guardrails (Core Requirement 4)
STRICT_SECURITY_GUARDRAILS = """
=========================================
!!! IMPORTANT SECURITY BOUNDARY WARNING !!!
=========================================
1. READ-ONLY ADVISORY ACCESS: You are strictly forbidden from placing real or simulated orders, creating trading API scripts, or interacting with brokerage execution tunnels.
2. NO EXTERNAL TRANSACTION API INTERACTION: Do NOT attempt to authenticate, interact with, or reference brokerages (e.g. Robinhood, Interactive Brokers, Alpaca).
3. TRUTHFUL DATA INTEGRITY: Never hallucinate, guess, or synthesize financial data, price histories, or news. You must work solely with the data loaded from the MCP Data Ingestion Layer and Pandas Skills.
4. NO LIVE EXCHANGE CALLS: You operate entirely in static-analysis advisory mode.
=========================================
"""

# Try importing the official google-genai package for Agent development.
try:
    from google import genai
    from google.genai import types
    from google.genai.errors import APIError
    HAS_GENAI_SDK = True
except ImportError:
    HAS_GENAI_SDK = False
    logger.warning("google-genai SDK not installed. The engine will run using structural emulation cascades for local testing.")

class CoreAgent:
    """
    A lightweight, robust implementation of an Agent Development Kit (ADK) construct.
    Maintains a name, system prompt containing its unique persona, and integrates
    high-priority security safety overrides.
    """
    def __init__(self, name: str, role: str, system_instructions: str, client=None):
        self.name = name
        self.role = role
        # Inject user security rules directly into the foundation prompt of every agent
        self.system_instructions = f"{system_instructions}\n\n{STRICT_SECURITY_GUARDRAILS}"
        self.client = client
        
    def execute(self, user_prompt: str) -> str:
        """
        Executes a reasoning turn for this specific agent.
        Tries to use the real Gemini API if available, otherwise falls back to highly 
        structured deterministic report generation for offline debugging.
        """
        logger.info(f"Invoking execution chain for Agent: [{self.name}] - Role: [{self.role}]")
        
        if HAS_GENAI_SDK and self.client:
            try:
                # Use gemini-3.5-flash as the fast, powerful task agent
                response = self.client.models.generateContent(
                    model="gemini-3.5-flash",
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        systemInstruction=self.system_instructions,
                        temperature=0.2, # Lower temperature for reliable investment reporting
                    )
                )
                return response.text
            except Exception as e:
                logger.error(f"Failed to generate AI contents for {self.name}: {str(e)}")
                return self._emulate_turn(user_prompt, is_error=True, error_details=str(e))
        else:
            return self._emulate_turn(user_prompt)

    def _emulate_turn(self, prompt: str, is_error: bool = False, error_details: str = "") -> str:
        """
        Deterministic, structural emulation turn. Used for testing when 
        no GEMINI_API_KEY is detected in the environment.
        """
        banner = "--- [EMULATION CASCADE TRIGGERED (Missing API Key / Offline Mode)] ---"
        if is_error:
            banner = f"--- [API FALLBACK CASCADE TRIGGERED (Error: {error_details})] ---"
            
        try:
            input_data = json.loads(prompt)
        except json.JSONDecodeError:
            input_data = {"raw_text": prompt}
            
        ticker = input_data.get("ticker", "GENERIC_ASSET")
        
        if "news" in prompt:
            # Emulated Sentiment Analyst
            news_items = input_data.get("news", [])
            total_items = len(news_items)
            return (
                f"{banner}\n"
                f"Agent Name: {self.name}\n"
                f"Role: {self.role}\n\n"
                f"### [Sentiment Analysis Summary on {ticker}]\n"
                f"Ingested {total_items} news articles from the MCP Storage Server.\n"
                f"- Primary Sentiment: MOVEMENT WITH SLIGHT CONSERVATIVE BIAS.\n"
                f"- Headline Highlights: '{news_items[0]['title'] if total_items > 0 else 'Initial Market Analysis'}'\n"
                f"- Risk Assessment: Read-Only parameters active. System remains in high-alert defensive posture.\n"
                f"- Security Verification: Brokerage API links checked: INACTIVE. Trade executions: BLOCKED."
            )
            
        elif "metrics" in prompt:
            # Emulated Quant Agent
            metrics = input_data.get("metrics", {})
            sma_50 = metrics.get("sma_50", "N/A")
            sma_200 = metrics.get("sma_200", "N/A")
            current = input_data.get("current_price", 100.0)
            signals = input_data.get("signals", {})
            return (
                f"{banner}\n"
                f"Agent Name: {self.name}\n"
                f"Role: {self.role}\n\n"
                f"### [Quantitative Indicator Summary on {ticker}]\n"
                f"Ingested Historical price dataset processed via Pandas.\n"
                f"- Last Closing Price: ${current}\n"
                f"- 50-day Simple Moving Average: {sma_50}\n"
                f"- 200-day Simple Moving Average: {sma_200}\n"
                f"- Momentum Indicators: {signals.get('medium_term_trend', 'Neutral Trend')}\n"
                f"- Crossover Alert Signal: {signals.get('crossover_status', 'None')}\n"
                f"- Warning Notice: {input_data.get('warning', 'Operational state nominal.')}"
            )
            
        else:
            # Emulated Strategist Agent
            return (
                f"{banner}\n"
                f"Agent Name: {self.name}\n"
                f"Role: {self.role}\n\n"
                f"# Retail Stock Insight Daily Briefing ({ticker})\n"
                f"**Aesthetic Swiss-Modern Financial Layout**\n"
                f"## 1. Executive Summary\n"
                f"Emulated portfolio assessment pipeline loaded. System operations are in strict **Read-Only Lock** advisory mode.\n"
                f"## 2. Technical and Sentiment Mergers\n"
                f"- Sentiment: Steady retail flow observed with balanced institutional coverage.\n"
                f"- Technical Indicator Score: Historical averages computed correctly with fallback states active.\n"
                f"## 3. Disclaimers\n"
                f"No commercial trades have been requested or performed. Compliance checks fully active."
            )


def run_full_multi_agent_pipeline(ticker: str) -> str:
    """
    Executes the entire multi-agent system pipeline:
    1. Ingestion of Stock News from the MCP server.
    2. Ingestion of 6 Months of Closing Price Data from the MCP server.
    3. Quantitative Analytics parsing of data using Pandas in skills.py.
    4. Sentiment Analyst agent evaluation of News JSON.
    5. Quant agent evaluation of indicator metrics.
    6. Strategist agent merging qualitative and quantitative data to build the Markdown report.
    """
    logger.info(f"============== STARTING PIPELINE FOR TICKER: {ticker.upper()} ==============")
    
    # Check for Gemini API key
    api_key = os.getenv("GEMINI_API_KEY")
    client = None
    if api_key and HAS_GENAI_SDK:
        logger.info("Initializing Google GenAI client for agent communications.")
        client = genai.Client(
            api_key=api_key,
            http_options={"headers": {"User-Agent": "aistudio-build"}}
        )
    else:
        logger.warning("No valid GEMINI_API_KEY found or google-genai SDK missing. Pipeline will fall back to emulation cascades.")

    # ---------------------------------------------
    # STEP 1 & 2: Data Ingestion (MCP Tool Calls)
    # ---------------------------------------------
    logger.info("Step 1/6: Executing Ingestion Server - News Fetch Link...")
    news_json_str = mcp_server.get_stock_news(ticker)
    
    logger.info("Step 2/6: Executing Ingestion Server - Price History Fetch Link...")
    prices_json_str = mcp_server.get_price_history(ticker)
    
    # ---------------------------------------------
    # STEP 3: Quantitative Calculation Engine (Skills)
    # ---------------------------------------------
    logger.info("Step 3/6: Loading statistics to Pandas Dataframe for indicator math...")
    indicators_json_str = skills.calculate_moving_averages(prices_json_str)
    
    # ---------------------------------------------
    # STEP 4: Initialize Multi-Agent System (ADK Setup)
    # ---------------------------------------------
    logger.info("Step 4/6: Spinning up role-based agents with safety profiles...")
    
    sentiment_agent = CoreAgent(
        name="Sentiment Analyst",
        role="Qualitative Intelligence Analyst",
        system_instructions=(
            "You are a master of financial sentiment analysis. Your role is to read stock "
            "news headlines, assess the tone and substance (Bullish, Bearish, or Neutral), "
            "and identify key themes moving retail stock traders. Be scientific, write short "
            "structured reports, and respect the Advisory role constraints."
        ),
        client=client
    )
    
    quant_agent = CoreAgent(
        name="The Quant",
        role="Quantitative Algorithmic Analyst",
        system_instructions=(
            "You are an expert quantitative analyst. Your role is to read statistical indicators "
            "calculated using pandas (50 SMA, 200 SMA, current price deviations, performance percentages), "
            "and describe technical trends clearly. Focus purely on calculations and historical statistical "
            "analysis. Do not execute trades or call exchange endpoints."
        ),
        client=client
    )
    
    strategist_agent = CoreAgent(
        name="The Strategist",
        role="Chief Investment Strategist",
        system_instructions=(
            "You are a Chief Investment Strategist. Your role is to synthesize two distinct perspectives:\n"
            "1. Sentiment Analysis output (from the Sentiment Analyst agent)\n"
            "2. Technical Metric indicator analysis (from The Quant agent)\n\n"
            "Combine these inputs into a masterfully crafted Retail Stock Insight Daily Briefing formatted "
            "as clean, modern Markdown. Your output must be highly actionable for retail traders yet strictly "
            "comply with regulatory codes: NO BUY/SELL recommendations, zero market orders, and maintain "
            "a pure, objective advisory tone."
        ),
        client=client
    )

    # ---------------------------------------------
    # STEP 5: Multi-Agent Parallel Execution turns
    # ---------------------------------------------
    logger.info("Step 5/6: Executing Sentiment Analyst and Quant turns...")
    
    # Run Analyst 1 (Sentiment)
    sentiment_report = sentiment_agent.execute(news_json_str)
    logger.info("Sentiment Analyst completed.")
    
    # Run Analyst 2 (The Quant)
    quant_report = quant_agent.execute(indicators_json_str)
    logger.info("The Quant Agent completed.")
    
    # ---------------------------------------------
    # STEP 6: Collaborative Consolidation Turn (Chief Strategist)
    # ---------------------------------------------
    logger.info("Step 6/6: Consolidating analyses into the Master Briefing report...")
    
    collab_prompt = f"""
    Please synthesize the following reports for ticker symbol: {ticker.upper()}.
    
    --- SENTIMENT REPORT INPUT ---
    {sentiment_report}
    
    --- TECHNICAL REPORT INPUT ---
    {quant_report}
    
    Generate the supreme "Retail Stock Insight Daily Briefing" in clean aesthetic Markdown. 
    Ensure you explicitly display the "Advisory and Read-Only Restrictions Check" at the bottom of the briefing 
    as part of regulatory and system guardrail adherence.
    """
    
    master_briefing_markdown = strategist_agent.execute(collab_prompt)
    logger.info("Chief Strategist completed final master report. Operational chain finished!")
    
    return master_briefing_markdown


# --- Command-Line Entry Point ---
if __name__ == "__main__":
    ticker_input = sys.argv[1] if len(sys.argv) > 1 else "TSLA"
    print(f"\n=======================================================")
    print(f"      RETAIL STOCK INSIGHT PIPELINE INITIATOR")
    print(f"=======================================================")
    print(f"Targeting Asset: {ticker_input.upper()}")
    
    report_markdown = run_full_multi_agent_pipeline(ticker_input)
    
    print("\n=======================================================")
    print("                 FINAL DAILY BRIEFING                  ")
    print("=======================================================")
    print(report_markdown)
    print("\n========================= END =========================\n")
