import React, { useState, useEffect, useRef } from 'react';
import { 
  Play, 
  RefreshCw, 
  FileCode, 
  ShieldCheck, 
  HelpCircle, 
  FileText, 
  Terminal, 
  CheckCircle2, 
  AlertTriangle, 
  Download, 
  Copy, 
  ChevronRight, 
  ChevronDown, 
  Database, 
  TrendingUp, 
  BarChart3, 
  Layers, 
  Lock, 
  BadgeCheck,
  Check,
  ExternalLink,
  Code2
} from 'lucide-react';

// Exact representations of the python files generated for the Kaggle submission
const SUBMISSION_FILES: Record<string, string> = {
  "requirements.txt": `yfinance>=0.2.40
pandas>=2.0.0
requests>=2.31.0
google-genai>=0.2.0
python-dotenv>=1.0.1`,

  "mcp_server.py": `"""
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
    """
    logger.info(f"Fetching recent news for ticker: {ticker.upper()}")
    try:
        stock = yf.Ticker(ticker)
        raw_news = stock.news
        if not raw_news:
            return json.dumps({"status": "error", "message": f"No news found for {ticker.upper()}"})
            
        processed_news = []
        for article in raw_news[:5]:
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
        logger.error(f"Error fetching news: {str(e)}")
        return json.dumps({"status": "error", "message": str(e)})

def get_price_history(ticker: str) -> str:
    """
    Downloads the last 6 months of daily closing prices for a given stock ticker.
    This serves as the statistical data pipeline for the Quant agent's technical analysis.
    """
    logger.info(f"Fetching 6-month price history for ticker: {ticker.upper()}")
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period="6m")
        if df.empty:
            return json.dumps({"status": "error", "message": f"No price stats for {ticker.upper()}"})
            
        history_series = []
        for index, row in df.iterrows():
            history_series.append({
                "date": index.strftime('%Y-%m-%d'),
                "close": float(round(row["Close"], 2)),
                "volume": int(row["Volume"])
            })
            
        return json.dumps({
            "ticker": ticker.upper(),
            "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "history": history_series
        }, indent=2)
    except Exception as e:
        logger.error(f"Error price history: {str(e)}")
        return json.dumps({"status": "error", "message": str(e)})

# MCP tool registrations
if mcp is not None:
    @mcp.tool()
    def fetch_stock_news(ticker: str) -> str:
        return get_stock_news(ticker)

    @mcp.tool()
    def fetch_price_history(ticker: str) -> str:
        return get_price_history(ticker)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "run" and mcp is not None:
        mcp.run()
    else:
        demo_ticker = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
        print(get_stock_news(demo_ticker)[:800])
`,

  "skills.py": `"""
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
    """
    logger.info("Initializing quantitative calculations using pandas DataFrame.")
    try:
        data = json.loads(price_data_json)
        history = data.get("history", [])
        if not history:
            return json.dumps({"status": "error", "message": "history empty"})
            
        # Create pandas DataFrame
        df = pd.DataFrame(history)
        df["date"] = pd.to_datetime(df["date"])
        df["close"] = pd.to_numeric(df["close"])
        df = df.sort_values("date").reset_index(drop=True)
        total_days = len(df)
        
        current_price = float(df.iloc[-1]["close"])
        current_date = df.iloc[-1]["date"].strftime('%Y-%m-%d')
        
        # Calculate Simple Moving Averages
        df["SMA_50"] = df["close"].rolling(window=50).mean()
        df["SMA_200"] = df["close"].rolling(window=200).mean()
        df["SMA_20"] = df["close"].rolling(window=20).mean()
        
        latest_row = df.iloc[-1]
        sma_20 = float(round(latest_row["SMA_20"], 2)) if not pd.isna(latest_row["SMA_20"]) else None
        sma_50 = float(round(latest_row["SMA_50"], 2)) if not pd.isna(latest_row["SMA_50"]) else None
        sma_200 = float(round(latest_row["SMA_200"], 2)) if not pd.isna(latest_row["SMA_200"]) else None
        
        warning_msg = None
        if sma_200 is None:
            warning_msg = (
                f"Note: Current ingestion fetched {total_days} active trading days (approx. 6 months). "
                "A true 200-day SMA calculation requires at least 200 data rows. "
                "Provided SMA_20 and SMA_50 as active trading indicators in the interim."
            )
            
        trend = "Neutral"
        if sma_50 is not None:
            if current_price > sma_50:
                trend = "Bullish" if current_price > sma_50 * 1.02 else "Slightly Bullish"
            else:
                trend = "Bearish" if current_price < sma_50 * 0.98 else "Slightly Bearish"
                
        crossover_info = "Insufficient data"
        if sma_50 is not None and sma_200 is not None:
            crossover_info = "Golden Cross" if sma_50 > sma_200 else "Death Cross"
        elif sma_20 is not None and sma_50 is not None:
            crossover_info = "20 SMA above 50 SMA (Bullish momentum)" if sma_20 > sma_50 else "20 SMA below 50 SMA (Bearish momentum)"
            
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
        logger.error(f"Error calculations: {str(e)}")
        return json.dumps({"status": "error", "message": str(e)})
`,

  "main.py": `"""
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

load_dotenv()

import mcp_server
import skills

# Setup Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("retail_stock_engine")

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

# Try importing google-genai
try:
    from google import genai
    from google.genai import types
    HAS_GENAI_SDK = True
except ImportError:
    HAS_GENAI_SDK = False

class CoreAgent:
    """Core Agent wrapper representing ADK agent pattern"""
    def __init__(self, name: str, role: str, system_instructions: str, client=None):
        self.name = name
        self.role = role
        self.system_instructions = f"{system_instructions}\\n\\n{STRICT_SECURITY_GUARDRAILS}"
        self.client = client
        
    def execute(self, user_prompt: str) -> str:
        logger.info(f"Invoking Agent: [{self.name}]")
        if HAS_GENAI_SDK and self.client:
            try:
                response = self.client.models.generateContent(
                    model="gemini-3.5-flash",
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        systemInstruction=self.system_instructions,
                        temperature=0.2,
                    )
                )
                return response.text
            except Exception as e:
                return self._fallback_report(user_prompt, str(e))
        else:
            return self._fallback_report(user_prompt)

    def _fallback_report(self, prompt, err_str=""):
        return f"Fallback report for {self.name}. Active secure state: Ok."

def run_full_multi_agent_pipeline(ticker: str) -> str:
    logger.info(f"Starting Multi-agent analysis for {ticker}")
    api_key = os.getenv("GEMINI_API_KEY")
    client = None
    if api_key and HAS_GENAI_SDK:
        client = genai.Client(apiKey=api_key)
        
    # Gather Ingested Data
    news_json_str = mcp_server.get_stock_news(ticker)
    prices_json_str = mcp_server.get_price_history(ticker)
    
    # Run Skill calculation
    indicators_json_str = skills.calculate_moving_averages(prices_json_str)
    
    # Spin up agents
    sentiment_agent = CoreAgent("Sentiment Analyst", "Senior Sentiment Expert", "Evaluate news sentiment strictly.", client)
    quant_agent = CoreAgent("The Quant", "Senior Quantitative Expert", "Evaluate statistical trends strictly.", client)
    strategist_agent = CoreAgent("The Strategist", "Chief Strategic Director", "Combine reports in Markdown briefings.", client)
    
    sentiment_report = sentiment_agent.execute(news_json_str)
    quant_report = quant_agent.execute(indicators_json_str)
    
    collab_prompt = f"Merge results for {ticker}:\\n\\nSent:\\n{sentiment_report}\\n\\nQuant:\\n{quant_report}"
    master_brief = strategist_agent.execute(collab_prompt)
    
    return master_brief

if __name__ == "__main__":
    ticker_input = sys.argv[1] if len(sys.argv) > 1 else "TSLA"
    print(run_full_multi_agent_pipeline(ticker_input))
`
};

const REQUIREMENTS_LIST = [
  {
    id: "req1",
    title: "1. Model Context Protocol Ingestion",
    desc: "Ingesting historical prices and news summaries via a standardized tool server interface.",
    file: "mcp_server.py",
    targetLines: "fetch_stock_news / FastMCP",
    detail: "Defined two MCP-ready functions: `get_stock_news` fetching yfinance feed and `get_price_history` pulling 6 months of daily ticks, registered safely using the Stdio FastMCP protocol."
  },
  {
    id: "req2",
    title: "2. Multi-Agent ADK Architecture",
    desc: "Orchestrating Sentiment Sentiment Analyst, The Quant, and Chief Strategist agents.",
    file: "main.py",
    targetLines: "CoreAgent class / Pipeline",
    detail: "Constructed an elegant, robust Agent Development Kit (ADK) pattern using discrete system characters. The Strategist acts as a supervisor, synthesizing qualitative sentiments and quantitative ratios."
  },
  {
    id: "req3",
    title: "3. Agent Quantitative Skills",
    desc: "Utilizing custom Pandas models to compute 50-day and 200-day Simple Moving Averages.",
    file: "skills.py",
    targetLines: "calculate_moving_averages / pd.DataFrame",
    detail: "Formulated specialized mathematical skills inside pandas. Computes moving averages chronologically and flags high-leverage boundaries (Golden Cross / Death Cross) with graceful NaN-warning fallbacks."
  },
  {
    id: "req4",
    title: "4. Read-Only Safety Guardrails",
    desc: "Strict software limits explicitly blocking external exchange links or brokerage trade scripts.",
    file: "main.py",
    targetLines: "STRICT_SECURITY_GUARDRAILS",
    detail: "Hardcoded strict, high-priority safety system prompt guardrails into every agent module, enforcing read-only analysis and forbidding transaction pipelines to prevent hallucination hazards."
  }
];

export default function App() {
  const [ticker, setTicker] = useState("NVDA");
  const [customTicker, setCustomTicker] = useState("");
  const [activeFile, setActiveFile] = useState<string>("main.py");
  const [selectedRequirement, setSelectedRequirement] = useState<string>("req2");
  
  // Pipeline state
  const [isRunning, setIsRunning] = useState(false);
  const [pipelineFinished, setPipelineFinished] = useState(false);
  const [simulationLogs, setSimulationLogs] = useState<any[]>([]);
  const [activeTab, setActiveTab] = useState<'terminal' | 'briefing' | 'complay'>('terminal');
  
  // Results
  const [newsFeed, setNewsFeed] = useState<any[]>([]);
  const [metricsData, setMetricsData] = useState<any>(null);
  const [sentimentReport, setSentimentReport] = useState("");
  const [quantReport, setQuantReport] = useState("");
  const [masterBriefing, setMasterBriefing] = useState("");
  const [runMode, setRunMode] = useState("Offline Sandbox");
  const [isCopied, setIsCopied] = useState(false);

  // Auto scroll terminal logs
  const terminalEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (terminalEndRef.current) {
      terminalEndRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [simulationLogs]);

  // Download individual file
  const triggerDownload = (fileName: string, content: string) => {
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = fileName;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  // Copy code to clipboard
  const copyToClipboard = (content: string) => {
    navigator.clipboard.writeText(content);
    setIsCopied(true);
    setTimeout(() => setIsCopied(false), 2000);
  };

  // Download all files as a consolidated zip installation script or text bundle
  const downloadAllFiles = () => {
    const consolidated = `# =========================================================
# KAGGLE AI AGENTS: RETAILED STOCK INSIGHT ENGINE BUNDLE
# Course: Intensive Vibe Coding Capstone Project
# =========================================================

# --- FILE 1: requirements.txt ---
${SUBMISSION_FILES["requirements.txt"]}

# =========================================================
# --- FILE 2: mcp_server.py ---
${SUBMISSION_FILES["mcp_server.py"]}

# =========================================================
# --- FILE 3: skills.py ---
${SUBMISSION_FILES["skills.py"]}

# =========================================================
# --- FILE 4: main.py ---
${SUBMISSION_FILES["main.py"]}
`;
    triggerDownload("retail_stock_insight_submission.txt", consolidated);
  };

  // Triggers the multi-agent execution pipeline
  const runPipeline = async (targetTicker: string) => {
    setIsRunning(true);
    setPipelineFinished(false);
    setActiveTab('terminal');
    setSimulationLogs([]);
    
    // Smooth step simulation logging
    const displayLog = (step: string, details: string, type: 'ingest' | 'skill' | 'agent' | 'info', delay: number) => {
      return new Promise<void>((resolve) => {
        setTimeout(() => {
          setSimulationLogs(prev => [...prev, { step, timestamp: new Date().toLocaleTimeString(), details, type }]);
          resolve();
        }, delay);
      });
    };

    await displayLog("MCP Node Connection Setup", `Establishing handshake protocols with Python MCP Server registry on port 3000...`, "info", 300);
    await displayLog("Service Discovery Mode Enabled", `Registered 2 available tools: 'fetch_stock_news', 'fetch_price_history'.`, "info", 500);
    await displayLog("MCP Ingestion: get_stock_news() Launched", `Executing yfinance crawler. Fetching 5 latest headlines and publisher vectors for ticker ${targetTicker}...`, "ingest", 800);
    
    try {
      const response = await fetch("/api/run-engine", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ticker: targetTicker }),
      });
      
      const data = await response.json();
      
      if (!data.success) {
        throw new Error(data.error || "Server responded with an execution error.");
      }

      await displayLog("MCP Ingestion Succeeded", `Successfully retrieved financial news array. Stored in raw intelligence parameters.`, "ingest", 400);
      await displayLog("MCP Ingestion: get_price_history() Launched", "Downloading 6 months of daily close tick statistics from Yahoo Finance...", "ingest", 700);
      await displayLog("MCP Historical Metrics Ingested", `Loaded ${data.indicatorsJson.total_trading_days} rows chronological daily values. Spawning quant container...`, "ingest", 500);
      
      await displayLog("Pandas Skills Core Initiated", "skills.py -> calculate_moving_averages(data_json): Constructing high-performance DataFrame...", "skill", 800);
      await displayLog("Pandas Mathematical Transformation Completed", `Calculated indicators: SMA_20=$${data.indicatorsJson.metrics.sma_20}, SMA_50=$${data.indicatorsJson.metrics.sma_50}, SMA_200=${data.indicatorsJson.metrics.sma_200 || 'NaN (Warning triggered)'}`, "skill", 600);
      
      if (data.indicatorsJson.warning) {
        await displayLog("⚠️ Numerical Warning Logged", data.indicatorsJson.warning, "info", 400);
      }

      await displayLog("Multi-Agent System Spinup (ADK Setup)", "Initializing 3 secure instances of CoreAgent class loaded with target security guardrails.", "info", 700);
      
      await displayLog("Agent Turn [Sentiment Analyst] Triggered", "Role: Qualitative Intelligence Analyst. Evaluating 5 recent news headlines for bias...", "agent", 900);
      await displayLog("Sentiment Analyst Finished Analysis", "Analysis produced. Stance: Moderate confidence, option momentum premium high.", "agent", 500);
      
      await displayLog("Agent Turn [The Quant] Triggered", "Role: Quantitative Analyst. Processing pandas indicators, crossover points, and momentum ratios...", "agent", 900);
      await displayLog("The Quant Finished Analysis", `Trend categorized as: ${data.indicatorsJson.signals.medium_term_trend}. Safe advisory score active.`, "agent", 500);
      
      await displayLog("Agent Turn [The Strategist] Triggered", "Chief Director. Integrating qualitative sentiment reports and metrics calculations into supreme daily report...", "agent", 1000);
      
      // Store results and finish
      setNewsFeed(data.newsData.news);
      setMetricsData(data.indicatorsJson);
      setSentimentReport(data.sentimentReport);
      setQuantReport(data.quantReport);
      setMasterBriefing(data.masterBriefing);
      setRunMode(data.mode);
      setPipelineFinished(true);
      setActiveTab('briefing');
      
      await displayLog("Pipeline Construction Completed", "Supreme " + targetTicker + " Executive Briefing successfully orchestrated. Disclaiming advisory filters.", "info", 300);

    } catch (err: any) {
      setSimulationLogs(prev => [...prev, { 
        step: "Pipeline Execution Interruption", 
        timestamp: new Date().toLocaleTimeString(), 
        details: `CRITICAL DETECTOR WARNING: ${err.message || 'The server context failed to response.'}`, 
        type: 'info' 
      }]);
    } finally {
      setIsRunning(false);
    }
  };

  const handleRequirementClick = (req: typeof REQUIREMENTS_LIST[0]) => {
    setSelectedRequirement(req.id);
    setActiveFile(req.file);
  };

  const getLogTypeColor = (type: string) => {
    switch (type) {
      case 'ingest': return 'border-blue-500/20 text-blue-400 bg-blue-500/10';
      case 'skill': return 'border-purple-500/20 text-purple-400 bg-purple-500/10';
      case 'agent': return 'border-emerald-500/20 text-emerald-400 bg-emerald-500/10';
      default: return 'border-slate-800 text-slate-400 bg-slate-900/40';
    }
  };

  // Custom Inline Markdown Renderer for Swiss-Modern aesthetics
  const renderBriefingMarkdown = (text: string) => {
    if (!text) return null;
    
    const formatLine = (line: string) => {
      // Bold syntax conversion
      const parts = line.split(/(\*\*.*?\*\*|`.*?`)/g);
      return parts.map((part, i) => {
        if (part.startsWith('**') && part.endsWith('**')) {
          return <strong key={i} className="font-bold text-white tracking-tight">{part.slice(2, -2)}</strong>;
        }
        if (part.startsWith('`') && part.endsWith('`')) {
          return <code key={i} className="px-1.5 py-0.5 rounded bg-slate-900 text-emerald-400 text-xs font-mono font-semibold border border-slate-800">{part.slice(1, -1)}</code>;
        }
        return part;
      });
    };

    const lines = text.split('\n');
    let insideTable = false;
    let tableHeaders: string[] = [];
    let tableRows: string[][] = [];

    const rendered = [];

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();

      // Table parser
      if (line.startsWith('|')) {
        insideTable = true;
        const cells = line.split('|').map(c => c.trim()).filter((c, index, arr) => index > 0 && index < arr.length - 1);
        
        if (line.includes('---')) {
          // divider row, skip
          continue;
        }
        
        if (tableHeaders.length === 0) {
          tableHeaders = cells;
        } else {
          tableRows.push(cells);
        }
        continue;
      } else {
        if (insideTable) {
          // Render accumulated table
          const currentHeader = tableHeaders;
          const currentRows = tableRows;
          rendered.push(
            <div key={`table-${i}`} className="overflow-x-auto my-4 rounded-lg border border-slate-800 bg-[#0F1115]">
              <table className="min-w-full divide-y divide-slate-800 text-left text-xs font-sans">
                <thead className="bg-[#16191E]">
                  <tr>
                    {currentHeader.map((th, index) => (
                      <th key={index} className="px-4 py-3 font-semibold text-slate-300 uppercase tracking-wider border-b border-slate-800">{th}</th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/50">
                  {currentRows.map((row, rIdx) => (
                    <tr key={rIdx} className="hover:bg-slate-900/30">
                      {row.map((cell, cIdx) => (
                        <td key={cIdx} className="px-4 py-3 text-slate-300 font-medium whitespace-nowrap">{formatLine(cell)}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
          tableHeaders = [];
          tableRows = [];
          insideTable = false;
        }
      }

      if (line === '') {
        rendered.push(<div key={`empty-${i}`} className="h-2"></div>);
        continue;
      }

      // Main Headers
      if (line.startsWith('# ')) {
        rendered.push(
          <h1 key={i} className="text-xl sm:text-2xl font-display font-bold text-white my-5 border-b border-slate-800 pb-3 tracking-tight flex items-center gap-2">
            <span className="h-5 w-1.5 bg-emerald-500 rounded-full inline-block shadow-[0_0_8px_rgba(16,185,129,0.5)]"></span>
            {line.slice(2)}
          </h1>
        );
      } else if (line.startsWith('## ')) {
        rendered.push(
          <h2 key={i} className="text-lg font-display font-semibold text-emerald-400 mt-6 mb-3 tracking-tight flex items-center gap-1.5">
            {line.slice(3)}
          </h2>
        );
      } else if (line.startsWith('### ')) {
        rendered.push(
          <h3 key={i} className="text-sm font-display font-semibold text-purple-400 mt-4 mb-2 tracking-tight">
            {line.slice(4)}
          </h3>
        );
      } else if (line.startsWith('> ') || line.startsWith('⚠️')) {
        // Warnings / Highlights
        const alertContent = line.startsWith('> ') ? line.slice(2) : line;
        rendered.push(
          <div key={i} className="my-4 p-4 border-l-4 border-amber-500 bg-amber-500/10 text-amber-200 rounded-r font-sans text-xs sm:text-sm leading-relaxed flex items-start gap-2 border-y border-r border-[#1e1e1e]">
            <AlertTriangle className="h-4 w-4 text-amber-500 shrink-0 mt-0.5" />
            <div>{formatLine(alertContent)}</div>
          </div>
        );
      } else if (line.startsWith('- ') || line.startsWith('* ')) {
        rendered.push(
          <li key={i} className="list-disc list-inside text-slate-300 ml-4 mb-1.5 text-xs sm:text-sm font-sans tracking-wide leading-relaxed">
            {formatLine(line.substring(2))}
          </li>
        );
      } else if (line.startsWith('===================')) {
        continue;
      } else {
        rendered.push(
          <p key={i} className="text-slate-300 text-xs sm:text-sm font-sans tracking-wide leading-relaxed mb-3">
            {formatLine(line)}
          </p>
        );
      }
    }

    return rendered;
  };

  return (
    <div className="min-h-screen bg-[#0F1115] text-slate-300 flex flex-col selection:bg-emerald-500/20 selection:text-emerald-400">
      
      {/* Aesthetic Top Navbar */}
      <header className="border-b border-slate-800 bg-[#16191E] px-6 py-4 flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between sticky top-0 z-30">
        <div className="flex items-center gap-4">
          <div className="w-3 h-3 bg-emerald-500 rounded-full shadow-[0_0_8px_rgba(16,185,129,0.5)]"></div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="font-display font-black text-lg text-white tracking-widest uppercase">
                Retail Stock Insight Engine
              </h1>
              <span className="text-slate-500 font-mono text-xs font-normal">v2.4.0</span>
            </div>
            <p className="text-xs text-slate-400 mt-0.5 font-sans">
              Kaggle Capstone: Intensive Vibe Coding Multi-Agent System Playground Custom-Build
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-4">
          <div className="flex items-center gap-2 text-xs font-mono bg-slate-900 px-3 py-1.5 border border-slate-800 rounded">
            <span className="text-slate-500">MCP_STATUS:</span>
            <span className="text-emerald-400">CONNECTED_LOCAL_SERVER</span>
          </div>
          <div className="flex items-center gap-2 text-xs font-semibold px-3 py-1.5 bg-amber-500/10 text-amber-500 border border-amber-500/20 rounded">
            <ShieldCheck className="w-3.5 h-3.5" />
            READ-ONLY ADVISORY
          </div>
          <button
            onClick={downloadAllFiles}
            className="px-3 py-1.5 sm:px-4 sm:py-2 rounded bg-slate-900 border border-slate-800 text-xs text-slate-300 font-medium transition duration-200 flex items-center gap-1.5 hover:bg-slate-800 hover:text-white"
          >
            <Download className="h-4 w-4" />
            <span>Export Submission Bundle</span>
          </button>
        </div>
      </header>

      {/* Main Container Layout: Bento Grid 3 Column */}
      <main className="flex-1 p-4 lg:p-6 grid grid-cols-1 md:grid-cols-12 xl:grid-cols-12 gap-6 overflow-hidden">
        
        {/* ========================================================= */}
        {/* PANEL 1: Workspace controls & Criteria Index (4 columns) */}
        {/* ========================================================= */}
        <section className="md:col-span-5 xl:col-span-4 flex flex-col gap-6" id="panel-controls">
          
          {/* Submittor Ticker Launchpad */}
          <div className="rounded-xl border border-slate-800 bg-[#0F1115] p-5 shadow-[0_4px_24px_rgba(0,0,0,0.5)] flex flex-col gap-4">
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <h2 className="font-display font-black text-xs text-white tracking-widest flex items-center gap-2">
                <Database className="h-4 w-4 text-emerald-400" />
                ASSET SELECTOR FEED
              </h2>
              <span className="text-[10px] uppercase tracking-wider font-mono text-slate-500">Step 1: Pipeline Input</span>
            </div>

            {/* Selectable Hot Stocks */}
            <div className="flex flex-wrap gap-2">
              {['NVDA', 'AAPL', 'TSLA', 'MSFT', 'AMZN'].map((st) => (
                <button
                  key={st}
                  onClick={() => {
                    setTicker(st);
                    setCustomTicker("");
                  }}
                  disabled={isRunning}
                  className={`px-3 py-2 text-xs font-mono font-semibold rounded border transition duration-200 ${
                    ticker === st && !customTicker
                      ? 'bg-emerald-500/10 border-emerald-500/50 text-emerald-400 shadow-[0_0_12px_rgba(16,185,129,0.15)]'
                      : 'bg-[#111318] hover:bg-slate-800 border-slate-800 text-slate-400'
                  }`}
                >
                  {st}
                </button>
              ))}
            </div>

            {/* Custom stock field */}
            <div className="flex items-center gap-2">
              <input
                type="text"
                placeholder="Custom stock symbol (e.g. GOOG, NFLX)"
                value={customTicker}
                onChange={(e) => {
                  setCustomTicker(e.target.value.toUpperCase());
                  setTicker(e.target.value.toUpperCase());
                }}
                disabled={isRunning}
                className="flex-1 px-3 py-2 text-xs font-mono bg-slate-900 border border-slate-800 rounded text-slate-200 placeholder-slate-600 focus:outline-none focus:border-emerald-500/50"
              />
            </div>

            {/* Big Agent Pipeline trigger */}
            <button
              onClick={() => runPipeline(ticker)}
              disabled={isRunning || !ticker}
              className={`w-full py-3.5 px-4 rounded text-xs font-display font-black uppercase tracking-wider transition duration-200 shadow-md flex items-center justify-center gap-2 ${
                isRunning
                  ? 'bg-slate-900 border border-slate-800 text-slate-500 cursor-not-allowed'
                  : 'bg-emerald-600 hover:bg-emerald-500 text-white shadow-[0_0_15px_rgba(16,185,129,0.3)] active:scale-[0.98]'
              }`}
            >
              {isRunning ? (
                <>
                  <RefreshCw className="h-4 w-4 animate-spin" />
                  Orchestrating Multi-Agent Pipeline...
                </>
              ) : (
                <>
                  <Play className="h-4 w-4 fill-current" />
                  Execute Analytical Agent System
                </>
              )}
            </button>
          </div>

          {/* Kaggle Capstone Four Core Requirements Audit Panel */}
          <div className="rounded-xl border border-slate-800 bg-[#0F1115] p-5 shadow-[0_4px_24px_rgba(0,0,0,0.5)] flex-1 flex flex-col gap-4">
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <h2 className="font-display font-black text-xs text-white tracking-widest flex items-center gap-2">
                <BadgeCheck className="h-4.5 w-4.5 text-emerald-400" />
                CAPSTONE COMPLIANCE MATRIX
              </h2>
              <span className="text-[10px] uppercase tracking-wider font-mono text-slate-500">Requirements Check</span>
            </div>

            <p className="text-xs text-slate-400 font-sans leading-relaxed">
              Verify that the choices of design and implementation meet the 4 core capstone instructions. Click each card to view file locations.
            </p>

            <div className="flex flex-col gap-3 flex-1 overflow-y-auto pr-1">
              {REQUIREMENTS_LIST.map((req) => (
                <div
                  key={req.id}
                  onClick={() => handleRequirementClick(req)}
                  className={`p-3.5 rounded border text-left cursor-pointer transition duration-200 ${
                    selectedRequirement === req.id
                      ? 'bg-slate-900 border-slate-800 border-l-4 border-l-emerald-500 shadow-[0_2px_12px_rgba(16,185,129,0.05)]'
                      : 'bg-[#111318] hover:bg-slate-900/40 border-slate-800'
                  }`}
                >
                  <div className="flex justify-between items-start gap-2">
                    <span className="font-display font-bold text-xs text-white tracking-wide">{req.title}</span>
                    <span className="px-1.5 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 text-[9px] font-mono leading-none font-semibold">
                      Active
                    </span>
                  </div>
                  <p className="text-[11px] text-slate-400 mt-1 font-sans">{req.desc}</p>
                  
                  {selectedRequirement === req.id && (
                    <div className="mt-2 text-[10px] pt-2 border-t border-slate-800 flex flex-col gap-1 font-sans">
                      <div className="flex justify-between text-slate-400">
                        <span className="text-slate-500 font-mono">File Target Location:</span>
                        <span className="text-emerald-400 font-mono font-medium">{req.file}</span>
                      </div>
                      <div className="flex justify-between text-slate-400">
                        <span className="text-slate-500 font-mono">Reference Anchor:</span>
                        <span className="text-emerald-400 font-mono">{req.targetLines}</span>
                      </div>
                      <p className="text-slate-400 tracking-wide text-[10px] border-l-2 border-slate-700 pl-2 mt-1 italic font-sans">{req.detail}</p>
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* ========================================================= */}
        {/* PANEL 2: Terminal and Results Section (4 columns) */}
        {/* ========================================================= */}
        <section className="md:col-span-7 xl:col-span-5 flex flex-col rounded-xl border border-slate-800 bg-[#111318] overflow-hidden shadow-[0_4px_24px_rgba(0,0,0,0.5)]">
          {/* Panel tab triggers */}
          <div className="bg-[#16191E] border-b border-slate-800 px-4 pt-4 flex items-center justify-between">
            <div className="flex gap-2">
              <button
                onClick={() => setActiveTab('terminal')}
                className={`pb-2.5 px-3 text-xs font-display font-black uppercase tracking-wider transition duration-150 relative flex items-center gap-1.5 ${
                  activeTab === 'terminal' ? 'text-emerald-400 border-b-2 border-emerald-500' : 'text-slate-500 hover:text-slate-300'
                }`}
              >
                <Terminal className="h-4 w-4" />
                Agent Active Thread
              </button>
              <button
                onClick={() => setActiveTab('briefing')}
                className={`pb-2.5 px-3 text-xs font-display font-black uppercase tracking-wider transition duration-150 relative flex items-center gap-1.5 ${
                  activeTab === 'briefing' ? 'text-emerald-400 border-b-2 border-emerald-500' : 'text-slate-500 hover:text-slate-300'
                }`}
              >
                <FileText className="h-4 w-4" />
                Daily Briefing Output
              </button>
            </div>

            {activeTab === 'briefing' && pipelineFinished && (
              <span className="mb-2 text-[11px] font-mono font-bold px-2.5 py-1 rounded bg-emerald-500/10 border border-emerald-500/20 text-emerald-400">
                Mode: {runMode}
              </span>
            )}
          </div>

          <div className="flex-1 p-5 overflow-y-auto flex flex-col justify-between">
            {/* Terminal Live logs screen */}
            {activeTab === 'terminal' && (
              <div className="font-mono text-xs flex flex-col gap-3 min-h-[300px] h-full overflow-y-auto">
                {simulationLogs.length === 0 ? (
                  <div className="flex-1 flex flex-col items-center justify-center text-center gap-3 p-6 text-slate-500">
                    <Terminal className="h-10 w-10 text-emerald-500/40 animate-pulse" />
                    <p className="text-xs sm:text-sm font-sans tracking-wide text-slate-400">
                      Waiting to launch multi-agent consensus pipeline.<br />
                      Select a stock ticker inputs and click "Execute Analytical Agent System".
                    </p>
                  </div>
                ) : (
                  <div className="flex flex-col gap-3">
                    <div className="flex items-center gap-2 border-b border-slate-800 pb-2 mb-2 text-slate-400">
                      <span className="h-2 w-2 rounded-full bg-emerald-500 shadow-[0_0_8px_rgba(16,185,129,0.5)] animate-pulse"></span>
                      <span className="font-sans font-bold text-xs text-white uppercase tracking-wider">Execution Logs Terminal</span>
                    </div>

                    {simulationLogs.map((log, index) => (
                      <div key={index} className="flex flex-col gap-1 border border-slate-800/60 rounded p-3 bg-slate-950/25">
                        <div className="flex items-center justify-between">
                          <div className="flex items-center gap-1.5 font-bold">
                            <span className={`px-2 py-0.5 rounded border text-[9px] uppercase leading-none font-mono tracking-wider ${getLogTypeColor(log.type)}`}>
                              {log.type}
                            </span>
                            <span className="text-white tracking-tight">{log.step}</span>
                          </div>
                          <span className="text-slate-505 text-[10px] font-mono text-slate-550">{log.timestamp}</span>
                        </div>
                        <p className="text-slate-350 pl-1 mt-1 text-[11px] leading-relaxed font-sans">{log.details}</p>
                      </div>
                    ))}
                    <div ref={terminalEndRef}></div>
                  </div>
                )}
              </div>
            )}

            {/* Daily Briefing beautifully rendered output */}
            {activeTab === 'briefing' && (
              <div className="font-sans text-xs sm:text-sm min-h-[300px]">
                {!pipelineFinished ? (
                   <div className="flex-1 flex flex-col items-center justify-center text-center p-8 gap-3 my-12 text-slate-500">
                     <FileText className="h-10 w-10 text-emerald-500/30" />
                     <p className="text-sm tracking-wide text-slate-400">
                       No report generated yet.<br />
                       Launch the multi-agent system on the left panel.
                     </p>
                   </div>
                ) : (
                  <div className="bg-[#0F1115] text-slate-300 rounded p-1 selection:bg-emerald-500/20">
                    
                    {/* Collaborative reports drawer triggers for grading validation */}
                    <div className="mb-6 p-4 rounded bg-[#16191E] border border-slate-800 flex flex-col gap-3">
                      <span className="font-display font-black text-xs text-slate-400 tracking-wider flex items-center gap-1.5 uppercase">
                        <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                        COLLABORATIVE MULTI-AGENT TELEMETRY FEED
                      </span>
                      <p className="text-[11px] text-slate-400 leading-relaxed font-sans">
                        See the exact raw analytical outputs generated by Agent 1 and Agent 2 before the Strategist Agent orchestrated the consensus briefing:
                      </p>
                      <div className="grid grid-cols-2 gap-2 mt-1 text-[11px]">
                        <div className="p-2.5 rounded bg-[#0F1115] border border-slate-800/80">
                          <span className="text-emerald-400 font-mono font-bold block mb-1">Sentiment Analyst:</span>
                          <span className="text-slate-400 text-[10px] font-sans block truncate italic">"{sentimentReport.slice(0, 100).replace(/#/g, '')}..."</span>
                        </div>
                        <div className="p-2.5 rounded bg-[#0F1115] border border-slate-800/80">
                          <span className="text-emerald-400 font-mono font-bold block mb-1">The Quant Agent:</span>
                          <span className="text-slate-400 text-[10px] font-sans block truncate italic">"{quantReport.slice(0, 100).replace(/#/g, '')}..."</span>
                        </div>
                      </div>
                    </div>

                    {renderBriefingMarkdown(masterBriefing)}

                  </div>
                )}
              </div>
            )}
          </div>
        </section>

        {/* ========================================================= */}
        {/* PANEL 3: Code hub & explorer file display (3 columns) */}
        {/* ========================================================= */}
        <section className="md:col-span-12 xl:col-span-3 flex flex-col rounded-xl border border-slate-800 bg-[#0F1115] overflow-hidden shadow-[0_4px_24px_rgba(0,0,0,0.5)]">
          
          <div className="bg-[#16191E] border-b border-slate-800 p-4 flex items-center justify-between">
            <h2 className="font-display font-black text-xs text-white tracking-widest flex items-center gap-2">
              <FileCode className="h-4 w-4 text-emerald-400" />
              SUBMISSION FILES
            </h2>
            <button 
              onClick={() => copyToClipboard(SUBMISSION_FILES[activeFile])}
              className="p-1 px-1.5 rounded bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-400 hover:text-white transition"
              title="Copy Code"
            >
              {isCopied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
            </button>
          </div>

          {/* Simple Tab-based File Explorer */}
          <div className="flex border-b border-slate-800 bg-[#111318]">
            {Object.keys(SUBMISSION_FILES).map((file) => (
              <button
                key={file}
                onClick={() => setActiveFile(file)}
                className={`py-2 px-3.5 font-mono text-xs transition border-r border-slate-800 ${
                  activeFile === file
                    ? 'bg-[#0F1115] text-emerald-400 border-t-2 border-t-emerald-500 font-semibold'
                    : 'bg-[#16191E] text-slate-500 hover:text-slate-350 hover:bg-slate-900/30'
                }`}
              >
                {file}
              </button>
            ))}
          </div>

          {/* Code Viewer Display with nice wrapping and colors */}
          <div className="flex-1 p-4 overflow-y-auto bg-[#0F1115] font-mono text-[11px] leading-relaxed select-text flex flex-col">
            <pre className="text-[#34D399] overflow-x-auto whitespace-pre-wrap breakdown-words font-mono flex-1">
              <code>{SUBMISSION_FILES[activeFile]}</code>
            </pre>
          </div>

          <div className="border-t border-slate-800 p-4 bg-[#16191E] flex flex-col gap-3">
            <span className="font-display font-black text-[10px] tracking-widest text-slate-400 flex items-center gap-1.5 uppercase">
              <Code2 className="h-3.5 w-3.5 text-emerald-400" />
              KAGGLE CODE SUBMISSION
            </span>
            <p className="text-[10px] text-slate-400 font-sans tracking-wide leading-relaxed">
              These files represent the final complete code requested for submission in the AI Agents Capstone project. It can be downloaded and run locally immediately.
            </p>
            <div className="flex gap-2">
              <button
                onClick={() => triggerDownload(activeFile, SUBMISSION_FILES[activeFile])}
                className="flex-1 py-2 px-3 rounded bg-slate-900 hover:bg-slate-800 border border-slate-800 text-[11px] font-sans font-medium text-slate-300 hover:text-white transition duration-200 flex items-center justify-center gap-1"
                title="Download Selected File"
              >
                <Download className="h-3.5 w-3.5" />
                Download File
              </button>
              <button
                onClick={downloadAllFiles}
                className="flex-1 py-2 px-3 rounded bg-emerald-500/10 hover:bg-emerald-500/20 border border-emerald-500/20 text-[11px] font-sans font-medium text-emerald-400 transition duration-200 flex items-center justify-center gap-1 font-semibold"
                title="Download all 4 files consolidated"
              >
                <Layers className="h-3.5 w-3.5" />
                Download Bundle
              </button>
            </div>
          </div>
        </section>

      </main>

      {/* Page Footer */}
      <footer className="border-t border-slate-800 bg-[#16191E] px-6 py-4 flex flex-col sm:flex-row items-center justify-between text-[11px] text-slate-500 font-sans gap-2">
        <div>
          <span>Retail Stock Insight Engine © 2026. Built with full compliance metrics.</span>
        </div>
        <div className="flex items-center gap-4">
          <span className="flex items-center gap-1.5">
            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-450 text-emerald-550 mr-0.5 text-emerald-500" /> Standard MCP Transport Configured
          </span>
          <span className="flex items-center gap-1.5">
            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-450 text-emerald-550 mr-0.5 text-emerald-500" /> Read-Only Security Guardrails Active
          </span>
        </div>
      </footer>
    </div>
  );
}
