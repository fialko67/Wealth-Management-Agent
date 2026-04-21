"""
Wealth Manager AI Agent
Modules: load_portfolio(), fetch_recommendations(), print_summary(),
         generate_trading_plan()
"""

import os
import sys
import pandas as pd
import yfinance as yf
from openai import OpenAI
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

# Force UTF-8 on Windows so model output with unicode doesn't crash the console
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ─────────────────────────────────────────────
# MODULE 1: Portfolio Ingestion
# ─────────────────────────────────────────────

def load_portfolio(filepath: str) -> pd.DataFrame:
    """
    Load, clean, and enrich a portfolio CSV with live market data.

    Returns a lot-level DataFrame where each row is one tax lot.
    Live prices from yfinance overwrite the static 'current_price' column.
    Sector data is pulled from yfinance and fills any gaps in the CSV.
    """
    df = pd.read_csv(filepath)

    # ── Normalize column names ──────────────────────────────────────────
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    # ── Parse dates (coerce "N/A" and blanks to NaT) ───────────────────
    df["purchase_date"] = pd.to_datetime(df["purchase_date"], errors="coerce")

    # ── Numeric coercion ────────────────────────────────────────────────
    for col in ["shares", "cost_per_share", "current_price", "current_value",
                "unrealized_gain_loss"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # ── Holding period: treat "N/A" strings as missing ──────────────────
    df["holding_period"] = df["holding_period"].replace("N/A", pd.NA)

    # ── Separate investable positions from the CASH placeholder ─────────
    cash_mask = df["ticker"].str.upper() == "CASH"
    cash_rows = df[cash_mask].copy()
    positions = df[~cash_mask].copy()

    investable_tickers = positions["ticker"].unique().tolist()

    # ── Fetch live prices from yfinance ─────────────────────────────────
    print(f"  Fetching live prices for {len(investable_tickers)} tickers...")
    price_map = {}
    sector_map = {}

    for ticker in investable_tickers:
        try:
            info = yf.Ticker(ticker).info
            # Prefer regularMarketPrice; fall back to previousClose
            price = info.get("regularMarketPrice") or info.get("previousClose")
            price_map[ticker] = price
            sector_map[ticker] = info.get("sector", None)
        except Exception:
            price_map[ticker] = None
            sector_map[ticker] = None

    # ── Overwrite static prices with live data ──────────────────────────
    positions["live_price"] = positions["ticker"].map(price_map)

    # Fall back to CSV current_price if yfinance returned nothing
    positions["live_price"] = positions["live_price"].combine_first(
        positions["current_price"]
    )

    # ── Fill any missing sector values from yfinance ────────────────────
    yf_sector = positions["ticker"].map(sector_map)
    positions["sector"] = positions["sector"].where(
        positions["sector"].notna(), yf_sector
    )

    # ── Recalculate market value and unrealized P&L with live prices ─────
    positions["market_value"] = positions["shares"] * positions["live_price"]
    positions["cost_basis_total"] = positions["shares"] * positions["cost_per_share"]
    positions["unrealized_pnl"] = positions["market_value"] - positions["cost_basis_total"]
    positions["unrealized_pnl_pct"] = (
        positions["unrealized_pnl"] / positions["cost_basis_total"] * 100
    ).round(2)

    # ── Re-attach CASH row (keep its simulated value as-is) ─────────────
    if not cash_rows.empty:
        cash_rows["live_price"] = cash_rows["current_price"]
        cash_rows["market_value"] = cash_rows["current_value"]
        cash_rows["cost_basis_total"] = cash_rows["current_value"]
        cash_rows["unrealized_pnl"] = 0.0
        cash_rows["unrealized_pnl_pct"] = 0.0

    portfolio = pd.concat([positions, cash_rows], ignore_index=True)

    # Drop the now-redundant simulated-price columns from the raw CSV
    portfolio.drop(columns=["current_price", "current_value", "unrealized_gain_loss"],
                   inplace=True, errors="ignore")

    print(f"  Portfolio loaded: {len(portfolio)} lots, "
          f"{portfolio['ticker'].nunique()} unique tickers.\n")
    return portfolio


# ─────────────────────────────────────────────
# MODULE 2: Analyst Recommendations
# ─────────────────────────────────────────────

def fetch_recommendations(tickers: list) -> pd.DataFrame:
    """
    Pull analyst rating upgrades/downgrades for each ticker via yfinance.

    Returns a DataFrame with columns:
        ticker, firm, from_grade, to_grade, action, date
    Only returns changes; rows where no recommendation data is available
    are silently skipped (ticker logged to console).
    """
    records = []
    cutoff = datetime.today() - timedelta(days=30)

    print(f"  Fetching analyst recommendations for {len(tickers)} tickers...")

    for ticker in tickers:
        try:
            upgrades_df = yf.Ticker(ticker).upgrades_downgrades
            if upgrades_df is None or upgrades_df.empty:
                print(f"    [{ticker}] No recommendation data available.")
                continue

            # Index is a DatetimeIndex; reset for easy filtering
            upgrades_df = upgrades_df.reset_index()

            # Column name varies by yfinance version: 'GradeDate' or 'Date'
            date_col = "GradeDate" if "GradeDate" in upgrades_df.columns else "Date"
            upgrades_df[date_col] = pd.to_datetime(upgrades_df[date_col], utc=True)

            # Filter to last 30 days
            recent = upgrades_df[
                upgrades_df[date_col] >= pd.Timestamp(cutoff, tz="UTC")
            ].copy()

            if recent.empty:
                continue

            recent = recent.rename(columns={
                date_col: "date",
                "Firm": "firm",
                "FromGrade": "from_grade",
                "ToGrade": "to_grade",
                "Action": "action",
            })

            recent["ticker"] = ticker
            records.append(
                recent[["ticker", "firm", "from_grade", "to_grade", "action", "date"]]
            )

        except Exception as e:
            print(f"    [{ticker}] Error fetching recommendations: {e}")

    if not records:
        print("  No analyst rating changes found in the past 30 days.\n")
        return pd.DataFrame(
            columns=["ticker", "firm", "from_grade", "to_grade", "action", "date"]
        )

    result = pd.concat(records, ignore_index=True)
    result["date"] = result["date"].dt.tz_localize(None)  # strip tz for display
    result = result.sort_values("date", ascending=False).reset_index(drop=True)
    print(f"  Found {len(result)} rating change(s) in the past 30 days.\n")
    return result


# ─────────────────────────────────────────────
# MODULE 3: Summary Output
# ─────────────────────────────────────────────

def print_summary(portfolio: pd.DataFrame, recommendations: pd.DataFrame) -> None:
    """Print a formatted wealth-manager summary to the console."""

    SEP = "=" * 70

    # ── 1. Portfolio with market values and unrealized P&L ───────────────
    print(f"\n{SEP}")
    print("  PORTFOLIO POSITIONS  (lot-level, live prices)")
    print(SEP)

    display_cols = [
        "ticker", "lot_id", "shares", "cost_per_share", "live_price",
        "market_value", "cost_basis_total", "unrealized_pnl",
        "unrealized_pnl_pct", "holding_period", "sector",
    ]
    display_cols = [c for c in display_cols if c in portfolio.columns]

    pd.set_option("display.float_format", "{:,.2f}".format)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 120)
    print(portfolio[display_cols].to_string(index=False))

    # Totals
    total_mv = portfolio["market_value"].sum()
    total_cost = portfolio["cost_basis_total"].sum()
    total_pnl = portfolio["unrealized_pnl"].sum()
    total_pnl_pct = (total_pnl / total_cost * 100) if total_cost else 0

    print(f"\n  Total Market Value   : ${total_mv:>14,.2f}")
    print(f"  Total Cost Basis     : ${total_cost:>14,.2f}")
    print(f"  Total Unrealized P&L : ${total_pnl:>14,.2f}  ({total_pnl_pct:.2f}%)")

    # ── 2. Sector weights ────────────────────────────────────────────────
    print(f"\n{SEP}")
    print("  SECTOR WEIGHTS")
    print(SEP)

    sector_mv = (
        portfolio.groupby("sector")["market_value"]
        .sum()
        .sort_values(ascending=False)
    )
    sector_weights = (sector_mv / total_mv * 100).round(2)

    sector_df = pd.DataFrame({
        "Market Value ($)": sector_mv.map("${:,.0f}".format),
        "Weight (%)": sector_weights.map("{:.2f}%".format),
    })
    print(sector_df.to_string())

    # ── 3. Analyst rating changes (past 30 days) ─────────────────────────
    print(f"\n{SEP}")
    print("  ANALYST RATING CHANGES — PAST 30 DAYS")
    print(SEP)

    if recommendations.empty:
        print("  No rating changes in the past 30 days for portfolio holdings.")
    else:
        recommendations["date"] = recommendations["date"].dt.strftime("%Y-%m-%d")
        print(recommendations.to_string(index=False))

    print(f"\n{SEP}\n")


# ─────────────────────────────────────────────
# MODULE 4: AI Trading Plan Generator
# ─────────────────────────────────────────────

# Free models on OpenRouter — tried in order; first to succeed wins.
# openai/gpt-oss-120b and nvidia/nemotron have their own providers and
# are less likely to be Venice-rate-limited.
FREE_MODELS = [
    "openai/gpt-oss-120b:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
    "nousresearch/hermes-3-llama-3.1-405b:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-3-27b-it:free",
    "qwen/qwen3-next-80b-a3b-instruct:free",
]

# Stable system prompt — cached so repeated calls are ~90% cheaper.
_SYSTEM_PROMPT = """You are a senior wealth management strategist with deep expertise in
equity portfolio management, tax-aware investing, and risk-adjusted returns.

Your role is to produce a clear, actionable WEEKLY TRADING PLAN for a professional
wealth manager. Your recommendations must be:

1. GROUNDED IN DATA — cite specific tickers, prices, P&L figures, and analyst actions
   from the portfolio snapshot and recommendation feed provided by the user.
2. TAX-AWARE — distinguish between short-term lots (held < 1 year, taxed as ordinary
   income) and long-term lots (held ≥ 1 year, taxed at preferential capital-gains rates).
   Flag when harvesting a loss would be advantageous and when selling a gain would
   trigger an unfavorable tax event.
3. RISK-BALANCED — comment on sector concentration, position sizing, and any single-
   stock risks that stand out.
4. PRIORITISED — rank actions as HIGH / MEDIUM / LOW urgency so the manager knows
   where to focus first.

Output format (strictly follow this structure):
─────────────────────────────────────────────────────
WEEKLY TRADING PLAN  |  <today's date>
─────────────────────────────────────────────────────

## EXECUTIVE SUMMARY
2–3 sentences on overall portfolio health and the top theme for this week.

## HIGH-PRIORITY ACTIONS
For each action (limit 3–5):
  • Ticker | Action (Buy / Sell / Trim / Add / Hold) | Suggested Size
  • Rationale (price, P&L, analyst signal, tax note)
  • Risk / downside to watch

## MEDIUM-PRIORITY ACTIONS
Same format, limit 3–5 items.

## SECTOR REBALANCING NOTES
Brief commentary on any sector over/under-weights vs a typical diversified mandate.

## TAX & COST-BASIS WATCH-LIST
Specific lots worth monitoring for harvest or hold decisions this week.

## RISK FLAGS
Any macro, single-stock, or concentration risks the manager should be aware of.
─────────────────────────────────────────────────────
Be precise. Use dollar figures. Reference lot IDs where relevant. Do not hedge every
sentence — the manager needs clear guidance, not a list of caveats."""


def _build_portfolio_context(portfolio: pd.DataFrame,
                              recommendations: pd.DataFrame) -> str:
    """Serialise portfolio + recommendations into a compact text block for the prompt."""
    today = datetime.today().strftime("%Y-%m-%d")

    # ── Aggregate positions by ticker for a clean overview ───────────────
    investable = portfolio[portfolio["ticker"] != "CASH"].copy()
    cash_value = portfolio.loc[portfolio["ticker"] == "CASH", "market_value"].sum()

    agg = (
        investable.groupby("ticker")
        .agg(
            sector=("sector", "first"),
            total_shares=("shares", "sum"),
            avg_cost=("cost_basis_total", "sum"),
            market_value=("market_value", "sum"),
            unrealized_pnl=("unrealized_pnl", "sum"),
        )
        .reset_index()
    )
    agg["live_price"] = investable.groupby("ticker")["live_price"].first().values
    agg["avg_cost_per_share"] = agg["avg_cost"] / agg["total_shares"]
    agg["pnl_pct"] = (agg["unrealized_pnl"] / agg["avg_cost"] * 100).round(1)

    total_mv = portfolio["market_value"].sum()

    # ── Lot-level detail (for tax context) ──────────────────────────────
    lots = investable[[
        "ticker", "lot_id", "shares", "cost_per_share", "live_price",
        "market_value", "unrealized_pnl", "unrealized_pnl_pct", "holding_period",
        "purchase_date",
    ]].copy()
    lots["purchase_date"] = lots["purchase_date"].dt.strftime("%Y-%m-%d")

    # ── Sector weights ───────────────────────────────────────────────────
    sector_weights = (
        portfolio.groupby("sector")["market_value"].sum() / total_mv * 100
    ).round(1).sort_values(ascending=False)

    # ── Recent analyst actions ───────────────────────────────────────────
    if not recommendations.empty:
        rec_copy = recommendations.copy()
        if hasattr(rec_copy["date"].dtype, "tz"):
            rec_copy["date"] = rec_copy["date"].dt.tz_localize(None)
        rec_copy["date"] = pd.to_datetime(rec_copy["date"]).dt.strftime("%Y-%m-%d")
        rec_str = rec_copy.to_string(index=False)
    else:
        rec_str = "No analyst rating changes in the past 30 days."

    context = f"""PORTFOLIO SNAPSHOT  |  As of {today}

=== TOTAL PORTFOLIO VALUE ===
Total Market Value : ${total_mv:,.0f}
Cash               : ${cash_value:,.0f}  ({cash_value / total_mv * 100:.1f}% of portfolio)

=== AGGREGATED POSITIONS (by ticker) ===
{agg[['ticker','sector','total_shares','avg_cost_per_share','live_price',
      'market_value','unrealized_pnl','pnl_pct']].to_string(index=False)}

=== INDIVIDUAL TAX LOTS ===
{lots.to_string(index=False)}

=== SECTOR WEIGHTS ===
{sector_weights.to_string()}

=== ANALYST RATING CHANGES — PAST 30 DAYS ===
{rec_str}
"""
    return context


def generate_trading_plan(portfolio: pd.DataFrame,
                           recommendations: pd.DataFrame) -> str:
    """
    Call an LLM via OpenRouter to produce a weekly trading plan.

    Uses:
    - meta-llama/llama-3.3-70b-instruct:free  (free, no credits needed)
      Get a key at https://openrouter.ai  — set OPENROUTER_API_KEY
    - OpenAI-compatible streaming via the openai SDK

    Returns the full plan as a string.
    """
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENROUTER_API_KEY environment variable not set.\n"
            "Get a free key at https://openrouter.ai, then run:\n"
            "  set OPENROUTER_API_KEY=sk-or-v1-..."
        )

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    context = _build_portfolio_context(portfolio, recommendations)
    today = datetime.today().strftime("%B %d, %Y")
    user_message = (
        f"Today is {today}. Please generate a weekly trading plan based on "
        f"the following portfolio snapshot and analyst recommendations:\n\n"
        f"{context}"
    )

    # Module-level FREE_MODELS list used here and importable by app.py

    SEP = "=" * 70
    plan_parts = []

    for model in FREE_MODELS:
        try:
            print(f"\n{SEP}")
            print(f"  WEEKLY TRADING PLAN  (generated by {model})")
            print(SEP)

            stream = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user",   "content": user_message},
                ],
                max_tokens=4096,
                temperature=0.3,
                stream=True,
            )

            for chunk in stream:
                delta = chunk.choices[0].delta
                if delta.content:
                    print(delta.content, end="", flush=True)
                    plan_parts.append(delta.content)

            print(f"\n{SEP}\n")
            return "".join(plan_parts)

        except Exception as e:
            print(f"\n  [{model}] unavailable ({e}), trying next model...")
            plan_parts.clear()

    raise RuntimeError("All free OpenRouter models are currently unavailable. Try again in a few minutes.")


# ─────────────────────────────────────────────
# DATA CACHE HELPERS
# ─────────────────────────────────────────────

CACHE_DIR = os.path.dirname(os.path.abspath(__file__))
PORTFOLIO_CACHE = os.path.join(CACHE_DIR, "portfolio_cache.csv")
RECS_CACHE      = os.path.join(CACHE_DIR, "recommendations_cache.csv")


def save_cache(portfolio: pd.DataFrame, recommendations: pd.DataFrame) -> None:
    """Persist enriched DataFrames so --skip-market-data can reload them."""
    portfolio.to_csv(PORTFOLIO_CACHE, index=False)
    recommendations.to_csv(RECS_CACHE, index=False)
    print(f"  Cache saved -> {PORTFOLIO_CACHE}")
    print(f"                {RECS_CACHE}")


def load_cache() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reload previously saved portfolio and recommendations from disk."""
    for path in (PORTFOLIO_CACHE, RECS_CACHE):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Cache file not found: {path}\n"
                "Run without --skip-market-data first to generate the cache."
            )
    portfolio = pd.read_csv(PORTFOLIO_CACHE, parse_dates=["purchase_date"])
    recommendations = pd.read_csv(RECS_CACHE, parse_dates=["date"])
    ts = datetime.fromtimestamp(os.path.getmtime(PORTFOLIO_CACHE))
    print(f"  Loaded cached data (saved {ts.strftime('%Y-%m-%d %H:%M')})")
    return portfolio, recommendations


# ─────────────────────────────────────────────
# MAIN — run when executed directly
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Wealth Manager AI Agent  (requires OPENROUTER_API_KEY env var)"
    )
    parser.add_argument(
        "--skip-market-data",
        action="store_true",
        help="Skip live yfinance calls and reload the last cached portfolio/recommendations.",
    )
    args = parser.parse_args()

    CSV_PATH = r"C:\Users\stf67\OneDrive\Documents\Rice Jones MBA Program\Academics\Year 1\Spring Semester\GenAI in Finance\Exercise 6\simulated_portfolio.csv"

    if args.skip_market_data:
        print("\n>>> STEPS 1-2: Loading from cache (--skip-market-data)...")
        portfolio, recommendations = load_cache()
    else:
        print("\n>>> STEP 1: Loading portfolio (live prices)...")
        portfolio = load_portfolio(CSV_PATH)

        investable = portfolio[portfolio["ticker"] != "CASH"]["ticker"].unique().tolist()

        print(">>> STEP 2: Fetching analyst recommendations...")
        recommendations = fetch_recommendations(investable)

        print(">>> Saving cache for future --skip-market-data runs...")
        save_cache(portfolio, recommendations)

    print("\n>>> STEP 3: Generating summary...")
    print_summary(portfolio, recommendations)

    print(">>> STEP 4: Generating AI trading plan...")
    generate_trading_plan(portfolio, recommendations)
