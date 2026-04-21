"""
Wealth Manager AI Agent — Flask web application.
Streams portfolio analysis and AI trading plan via Server-Sent Events.
"""

import os
import sys
import json
import tempfile

# Force UTF-8 so streaming chunks with unicode don't break on some platforms
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from flask import Flask, render_template, request, Response, stream_with_context
import pandas as pd
from openai import OpenAI
from datetime import datetime

from portfolio_agent import (
    load_portfolio,
    fetch_recommendations,
    _build_portfolio_context,
    _SYSTEM_PROMPT,
    FREE_MODELS,
)

app = Flask(__name__)

DEMO_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "simulated_portfolio.csv")


# ── SSE helper ───────────────────────────────────────────────────────────────

def sse(data: dict) -> str:
    return f"data: {json.dumps(data, default=str)}\n\n"


# ── Core analysis generator ──────────────────────────────────────────────────

def run_analysis(portfolio_path: str):
    """Generator yielding SSE-formatted strings for the full analysis pipeline."""

    try:
        # ── Step 1: Load portfolio ───────────────────────────────────────
        yield sse({"type": "status", "step": 1, "message": "Loading portfolio and fetching live prices…"})

        portfolio = load_portfolio(portfolio_path)
        investable_tickers = (
            portfolio[portfolio["ticker"] != "CASH"]["ticker"].unique().tolist()
        )

        # Build aggregated positions
        inv = portfolio[portfolio["ticker"] != "CASH"].copy()
        agg = (
            inv.groupby("ticker")
            .agg(
                sector=("sector", "first"),
                total_shares=("shares", "sum"),
                market_value=("market_value", "sum"),
                unrealized_pnl=("unrealized_pnl", "sum"),
                cost_basis_total=("cost_basis_total", "sum"),
            )
            .reset_index()
        )
        live_prices = inv.groupby("ticker")["live_price"].first()
        agg["live_price"] = agg["ticker"].map(live_prices)
        agg["pnl_pct"] = (
            agg["unrealized_pnl"]
            / agg["cost_basis_total"].replace(0, float("nan"))
            * 100
        ).round(1)

        # Sector weights
        total_mv = portfolio["market_value"].sum()
        sector_weights = (
            portfolio.groupby("sector")["market_value"].sum() / total_mv * 100
        ).round(1).sort_values(ascending=False)

        total_cost = portfolio["cost_basis_total"].sum()
        total_pnl = portfolio["unrealized_pnl"].sum()
        cash_value = portfolio.loc[portfolio["ticker"] == "CASH", "market_value"].sum()

        # ── Step 2: Fetch recommendations ───────────────────────────────
        yield sse({"type": "status", "step": 2, "message": "Fetching analyst recommendations…"})

        recommendations = fetch_recommendations(investable_tickers)

        # Serialise to plain Python (handle numpy/pandas types via json default=str)
        positions_json = json.loads(
            agg[["ticker", "sector", "total_shares", "live_price",
                 "market_value", "unrealized_pnl", "pnl_pct"]].to_json(orient="records")
        )
        sectors_json = [
            {"sector": k, "weight": round(float(v), 1)}
            for k, v in sector_weights.items()
        ]
        recs_json = []
        if not recommendations.empty:
            recs_copy = recommendations.copy()
            if hasattr(recs_copy["date"].dtype, "tz"):
                recs_copy["date"] = recs_copy["date"].dt.tz_localize(None)
            recs_copy["date"] = pd.to_datetime(recs_copy["date"]).dt.strftime("%Y-%m-%d")
            recs_json = json.loads(recs_copy.to_json(orient="records"))

        yield sse({
            "type": "summary",
            "totals": {
                "market_value": round(float(total_mv), 2),
                "cost_basis":   round(float(total_cost), 2),
                "unrealized_pnl": round(float(total_pnl), 2),
                "pnl_pct": round(float(total_pnl / total_cost * 100), 2) if total_cost else 0,
                "cash": round(float(cash_value), 2),
                "cash_pct": round(float(cash_value / total_mv * 100), 1) if total_mv else 0,
            },
            "positions": positions_json,
            "sectors": sectors_json,
            "recommendations": recs_json,
        })

        # ── Step 3: Generate trading plan ────────────────────────────────
        yield sse({"type": "status", "step": 3, "message": "Generating AI trading plan…"})

        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            yield sse({"type": "error", "message": "OPENROUTER_API_KEY environment variable is not set on this server."})
            return

        client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
        context = _build_portfolio_context(portfolio, recommendations)
        today = datetime.today().strftime("%B %d, %Y")
        user_message = (
            f"Today is {today}. Please generate a weekly trading plan based on "
            f"the following portfolio snapshot and analyst recommendations:\n\n{context}"
        )

        plan_generated = False
        for model in FREE_MODELS:
            try:
                yield sse({"type": "model", "name": model})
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
                    if chunk.choices and chunk.choices[0].delta.content:
                        yield sse({"type": "plan_chunk", "text": chunk.choices[0].delta.content})

                plan_generated = True
                break

            except Exception as e:
                yield sse({"type": "plan_retry", "model": model, "error": str(e)})

        if not plan_generated:
            yield sse({"type": "error", "message": "All free OpenRouter models are currently unavailable. Try again in a few minutes."})
            return

        yield sse({"type": "done"})

    except Exception as e:
        yield sse({"type": "error", "message": str(e)})


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/run", methods=["POST"])
def run():
    mode = request.form.get("mode", "demo")
    tmp_path = None

    if mode == "upload":
        uploaded = request.files.get("portfolio_file")
        if not uploaded:
            return {"error": "No file uploaded"}, 400
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        uploaded.save(tmp.name)
        tmp.close()
        portfolio_path = tmp.name
        tmp_path = tmp.name
    else:
        portfolio_path = DEMO_CSV

    def generate():
        try:
            yield from run_analysis(portfolio_path)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    return Response(
        stream_with_context(generate()),
        content_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
