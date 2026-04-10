import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


KRAKEN_TICKER_URL = "https://api.kraken.com/0/public/Ticker?pair=XBTUSD"
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
INITIAL_BALANCE = 10_000.0
TRADE_FRACTION = 0.25
LOOP_SECONDS = 30


@dataclass
class Trade:
    timestamp: str
    action: str
    price: float
    btc_amount: float
    usd_amount: float
    reason: str


@dataclass
class Portfolio:
    cash_balance: float = INITIAL_BALANCE
    btc_position: float = 0.0
    trade_history: list[Trade] = field(default_factory=list)

    def equity(self, price: float) -> float:
        return self.cash_balance + self.btc_position * price

    def profit_loss(self, price: float) -> float:
        return self.equity(price) - INITIAL_BALANCE

    def profit_loss_percent(self, price: float) -> float:
        return self.profit_loss(price) / INITIAL_BALANCE * 100


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def require_env() -> tuple[str, str]:
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    kraken_key = os.environ.get("KRAKEN_API_KEY", "").strip()

    missing = []
    if not groq_key:
        missing.append("GROQ_API_KEY")
    if not kraken_key:
        missing.append("KRAKEN_API_KEY")

    if missing:
        raise RuntimeError(
            "Missing required environment variable(s): "
            + ", ".join(missing)
            + ". Add them as secrets before running the agent."
        )

    return groq_key, kraken_key


def request_json(url: str, headers: dict[str, str] | None = None, body: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = None if body is None else json.dumps(body).encode("utf-8")
    request_headers = {"Accept": "application/json", "User-Agent": "replit-python-paper-trading-agent/1.0"}
    if body is not None:
        request_headers["Content-Type"] = "application/json"
    if headers:
        request_headers.update(headers)

    request = Request(url, data=payload, headers=request_headers, method="POST" if body else "GET")

    try:
        with urlopen(request, timeout=20) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code} from {url}: {detail}") from error
    except URLError as error:
        raise RuntimeError(f"Network error calling {url}: {error.reason}") from error
    except json.JSONDecodeError as error:
        raise RuntimeError(f"Invalid JSON response from {url}") from error


def fetch_btc_usd_price(kraken_key: str) -> float:
    data = request_json(KRAKEN_TICKER_URL, headers={"API-Key": kraken_key})
    errors = data.get("error") or []
    if errors:
        raise RuntimeError(f"Kraken API error: {', '.join(errors)}")

    result = data.get("result")
    if not isinstance(result, dict) or not result:
        raise RuntimeError("Kraken API response did not include ticker data")

    ticker = next(iter(result.values()))
    price_text = ticker.get("c", [None])[0]
    if price_text is None:
        raise RuntimeError("Kraken API response did not include the latest close price")

    return float(price_text)


def recent_trade_summary(portfolio: Portfolio, limit: int = 5) -> str:
    if not portfolio.trade_history:
        return "No trades yet."

    rows = []
    for trade in portfolio.trade_history[-limit:]:
        rows.append(
            f"{trade.timestamp}: {trade.action} {trade.btc_amount:.8f} BTC at ${trade.price:,.2f} "
            f"(${trade.usd_amount:,.2f}) because {trade.reason}"
        )
    return "\n".join(rows)


def extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found")

    return json.loads(text[start : end + 1])


def ask_groq_for_decision(groq_key: str, price: float, portfolio: Portfolio) -> tuple[str, str]:
    body = {
        "model": MODEL,
        "temperature": 0.2,
        "max_tokens": 250,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a cautious BTC/USD paper trading analyst. "
                    "Return only valid JSON with keys action and reason. "
                    "action must be one of BUY, SELL, HOLD. "
                    "Do not recommend leverage, margin, or shorting."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Current BTC/USD price: ${price:,.2f}\n"
                    f"Cash balance: ${portfolio.cash_balance:,.2f}\n"
                    f"BTC position: {portfolio.btc_position:.8f} BTC\n"
                    f"Current equity: ${portfolio.equity(price):,.2f}\n"
                    f"Current profit/loss: ${portfolio.profit_loss(price):,.2f} "
                    f"({portfolio.profit_loss_percent(price):.2f}%)\n"
                    f"Recent trades:\n{recent_trade_summary(portfolio)}\n\n"
                    "Decide whether the agent should BUY, SELL, or HOLD for this 30-second cycle. "
                    "Keep the reason under 160 characters."
                ),
            },
        ],
    }

    data = request_json(GROQ_CHAT_URL, headers={"Authorization": f"Bearer {groq_key}"}, body=body)
    content = data["choices"][0]["message"]["content"]

    try:
        parsed = extract_json_object(content)
        action = str(parsed.get("action", "HOLD")).upper().strip()
        reason = str(parsed.get("reason", "No reason provided.")).strip()
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError):
        action = "HOLD"
        reason = "Groq response could not be parsed, so the agent held position."

    if action not in {"BUY", "SELL", "HOLD"}:
        action = "HOLD"
        reason = "Groq returned an unsupported action, so the agent held position."

    return action, reason


def execute_paper_trade(portfolio: Portfolio, action: str, price: float, reason: str) -> None:
    timestamp = utc_now()

    if action == "BUY":
        usd_amount = portfolio.cash_balance * TRADE_FRACTION
        if usd_amount < 1:
            portfolio.trade_history.append(Trade(timestamp, "HOLD", price, 0.0, 0.0, "Insufficient USD balance to buy."))
            return

        btc_amount = usd_amount / price
        portfolio.cash_balance -= usd_amount
        portfolio.btc_position += btc_amount
        portfolio.trade_history.append(Trade(timestamp, "BUY", price, btc_amount, usd_amount, reason))
        return

    if action == "SELL":
        btc_amount = portfolio.btc_position * TRADE_FRACTION
        if btc_amount * price < 1:
            portfolio.trade_history.append(Trade(timestamp, "HOLD", price, 0.0, 0.0, "Insufficient BTC position to sell."))
            return

        usd_amount = btc_amount * price
        portfolio.btc_position -= btc_amount
        portfolio.cash_balance += usd_amount
        portfolio.trade_history.append(Trade(timestamp, "SELL", price, btc_amount, usd_amount, reason))
        return

    portfolio.trade_history.append(Trade(timestamp, "HOLD", price, 0.0, 0.0, reason))


def print_status(portfolio: Portfolio, price: float, action: str, reason: str) -> None:
    equity = portfolio.equity(price)
    pl = portfolio.profit_loss(price)
    pl_percent = portfolio.profit_loss_percent(price)

    print("=" * 80)
    print(f"Time: {utc_now()}")
    print(f"BTC/USD: ${price:,.2f}")
    print(f"AI decision: {action} — {reason}")
    print(f"Cash balance: ${portfolio.cash_balance:,.2f}")
    print(f"BTC position: {portfolio.btc_position:.8f} BTC")
    print(f"Equity: ${equity:,.2f}")
    print(f"Profit/Loss: ${pl:,.2f} ({pl_percent:.2f}%)")
    print(f"Trade count: {len(portfolio.trade_history)}")
    print("Recent trade history:")
    print(recent_trade_summary(portfolio))
    print("=" * 80, flush=True)


def run_agent(run_once: bool) -> None:
    groq_key, kraken_key = require_env()
    portfolio = Portfolio()

    print("AI BTC/USD paper trading agent started.")
    print(f"Model: {MODEL}")
    print(f"Initial virtual balance: ${INITIAL_BALANCE:,.2f}")
    print(f"Loop interval: {LOOP_SECONDS} seconds")
    print("Press Ctrl+C to stop.", flush=True)

    while True:
        try:
            price = fetch_btc_usd_price(kraken_key)
            action, reason = ask_groq_for_decision(groq_key, price, portfolio)
            execute_paper_trade(portfolio, action, price, reason)
            print_status(portfolio, price, action, reason)
        except Exception as error:
            print(f"[{utc_now()}] Cycle failed: {error}", file=sys.stderr, flush=True)

        if run_once:
            return

        time.sleep(LOOP_SECONDS)


def main() -> None:
    parser = argparse.ArgumentParser(description="AI BTC/USD paper trading agent using Kraken and Groq.")
    parser.add_argument("--once", action="store_true", help="Run one trading cycle and exit.")
    args = parser.parse_args()

    try:
        run_agent(run_once=args.once)
    except KeyboardInterrupt:
        print("\nAgent stopped by user.")
    except RuntimeError as error:
        print(f"Startup failed: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
