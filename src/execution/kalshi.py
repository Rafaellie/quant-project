"""
Kalshi API execution adapter.
Mengimplementasi interface Broker untuk trading di Kalshi Event Exchange.
"""

from __future__ import annotations

import base64
import time
import uuid
from datetime import datetime
from typing import Optional
from urllib.parse import urlparse

import requests
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding

from .broker import (
    Broker, Order, Fill, OrderSide, OrderType, OrderStatus,
)


class KalshiBroker(Broker):
    """
    Executor untuk Kalshi API (REST).
    Menggunakan RSA-PSS SHA256 authentication seperti implementasi asli.
    """

    BASE_URLS = {
        "prod": "https://api.elections.kalshi.com/trade-api/v2",
        "demo": "https://demo-api.kalshi.co/trade-api/v2",
    }

    def __init__(
        self,
        env: str = "demo",
        key_id: Optional[str] = None,
        key_path: Optional[str] = None,
    ):
        self.env = env
        self.base = self.BASE_URLS[env].rstrip("/")
        self.prefix = urlparse(self.base).path
        self.key_id = key_id
        self.pk = None
        if key_path:
            with open(key_path, "rb") as f:
                self.pk = serialization.load_pem_private_key(f.read(), password=None)
        self.session = requests.Session()
        self._connected = False
        self._positions_cache: dict = {}

    def connect(self) -> bool:
        self._connected = True
        return True

    def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def _headers(self, method: str, endpoint: str) -> dict:
        h = {"Content-Type": "application/json"}
        if self.pk and self.key_id:
            ts = str(int(time.time() * 1000))
            msg = (ts + method.upper() + self.prefix + endpoint).encode()
            sig = self.pk.sign(
                msg,
                padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH),
                hashes.SHA256(),
            )
            h.update({
                "KALSHI-ACCESS-KEY": self.key_id,
                "KALSHI-ACCESS-TIMESTAMP": ts,
                "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode(),
            })
        return h

    def _request(
        self,
        method: str,
        endpoint: str,
        params: Optional[dict] = None,
        body: Optional[dict] = None,
        retries: int = 4,
    ) -> dict:
        url = self.base + endpoint
        last = None
        for i in range(retries):
            try:
                r = self.session.request(
                    method, url, params=params, json=body,
                    headers=self._headers(method, endpoint), timeout=10,
                )
            except requests.RequestException as e:
                last = e
                time.sleep(1 + i)
                continue
            if r.status_code == 429:
                time.sleep(float(r.headers.get("Retry-After", 1 + i)))
                continue
            if r.status_code >= 500:
                last = RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
                time.sleep(1 + i)
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            return r.json() if r.text else {}
        raise last or RuntimeError("Kalshi request retries exhausted")

    def place_order(self, order: Order) -> Order:
        if not self._connected:
            order.status = OrderStatus.REJECTED
            return order

        order.client_order_id = order.client_order_id or str(uuid.uuid4())

        # Map OrderSide -> Kalshi side
        side = "yes" if order.side == OrderSide.BUY else "no"

        # Kalshi binary market: price in dollars (0.01 - 0.99)
        price = order.price or 0.0
        if not (0.01 <= price <= 0.99):
            order.status = OrderStatus.REJECTED
            return order

        body = {
            "ticker": order.symbol,
            "client_order_id": order.client_order_id,
            "side": side,
            "action": "buy",
            "count": int(order.quantity),
            "type": "limit",
            f"{side}_price_dollars": f"{price:.4f}",
            "time_in_force": "immediate_or_cancel",
            "cancel_order_on_pause": True,
        }

        try:
            d = self._request("POST", "/portfolio/orders", body=body)
            order_data = d.get("order", {})
            filled = int(float(order_data.get("fill_count_fp") or order_data.get("fill_count") or 0))
            fee = float(order_data.get("taker_fees_dollars") or 0) + \
                  float(order_data.get("maker_fees_dollars") or 0)
            cost = float(order_data.get("taker_fill_cost_dollars") or 0)
            fill_price = (cost / filled) if filled and cost else price

            order.status = OrderStatus.FILLED if filled > 0 else OrderStatus.REJECTED
            order.filled_quantity = float(filled)
            order.avg_fill_price = fill_price
            order.commission = fee
            order.updated_at = datetime.now()
        except Exception as e:
            order.status = OrderStatus.REJECTED
            order.updated_at = datetime.now()

        return order

    def cancel_order(self, order_id: str) -> bool:
        # Kalshi IOC orders are immediately filled or cancelled; no explicit cancel needed typically.
        return True

    def get_positions(self) -> dict:
        if not self._connected:
            return {}
        try:
            d = self._request("GET", "/portfolio/positions",
                              params={"count_filter": "position", "limit": 1000})
            out = {}
            for p in d.get("market_positions", []):
                tk = p["ticker"]
                n = float(p.get("position_fp") or p.get("position") or 0)
                if abs(n) < 0.5:
                    continue
                exp = float(p.get("market_exposure_dollars") or 0)
                out[tk] = {
                    "side": "buy" if n > 0 else "sell",
                    "quantity": int(abs(n)),
                    "avg_price": exp / abs(n) if abs(n) > 0 else 0.0,
                    "current_price": 0.0,
                    "unrealized_pnl": 0.0,
                }
            self._positions_cache = out
            return out
        except Exception:
            return self._positions_cache

    def get_account_info(self) -> dict:
        if not self._connected:
            return {"cash": 0.0, "equity": 0.0}
        try:
            d = self._request("GET", "/portfolio/balance")
            bal = float(d.get("balance_dollars") or d.get("balance", 0) / 100.0)
            return {
                "cash": bal,
                "equity": bal,
                "balance": bal,
            }
        except Exception:
            return {"cash": 0.0, "equity": 0.0}

    def get_last_price(self, symbol: str) -> Optional[float]:
        try:
            d = self._request("GET", f"/markets/{symbol}")
            m = d.get("market", {})
            yes_bid = m.get("yes_bid")
            yes_ask = m.get("yes_ask")
            if yes_bid is not None and yes_ask is not None:
                # Kalshi stores in cents sometimes
                def _num(v):
                    return float(v) / 100.0 if v and float(v) > 1 else float(v)
                return (_num(yes_bid) + _num(yes_ask)) / 2.0
        except Exception:
            pass
        return None