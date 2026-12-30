"""What the live scripts use of the running shop: its HTTP routes, and its graph, read only.

`Shop` is one visitor's view of `/shop/api`, plus the presenter's spending page. `Graph` reads
the workspace directly, because the shop itself shows only the latest order: a second order
is seen here or nowhere. Stdlib only.
"""

from __future__ import annotations

import http.client
import json
import re
import socket
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from paid_run import Stop

Request = Callable[[str, str, "str | None", "dict | None"], "tuple[int, Any]"]


def http_request(base_url: str, timeout: float = 60.0) -> Request:
    """`request(method, path, token, body)` returns the status and the JSON answer; status 0 if
    there was none, so that nobody knows whether the request arrived."""
    base = base_url.rstrip("/") + "/shop/api"

    def request(method: str, path: str, token: str | None = None, body: dict | None = None) -> tuple[int, Any]:
        headers = {"Content-Type": "application/json"} | ({"Authorization": f"Bearer {token}"} if token else {})
        data = None if body is None else json.dumps(body).encode()
        try:
            with urllib.request.urlopen(urllib.request.Request(base + path, data, headers, method=method),
                                        timeout=timeout) as answer:
                status, raw = answer.status, answer.read()
        except urllib.error.HTTPError as error:
            with error:
                status, raw = error.code, error.read()
        except (OSError, http.client.HTTPException) as error:
            return 0, {"error": type(error).__name__}
        try:
            return status, json.loads(raw) if raw else None
        except ValueError:
            return status, None
    return request


class Shop:
    def __init__(self, request: Request, *, presenter_key: str = ""):
        self.request, self._key, self._presenter = request, presenter_key, None

    def spend(self) -> dict:
        """The body of `GET /presenter/spend`."""
        if not self._key:
            raise Stop("refused", "no presenter key: set FALKORCHAT_STOREFRONT_PRESENTER_KEY as for the server")
        for fresh in (False, True):
            if self._presenter is None or fresh:
                status, body = self.request("POST", "/presenter/session", None, {"key": self._key})
                if status == 0:
                    raise Stop("again", "the server does not answer")
                if status != 200:
                    raise Stop("refused", f"the server refuses the presenter key ({status})")
                self._presenter = body.get("token")
            status, body = self.request("GET", "/presenter/spend", f"presenter.{self._presenter}", None)
            if status != 401:
                break
        if status != 200:
            raise Stop("again", f"the server does not say what was spent ({status or 'no answer'})")
        return body


class GraphError(RuntimeError):
    pass


_ID = re.compile(r"[A-Za-z0-9_.:-]{1,200}")


class Graph:
    """The workspace graph. Every query is a `GRAPH.RO_QUERY`, which cannot write."""

    def __init__(self, host: str, port: int, workspace: str, *, timeout: float = 60.0):
        self.address, self.key, self.timeout = (host, port), f"ws:{workspace}", timeout
        self._socket = self._file = None

    def close(self) -> None:
        for thing in (self._file, self._socket):
            if thing is not None:
                thing.close()
        self._socket = self._file = None

    # .. protocol ..............................................................................

    def _ask(self, *parts: str) -> Any:
        """One command. A connection that has gone is opened once more: these are only reads."""
        data = b"*%d\r\n" % len(parts)
        for part in parts:
            raw = part.encode()
            data += b"$%d\r\n%s\r\n" % (len(raw), raw)
        for last in (False, True):
            try:
                if self._socket is None:
                    self._socket = socket.create_connection(self.address, timeout=self.timeout)
                    self._file = self._socket.makefile("rb")
                self._socket.sendall(data)
                return self._read()
            except (OSError, EOFError) as error:
                self.close()
                if last:
                    raise GraphError(f"no database at {self.address[0]}:{self.address[1]}: {error}") from error
        raise AssertionError("unreachable")

    def _read(self) -> Any:
        line = self._file.readline()
        if not line.endswith(b"\r\n"):
            raise EOFError("the connection was closed")
        kind, text = line[:1], line[1:-2]
        if kind == b"-":
            raise GraphError(f"{self.key}: {text.decode(errors='replace')}")
        if kind == b":":
            return int(text)
        if kind == b"$":
            if int(text) < 0:
                return None
            data = self._file.read(int(text) + 2)
            if len(data) < int(text) + 2:
                raise EOFError("the connection was closed")
            return data[:-2].decode()
        if kind == b"*":
            # all of it is read before an error in it is raised, or the next answer is misread
            items, failed = [], None
            for _ in range(int(text)):
                try:
                    items.append(self._read())
                except GraphError as error:
                    failed = error
            if failed:
                raise failed
            return items
        return text.decode()

    def query(self, cypher: str, **ids: str) -> list[list]:
        for name, value in ids.items():
            if not _ID.fullmatch(value or ""):
                raise GraphError(f"not an id: {name}={value!r}")
        head = "CYPHER " + " ".join(f"{k}='{v}'" for k, v in ids.items()) + " " if ids else ""
        answer = self._ask("GRAPH.RO_QUERY", self.key, head + cypher)
        return answer[1] if len(answer) == 3 else []

    # .. what the runner needs ..................................................................

    def state(self, visitor: str, scripts) -> dict:
        """Cart, all orders with their status (the latest first) and address, as `shop_agent_scripts` compares them.
        Prices and totals of the cart come from the catalogue and the shop's own rules."""
        names = {p["productId"]: name for name, p in scripts.products.items()}
        cart = self.query("MATCH (:Cart {customerId: $visitor})-[:HAS_ITEM]->(i:CartItem) "
                          "RETURN i.productId, i.quantity ORDER BY i.addedAt", visitor=visitor)
        unknown = [row[0] for row in cart if row[0] not in names]
        if unknown:
            raise GraphError(f"the cart of {visitor} has a product that is not in the catalogue: {unknown}")
        orders: dict[str, dict] = {}
        for order, status, shipping, name, price, quantity, line_total in self.query(
                "MATCH (:Customer {customerId: $visitor})-[:PLACED]->(o:Order) "
                "OPTIONAL MATCH (o)-[:HAS_LINE]->(l:OrderLine) "
                "RETURN o.orderId, o.status, coalesce(o.shipping, 0), l.name, l.unitPrice, l.quantity, l.lineTotal "
                "ORDER BY o.placedAt DESC, o.orderId DESC", visitor=visitor):
            entry = orders.setdefault(order, {"items": [], "status": status, "shipping": _number(shipping)})
            if name is not None:
                entry["items"].append({"name": name, "quantity": quantity, "price": _number(price),
                                       "lineTotal": _number(line_total)})
        for entry in orders.values():
            entry["subtotal"] = round(sum(line["lineTotal"] for line in entry["items"]), 2)
            entry["total"] = round(entry["subtotal"] + entry["shipping"], 2)
        address = self.query("MATCH (c:Customer {customerId: $visitor}) RETURN c.deliveryAddress", visitor=visitor)
        return {"cart": scripts.cart({names[product]: quantity for product, quantity in cart}),
                "orders": list(orders.values()), "address": (address[0][0] or None) if address else None}

    def op_ids(self, visitor: str) -> list[str]:
        """The clicks the cart has counted."""
        return [row[0] for row in self.query(
            "MATCH (k:Cart {customerId: $visitor}) UNWIND coalesce(k.opIds, []) AS op RETURN op", visitor=visitor)]

    def thread(self, visitor: str) -> str | None:
        rows = self.query("MATCH (u:User {userId: $visitor}) RETURN u.threadId", visitor=visitor)
        return rows[0][0] if rows else None

    def model(self) -> str | None:
        """The model chosen for this workspace (`set_shop_model.sh`)."""
        rows = self.query("MATCH (c:WorkspaceConfig {workspaceConfigId: 'default'}) RETURN c.agentModelOverride")
        return rows[0][0] if rows else None

    def step_models(self, thread: str) -> list[tuple[str | None, str | None]]:
        """`(status, resolvedModel)` of every step the agent ran in this thread."""
        return [(row[0], row[1]) for row in self.query(
            "MATCH (r:WorkflowRun)-[:HAS_STEP_RUN]->(s:StepRun) WHERE r.ctx CONTAINS $thread "
            "RETURN s.status, s.resolvedModel ORDER BY s.startedAt", thread=thread)]


def _number(value: Any) -> float | int:
    """Decimals arrive as text."""
    number = float(value)
    return int(number) if number.is_integer() else number
