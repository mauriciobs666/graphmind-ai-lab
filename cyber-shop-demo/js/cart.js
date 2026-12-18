/* Cart logic: pure functions over a plain array of {id, qty} lines, plus a
   tiny localStorage-backed store. No DOM here, so Node can test it. */
(function (root) {
  "use strict";

  var MAX_QTY = 10;
  var KEY = "cyber-shop-demo.cart.v1";

  function clampQty(n) {
    n = Math.floor(Number(n));
    if (!isFinite(n) || n < 1) return 1;
    return Math.min(n, MAX_QTY);
  }

  function add(lines, id, qty) {
    qty = clampQty(qty == null ? 1 : qty);
    var found = false;
    var next = lines.map(function (l) {
      if (l.id !== id) return l;
      found = true;
      return { id: id, qty: Math.min(l.qty + qty, MAX_QTY) };
    });
    if (!found) next.push({ id: id, qty: qty });
    return next;
  }

  function setQty(lines, id, qty) {
    qty = Math.floor(Number(qty));
    if (!isFinite(qty) || qty < 1) return remove(lines, id);
    return lines.map(function (l) {
      return l.id === id ? { id: id, qty: Math.min(qty, MAX_QTY) } : l;
    });
  }

  function remove(lines, id) {
    return lines.filter(function (l) { return l.id !== id; });
  }

  function count(lines) {
    return lines.reduce(function (n, l) { return n + l.qty; }, 0);
  }

  /* Joins lines to the catalogue; lines whose product is gone are dropped. */
  function detail(lines, products) {
    var byId = {};
    products.forEach(function (p) { byId[p.id] = p; });
    return lines
      .filter(function (l) { return byId[l.id]; })
      .map(function (l) {
        var p = byId[l.id];
        return { product: p, qty: l.qty, total: p.price * l.qty };
      });
  }

  var SHIPPING_FREE_FROM = 15000; // cents
  var SHIPPING_FLAT = 1500;

  function totals(detailed) {
    var subtotal = detailed.reduce(function (s, d) { return s + d.total; }, 0);
    var shipping = subtotal === 0 || subtotal >= SHIPPING_FREE_FROM ? 0 : SHIPPING_FLAT;
    return { subtotal: subtotal, shipping: shipping, total: subtotal + shipping };
  }

  function formatPrice(cents) {
    var dollars = cents / 100;
    return "$" + dollars.toLocaleString("en-US", {
      minimumFractionDigits: cents % 100 === 0 ? 0 : 2,
      maximumFractionDigits: 2,
    });
  }

  /* Storage is best effort: private mode or file:// can refuse it. */
  function load(storage) {
    try {
      var raw = JSON.parse(storage.getItem(KEY) || "[]");
      if (!Array.isArray(raw)) return [];
      return raw
        .filter(function (l) { return l && typeof l.id === "string"; })
        .map(function (l) { return { id: l.id, qty: clampQty(l.qty) }; });
    } catch (e) {
      return [];
    }
  }

  function save(storage, lines) {
    try { storage.setItem(KEY, JSON.stringify(lines)); } catch (e) { /* keep in memory only */ }
  }

  var api = {
    MAX_QTY: MAX_QTY, SHIPPING_FREE_FROM: SHIPPING_FREE_FROM, SHIPPING_FLAT: SHIPPING_FLAT,
    add: add, setQty: setQty, remove: remove, count: count, detail: detail, totals: totals,
    formatPrice: formatPrice, load: load, save: save,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.ShopCart = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
