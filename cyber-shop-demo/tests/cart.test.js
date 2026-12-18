"use strict";
// Run: node --test tests/   (Node 18+, no dependencies)
const test = require("node:test");
const assert = require("node:assert/strict");
const Cart = require("../js/cart.js");
const { products, categories } = require("../js/data.js");
const fs = require("node:fs");
const path = require("node:path");

test("add merges the same product and caps quantity", () => {
  let l = Cart.add([], "a", 2);
  l = Cart.add(l, "a", 3);
  assert.deepEqual(l, [{ id: "a", qty: 5 }]);
  l = Cart.add(l, "a", 99);
  assert.equal(l[0].qty, Cart.MAX_QTY);
});

test("add treats junk quantities as 1", () => {
  assert.equal(Cart.add([], "a", "abc")[0].qty, 1);
  assert.equal(Cart.add([], "a", -4)[0].qty, 1);
  assert.equal(Cart.add([], "a")[0].qty, 1);
});

test("add does not mutate its input", () => {
  const l = Object.freeze([Object.freeze({ id: "a", qty: 1 })]);
  assert.doesNotThrow(() => Cart.add(l, "a", 1));
});

test("setQty below 1 removes the line", () => {
  const l = [{ id: "a", qty: 2 }, { id: "b", qty: 1 }];
  assert.deepEqual(Cart.setQty(l, "a", 0), [{ id: "b", qty: 1 }]);
  assert.deepEqual(Cart.setQty(l, "a", 4), [{ id: "a", qty: 4 }, { id: "b", qty: 1 }]);
});

test("count sums quantities", () => {
  assert.equal(Cart.count([{ id: "a", qty: 2 }, { id: "b", qty: 3 }]), 5);
  assert.equal(Cart.count([]), 0);
});

test("detail drops lines whose product is gone", () => {
  const d = Cart.detail([{ id: products[0].id, qty: 2 }, { id: "ghost-sku", qty: 1 }], products);
  assert.equal(d.length, 1);
  assert.equal(d[0].total, products[0].price * 2);
});

test("shipping is free from the threshold, flat below it, zero for an empty cart", () => {
  const mk = (cents) => [{ total: cents }];
  assert.equal(Cart.totals([]).shipping, 0);
  assert.equal(Cart.totals(mk(Cart.SHIPPING_FREE_FROM - 1)).shipping, Cart.SHIPPING_FLAT);
  assert.equal(Cart.totals(mk(Cart.SHIPPING_FREE_FROM)).shipping, 0);
  assert.equal(Cart.totals(mk(1000)).total, 1000 + Cart.SHIPPING_FLAT);
});

test("formatPrice", () => {
  assert.equal(Cart.formatPrice(24900), "$249");
  assert.equal(Cart.formatPrice(189900), "$1,899");
  assert.equal(Cart.formatPrice(1999), "$19.99");
});

test("load survives corrupt storage and bad lines", () => {
  const store = (v) => ({ getItem: () => v });
  assert.deepEqual(Cart.load(store("{not json")), []);
  assert.deepEqual(Cart.load(store('{"a":1}')), []);
  assert.deepEqual(Cart.load(store('[{"id":"a","qty":99},{"nope":1},null]')), [{ id: "a", qty: Cart.MAX_QTY }]);
  assert.deepEqual(Cart.load({ getItem() { throw new Error("denied"); } }), []);
});

test("save swallows a refusing storage", () => {
  assert.doesNotThrow(() => Cart.save({ setItem() { throw new Error("quota"); } }, [{ id: "a", qty: 1 }]));
});

test("catalogue: unique ids, known categories, real image files", () => {
  const ids = new Set();
  const cats = new Set(categories.map((c) => c.id));
  for (const p of products) {
    assert.ok(!ids.has(p.id), "duplicate id " + p.id);
    ids.add(p.id);
    assert.ok(cats.has(p.category), p.id + " has unknown category");
    assert.ok(Number.isInteger(p.price) && p.price > 0, p.id + " price");
    assert.ok(p.alt && p.alt.length > 15, p.id + " needs real alt text");
    assert.ok(fs.existsSync(path.join(__dirname, "..", p.image)), p.id + " image missing: " + p.image);
  }
  for (const c of categories) assert.ok(products.some((p) => p.category === c.id), c.id + " is empty");
});
