/* Synthwire — a hash-routed, backend-free storefront demo.
   Routes: #/  #/products[?cat=&sort=]  #/product/<id>  #/cart                 */
(function () {
  "use strict";

  var Data = window.ShopData;
  var Cart = window.ShopCart;
  var products = Data.products;
  var categories = Data.categories;
  var money = Cart.formatPrice;

  var lines = Cart.load(window.localStorage || { getItem: function () { return null; } });
  var main = document.getElementById("main");
  var cartCount = document.getElementById("cart-count");
  var liveRegion = document.getElementById("live");
  var firstRender = true;
  var keepFocus = null; // element id to refocus after the next render

  /* ---------- helpers ---------- */

  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function byId(id) {
    return products.filter(function (p) { return p.id === id; })[0];
  }
  function catName(id) {
    return categories.filter(function (c) { return c.id === id; })[0].name;
  }
  function persist() {
    Cart.save(window.localStorage || { setItem: function () {} }, lines);
    var n = Cart.count(lines);
    cartCount.textContent = n;
    cartCount.hidden = n === 0;
    cartCount.parentNode.setAttribute("aria-label", "Cart, " + n + (n === 1 ? " item" : " items"));
  }
  function announce(msg) {
    liveRegion.textContent = "";
    window.setTimeout(function () { liveRegion.textContent = msg; }, 30);
  }

  /* ---------- shared fragments ---------- */

  function figure(p, cls, eager) {
    return (
      '<div class="frame ' + (cls || "") + '">' +
      '<img src="' + esc(p.image) + '" alt="' + esc(p.alt) + '" width="1200" height="800"' +
      (eager ? ' fetchpriority="high"' : ' loading="lazy"') + ' decoding="async">' +
      "</div>"
    );
  }

  function card(p) {
    return (
      '<li class="card-wrap"><article class="card">' +
      '<div class="card__media">' + figure(p) +
      (p.badge ? '<span class="badge">' + esc(p.badge) + "</span>" : "") + "</div>" +
      '<div class="card__body">' +
      '<p class="eyebrow">' + esc(catName(p.category)) + "</p>" +
      '<h3 class="card__title"><a class="card__link" href="#/product/' + p.id + '">' + esc(p.name) + "</a></h3>" +
      '<p class="card__tag">' + esc(p.tagline) + "</p>" +
      '<p class="price">' + money(p.price) + "</p>" +
      "</div></article></li>"
    );
  }

  function grid(list, label) {
    return '<ul class="grid" role="list" aria-label="' + esc(label) + '">' + list.map(card).join("") + "</ul>";
  }

  /* ---------- views ---------- */

  function viewHome() {
    var hero = byId("vector-kb");
    var featured = products.filter(function (p) { return p.badge; }).slice(0, 4);
    var drone = byId("aero-drone");
    var tiles = categories.map(function (c) {
      var inCat = products.filter(function (p) { return p.category === c.id; });
      return (
        '<li><a class="tile" href="#/products?cat=' + c.id + '">' +
        '<span class="tile__media">' + figure(inCat[0]) + "</span>" +
        '<span class="tile__body"><span class="tile__name">' + esc(c.name) + '</span>' +
        '<span class="tile__count">' + inCat.length + " products</span></span></a></li>"
      );
    }).join("");

    return {
      title: "Synthwire — hardware for the night shift",
      html:
        '<section class="hero" aria-labelledby="hero-title"><div class="container hero__inner">' +
        '<div class="hero__copy">' +
        '<p class="eyebrow eyebrow--live"><span class="pulse" aria-hidden="true"></span>New drop · Winter 2026</p>' +
        '<h1 id="hero-title" class="display">Hardware for the <span class="glow">night shift</span>.</h1>' +
        '<p class="lead">Keyboards, headphones, watches and drones — picked for people who build, play and fly after dark.</p>' +
        '<div class="actions"><a class="btn btn--primary" href="#/products">Shop all gear</a>' +
        '<a class="btn btn--ghost" href="#/products?cat=drones">Explore drones</a></div>' +
        '<ul class="perks" role="list"><li>Free shipping over $150</li><li>Returns within 7 days of delivery</li><li>2-year warranty</li></ul>' +
        "</div>" +
        '<div class="hero__art">' + figure(hero, "frame--hero", true) +
        '<a class="chip" href="#/product/' + hero.id + '"><span class="chip__label">Featured</span>' +
        '<span class="chip__name">' + esc(hero.name) + '</span><span class="chip__price">' + money(hero.price) + "</span></a>" +
        "</div></div></section>" +

        '<section class="section" aria-labelledby="cats-title"><div class="container">' +
        '<div class="section__head"><h2 id="cats-title" class="h2">Shop by category</h2></div>' +
        '<ul class="tiles" role="list">' + tiles + "</ul></div></section>" +

        '<section class="section" aria-labelledby="feat-title"><div class="container">' +
        '<div class="section__head"><h2 id="feat-title" class="h2">Featured gear</h2>' +
        '<a class="more" href="#/products">View all <span aria-hidden="true">→</span></a></div>' +
        grid(featured, "Featured products") + "</div></section>" +

        '<section class="section" aria-labelledby="spot-title"><div class="container"><div class="spotlight">' +
        '<div class="spotlight__art">' + figure(drone) + "</div>" +
        '<div class="spotlight__copy"><p class="eyebrow">Spotlight · ' + esc(drone.badge) + '</p>' +
        '<h2 id="spot-title" class="h2 h2--lg">' + esc(drone.name) + "</h2>" +
        '<p class="lead">' + esc(drone.description) + "</p>" +
        '<dl class="mini-specs">' + drone.specs.map(function (s) {
          return "<div><dt>" + esc(s[0]) + "</dt><dd>" + esc(s[1]) + "</dd></div>";
        }).join("") + "</dl>" +
        '<div class="actions"><a class="btn btn--primary" href="#/product/' + drone.id + '">See the ' + esc(drone.name.split(" ").slice(0, 2).join(" ")) + "</a>" +
        '<span class="price price--lg">' + money(drone.price) + "</span></div>" +
        "</div></div></div></section>",
    };
  }

  function parseQuery(q) {
    var out = {};
    (q || "").split("&").forEach(function (kv) {
      if (!kv) return;
      var i = kv.indexOf("=");
      out[decodeURIComponent(i < 0 ? kv : kv.slice(0, i))] = i < 0 ? "" : decodeURIComponent(kv.slice(i + 1));
    });
    return out;
  }

  var SORTS = {
    featured: { label: "Featured", fn: null },
    "price-asc": { label: "Price: low to high", fn: function (a, b) { return a.price - b.price; } },
    "price-desc": { label: "Price: high to low", fn: function (a, b) { return b.price - a.price; } },
    name: { label: "Name", fn: function (a, b) { return a.name.localeCompare(b.name); } },
  };

  function viewProducts(query) {
    var cat = categories.some(function (c) { return c.id === query.cat; }) ? query.cat : "";
    var sort = SORTS[query.sort] ? query.sort : "featured";
    var list = products.filter(function (p) { return !cat || p.category === cat; });
    if (SORTS[sort].fn) list = list.slice().sort(SORTS[sort].fn);

    function href(c) {
      var q = [];
      if (c) q.push("cat=" + c);
      if (sort !== "featured") q.push("sort=" + sort);
      return "#/products" + (q.length ? "?" + q.join("&") : "");
    }
    var chips = [{ id: "", name: "All" }].concat(categories).map(function (c) {
      var on = c.id === cat;
      return '<li><a class="filter' + (on ? " is-on" : "") + '" href="' + href(c.id) + '"' + (on ? ' aria-current="true"' : "") + ">" + esc(c.name) + "</a></li>";
    }).join("");
    var opts = Object.keys(SORTS).map(function (k) {
      return '<option value="' + k + '"' + (k === sort ? " selected" : "") + ">" + SORTS[k].label + "</option>";
    }).join("");
    var heading = cat ? catName(cat) : "All gear";
    var blurb = cat ? categories.filter(function (c) { return c.id === cat; })[0].blurb : "Everything in the Synthwire catalogue.";

    return {
      title: heading + " — Synthwire",
      html:
        '<div class="container page">' +
        '<nav class="crumbs" aria-label="Breadcrumb"><a href="#/">Home</a><span aria-hidden="true">/</span><span aria-current="page">' + esc(heading) + "</span></nav>" +
        '<header class="page__head"><div><h1 class="h1" tabindex="-1">' + esc(heading) + '</h1><p class="lead lead--sm">' + esc(blurb) + "</p></div>" +
        '<div class="sortbox"><label for="sort">Sort by</label><select id="sort" data-cat="' + cat + '">' + opts + "</select></div></header>" +
        '<div class="toolbar"><ul class="filters" role="list" aria-label="Filter by category">' + chips + "</ul>" +
        '<p class="result-count" role="status">' + list.length + (list.length === 1 ? " product" : " products") + "</p></div>" +
        grid(list, heading) + "</div>",
    };
  }

  function viewProduct(id) {
    var p = byId(id);
    if (!p) return viewNotFound();
    var related = products.filter(function (x) { return x.category === p.category && x.id !== p.id; });
    if (related.length < 3) {
      related = related.concat(products.filter(function (x) { return x.category !== p.category; }).slice(0, 3 - related.length));
    }
    related = related.slice(0, 3);
    var inCart = lines.filter(function (l) { return l.id === p.id; })[0];

    return {
      title: p.name + " — Synthwire",
      html:
        '<div class="container page">' +
        '<nav class="crumbs" aria-label="Breadcrumb"><a href="#/">Home</a><span aria-hidden="true">/</span>' +
        '<a href="#/products?cat=' + p.category + '">' + esc(catName(p.category)) + '</a><span aria-hidden="true">/</span>' +
        '<span aria-current="page">' + esc(p.name) + "</span></nav>" +
        '<div class="detail">' +
        '<div class="detail__art">' + figure(p, "frame--detail", true) + (p.badge ? '<span class="badge badge--lg">' + esc(p.badge) + "</span>" : "") + "</div>" +
        '<div class="detail__panel">' +
        '<p class="eyebrow">' + esc(catName(p.category)) + "</p>" +
        '<h1 class="h1" tabindex="-1">' + esc(p.name) + "</h1>" +
        '<p class="lead lead--sm">' + esc(p.tagline) + "</p>" +
        '<p class="price price--xl">' + money(p.price) + "</p>" +
        '<form class="buy" data-id="' + p.id + '">' +
        '<div class="qty"><label for="qty">Quantity</label>' +
        '<div class="stepper"><button type="button" class="stepper__btn" data-step="-1" aria-label="Decrease quantity">−</button>' +
        '<input id="qty" name="qty" type="number" inputmode="numeric" min="1" max="' + Cart.MAX_QTY + '" value="1">' +
        '<button type="button" class="stepper__btn" data-step="1" aria-label="Increase quantity">+</button></div></div>' +
        '<button class="btn btn--primary btn--block" type="submit">Add to cart</button></form>' +
        '<p class="note" data-incart>' + (inCart ? inCart.qty + " in your cart · <a href=\"#/cart\">View cart</a>" : "") + "</p>" +
        '<ul class="perks perks--col" role="list"><li>Free shipping over $150</li><li>Returns within 7 days of delivery</li><li>2-year warranty</li></ul>' +
        "</div></div>" +
        '<div class="detail__more"><section aria-labelledby="about-title"><h2 id="about-title" class="h3">About this product</h2><p class="body">' + esc(p.description) + "</p></section>" +
        '<section aria-labelledby="specs-title"><h2 id="specs-title" class="h3">Specifications</h2><dl class="specs">' +
        p.specs.map(function (s) { return "<div><dt>" + esc(s[0]) + "</dt><dd>" + esc(s[1]) + "</dd></div>"; }).join("") +
        "</dl></section></div>" +
        '<section class="section section--tight" aria-labelledby="rel-title"><h2 id="rel-title" class="h2">You may also like</h2>' +
        grid(related, "Related products") + "</section></div>",
    };
  }

  function viewCart() {
    var d = Cart.detail(lines, products);
    var t = Cart.totals(d);
    var head =
      '<nav class="crumbs" aria-label="Breadcrumb"><a href="#/">Home</a><span aria-hidden="true">/</span><span aria-current="page">Cart</span></nav>' +
      '<header class="page__head"><h1 class="h1" tabindex="-1">Your cart</h1></header>';

    if (!d.length) {
      return {
        title: "Cart — Synthwire",
        html:
          '<div class="container page">' + head +
          '<div class="empty"><p class="h3">Your cart is empty.</p><p class="body">Add a keyboard, a pair of headphones or a drone to see it here.</p>' +
          '<a class="btn btn--primary" href="#/products">Browse the shop</a></div></div>',
      };
    }

    var rows = d.map(function (r) {
      var p = r.product;
      return (
        '<li class="line" data-id="' + p.id + '">' +
        '<a class="line__media" href="#/product/' + p.id + '" tabindex="-1" aria-hidden="true">' + figure(p) + "</a>" +
        '<div class="line__info"><p class="eyebrow">' + esc(catName(p.category)) + "</p>" +
        '<h2 class="line__title"><a href="#/product/' + p.id + '">' + esc(p.name) + "</a></h2>" +
        '<p class="line__unit">' + money(p.price) + " each</p>" +
        '<button type="button" class="link-btn" data-action="remove">Remove<span class="sr-only"> ' + esc(p.name) + "</span></button></div>" +
        '<div class="stepper stepper--sm"><button type="button" class="stepper__btn" data-action="dec" aria-label="Decrease quantity of ' + esc(p.name) + '">−</button>' +
        '<output class="stepper__val" aria-label="Quantity of ' + esc(p.name) + '">' + r.qty + "</output>" +
        '<button type="button" class="stepper__btn" data-action="inc" aria-label="Increase quantity of ' + esc(p.name) + '"' + (r.qty >= Cart.MAX_QTY ? " disabled" : "") + ">+</button></div>" +
        '<p class="line__total price">' + money(r.total) + "</p></li>"
      );
    }).join("");

    var toFree = Cart.SHIPPING_FREE_FROM - t.subtotal;
    return {
      title: "Cart (" + Cart.count(lines) + ") — Synthwire",
      html:
        '<div class="container page">' + head +
        '<div class="cart"><ul class="lines" role="list" aria-label="Items in your cart">' + rows + "</ul>" +
        '<aside class="summary" aria-labelledby="sum-title"><h2 id="sum-title" class="h3">Order summary</h2>' +
        '<dl class="sum"><div><dt>Subtotal</dt><dd>' + money(t.subtotal) + "</dd></div>" +
        "<div><dt>Shipping</dt><dd>" + (t.shipping ? money(t.shipping) : "Free") + "</dd></div>" +
        '<div class="sum__total"><dt>Total</dt><dd>' + money(t.total) + "</dd></div></dl>" +
        (toFree > 0 ? '<p class="note">Add ' + money(toFree) + " more for free shipping.</p>" : '<p class="note note--ok">You get free shipping.</p>') +
        '<button type="button" class="btn btn--primary btn--block" data-action="checkout">Checkout</button>' +
        '<p class="note demo-note" data-checkout-note role="status"></p>' +
        '<a class="more more--center" href="#/products">Continue shopping</a></aside></div></div>',
    };
  }

  function viewNotFound() {
    return {
      title: "Not found — Synthwire",
      html:
        '<div class="container page"><div class="empty"><h1 class="h1" tabindex="-1">Signal lost.</h1>' +
        '<p class="body">That page does not exist in this demo.</p><a class="btn btn--primary" href="#/">Back to the front page</a></div></div>',
    };
  }

  /* ---------- router ---------- */

  function route() {
    var hash = window.location.hash.replace(/^#/, "") || "/";
    var qi = hash.indexOf("?");
    var path = qi < 0 ? hash : hash.slice(0, qi);
    var query = parseQuery(qi < 0 ? "" : hash.slice(qi + 1));
    var m;
    var view;
    if (path === "/") view = viewHome();
    else if (path === "/products") view = viewProducts(query);
    else if ((m = path.match(/^\/product\/([\w-]+)$/))) view = viewProduct(m[1]);
    else if (path === "/cart") view = viewCart();
    else view = viewNotFound();

    main.innerHTML = view.html;
    document.title = view.title;
    markNav(path, query);
    window.scrollTo(0, 0);
    if (keepFocus) {
      var keep = document.getElementById(keepFocus);
      keepFocus = null;
      if (keep) keep.focus({ preventScroll: true });
    } else if (!firstRender) {
      var h = main.querySelector("h1");
      (h || main).focus({ preventScroll: true });
    }
    firstRender = false;
  }

  function markNav(path, query) {
    var links = document.querySelectorAll("[data-nav]");
    Array.prototype.forEach.call(links, function (a) {
      var target = a.getAttribute("data-nav");
      var on =
        (target === "cart" && path === "/cart") ||
        (target === "all" && path === "/products" && !query.cat) ||
        (target === "home" && path === "/") ||
        (target !== "cart" && target !== "all" && target !== "home" && path === "/products" && query.cat === target);
      if (on) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    });
  }

  /* ---------- events ---------- */

  main.addEventListener("submit", function (e) {
    var form = e.target.closest(".buy");
    if (!form) return;
    e.preventDefault();
    var id = form.getAttribute("data-id");
    var qty = form.elements.qty.value;
    lines = Cart.add(lines, id, qty);
    persist();
    var p = byId(id);
    var inCart = lines.filter(function (l) { return l.id === id; })[0];
    form.parentNode.querySelector("[data-incart]").innerHTML = inCart.qty + ' in your cart · <a href="#/cart">View cart</a>';
    announce("Added " + p.name + " to your cart. " + Cart.count(lines) + " items in total.");
    bump();
  });

  main.addEventListener("click", function (e) {
    var step = e.target.closest("[data-step]");
    if (step) {
      var input = step.parentNode.querySelector("input");
      var n = Math.max(1, Math.min(Cart.MAX_QTY, (parseInt(input.value, 10) || 1) + Number(step.getAttribute("data-step"))));
      input.value = n;
      return;
    }
    var act = e.target.closest("[data-action]");
    if (!act) return;
    var action = act.getAttribute("data-action");
    if (action === "checkout") {
      main.querySelector("[data-checkout-note]").textContent =
        "This is a design demo — there is no payment and no order is placed.";
      return;
    }
    var line = act.closest(".line");
    if (!line) return;
    var id = line.getAttribute("data-id");
    var cur = lines.filter(function (l) { return l.id === id; })[0];
    if (!cur) return;
    var name = byId(id).name;
    if (action === "remove") lines = Cart.remove(lines, id);
    if (action === "inc") lines = Cart.setQty(lines, id, cur.qty + 1);
    if (action === "dec") lines = Cart.setQty(lines, id, cur.qty - 1);
    persist();
    var removed = !lines.some(function (l) { return l.id === id; });
    var focusId = act.getAttribute("data-action");
    route();
    if (removed) {
      announce("Removed " + name + " from your cart.");
      (main.querySelector("h1") || main).focus({ preventScroll: true });
    } else {
      var again = main.querySelector('.line[data-id="' + id + '"] [data-action="' + focusId + '"]');
      if (again && !again.disabled) again.focus({ preventScroll: true });
    }
  });

  main.addEventListener("change", function (e) {
    if (e.target.id !== "sort") return;
    var cat = e.target.getAttribute("data-cat");
    var q = [];
    if (cat) q.push("cat=" + cat);
    if (e.target.value !== "featured") q.push("sort=" + e.target.value);
    keepFocus = "sort";
    window.location.hash = "#/products" + (q.length ? "?" + q.join("&") : "");
  });

  function bump() {
    cartCount.classList.remove("bump");
    void cartCount.offsetWidth;
    cartCount.classList.add("bump");
  }

  /* Phone menu: the nav is a disclosure under the header at <= 720px. */
  var menuBtn = document.getElementById("menu-btn");
  var siteNav = document.getElementById("site-nav");
  function setMenu(open, returnFocus) {
    menuBtn.setAttribute("aria-expanded", open ? "true" : "false");
    siteNav.classList.toggle("is-open", open);
    if (!open && returnFocus) menuBtn.focus();
  }
  menuBtn.addEventListener("click", function () {
    setMenu(menuBtn.getAttribute("aria-expanded") !== "true");
  });
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && menuBtn.getAttribute("aria-expanded") === "true") setMenu(false, true);
  });
  window.addEventListener("hashchange", function () { setMenu(false); });

  window.addEventListener("hashchange", route);
  persist();
  route();
})();
