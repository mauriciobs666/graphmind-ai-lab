/* Sample catalogue — the demo has no backend (FR-5). Prices are in USD cents.
   Every image is a 3:2 photograph, so frames never crop it (FR-4).
   The product names are invented; photos only illustrate the category. */
(function (root) {
  "use strict";

  var categories = [
    { id: "audio", name: "Audio", blurb: "Headphones tuned for long sessions." },
    { id: "keyboards", name: "Keyboards", blurb: "Mechanical, backlit, built to be typed on." },
    { id: "wearables", name: "Wearables", blurb: "Watches that keep up with you." },
    { id: "drones", name: "Drones", blurb: "Aerial cameras, from pocket to pro." },
  ];

  var products = [
    {
      id: "halo-x1",
      name: "Halo X1 ANC Headphones",
      category: "audio",
      price: 24900,
      badge: "Best seller",
      tagline: "Adaptive noise cancelling, 60 hours a charge.",
      description:
        "Closed-back over-ear headphones with hybrid noise cancelling that listens to the room and adapts every second. Memory-foam pads, a braided detachable cable and a 60-hour battery.",
      specs: [["Drivers", "40 mm beryllium"], ["Battery", "60 h (ANC on)"], ["Connection", "Bluetooth 5.3 / 3.5 mm"], ["Weight", "262 g"]],
      image: "assets/img/halo-x1.jpg",
      alt: "Black over-ear headphones with a braided cable lying on a dark surface, in black and white",
    },
    {
      id: "pulse-studio",
      name: "Pulse Studio Monitors",
      category: "audio",
      price: 17900,
      tagline: "Flat response for mixing, warm enough for fun.",
      description:
        "Wired studio headphones with a flat, honest response. The pads seal well, and the cups swivel flat for one-ear monitoring.",
      specs: [["Drivers", "45 mm neodymium"], ["Impedance", "38 Ω"], ["Connection", "3.5 mm + 6.3 mm adapter"], ["Weight", "310 g"]],
      image: "assets/img/pulse-studio.jpg",
      alt: "White and orange headphones resting on a stack of black notebooks on a wooden desk, in warm low light",
    },
    {
      id: "vector-kb",
      name: "Vector 75 Mechanical Keyboard",
      category: "keyboards",
      price: 15900,
      badge: "New",
      tagline: "Hot-swap switches under per-key RGB.",
      description:
        "A compact 75% board with a gasket-mounted plate, hot-swappable switches and per-key RGB that you can paint from the keyboard itself. Aluminium case, PBT keycaps.",
      specs: [["Layout", "75 %, 82 keys"], ["Switches", "Hot-swap, linear"], ["Connection", "USB-C / 2.4 GHz / Bluetooth"], ["Lighting", "Per-key RGB"]],
      image: "assets/img/vector-kb.jpg",
      alt: "Close view of a keyboard with violet and pink backlit keys in a dark room",
    },
    {
      id: "nightdesk-kb",
      name: "Nightdesk TKL Wireless",
      category: "keyboards",
      price: 13900,
      tagline: "Tenkeyless, blue-lit, made for late nights.",
      description:
        "A tenkeyless wireless keyboard with a soft blue backlight that stays easy on the eyes. Quiet tactile switches and a three-device switch on the side.",
      specs: [["Layout", "TKL, 87 keys"], ["Switches", "Quiet tactile"], ["Battery", "Up to 90 h"], ["Lighting", "Single-colour blue"]],
      image: "assets/img/nightdesk-kb.jpg",
      alt: "A blue-backlit mechanical keyboard on a dark wooden desk next to a closed laptop and a phone",
    },
    {
      id: "orbit-watch",
      name: "Orbit S2 Smartwatch",
      category: "wearables",
      price: 32900,
      badge: "Best seller",
      tagline: "A bright always-on display and a week of battery.",
      description:
        "A slim smartwatch with an always-on AMOLED display, built-in GPS, sleep and heart-rate tracking, and notifications that stay out of your way.",
      specs: [["Display", "1.9\" AMOLED"], ["Battery", "7 days"], ["Water rating", "5 ATM"], ["Sensors", "GPS, HR, SpO₂"]],
      image: "assets/img/orbit-watch.jpg",
      alt: "A dark smartwatch with a grey strap lying on a dark surface next to a camera lens",
    },
    {
      id: "trail-watch",
      name: "Trail GPS Sport Watch",
      category: "wearables",
      price: 27900,
      tagline: "Rugged, multi-band GPS, built for the long way home.",
      description:
        "A shock-resistant sport watch with multi-band GPS, route navigation and a battery that outlasts the longest weekend. The display is readable in direct sun.",
      specs: [["Display", "1.2\" transflective"], ["Battery", "28 days (watch mode)"], ["Navigation", "Multi-band GPS"], ["Water rating", "10 ATM"]],
      image: "assets/img/trail-watch.jpg",
      alt: "A rugged slate-blue sport watch showing distance and ascent, on a woven surface",
    },
    {
      id: "nocturne-watch",
      name: "Nocturne Hybrid Watch",
      category: "wearables",
      price: 21900,
      badge: "New",
      tagline: "An analogue face with smart features hidden inside.",
      description:
        "A hybrid watch that looks like a classic dial and quietly tracks steps, sleep and notifications. Weeks of battery, and no screen to charge.",
      specs: [["Dial", "Analogue, 42 mm"], ["Battery", "6 weeks"], ["Water rating", "5 ATM"], ["Tracking", "Steps, sleep"]],
      image: "assets/img/nocturne-watch.jpg",
      alt: "A wrist wearing a watch with a round dial, seen in the dark beside an aircraft window glowing blue",
    },
    {
      id: "aero-drone",
      name: "Aero X8 Pro Drone",
      category: "drones",
      price: 189900,
      badge: "Pro",
      tagline: "Eight rotors, a gimbal and 35 minutes in the air.",
      description:
        "An eight-rotor aerial platform with a three-axis gimbal, redundant flight controllers and 35 minutes of flight. It keeps its heading when a rotor does not.",
      specs: [["Rotors", "8"], ["Flight time", "35 min"], ["Range", "8 km"], ["Camera", "Gimbal, 6K"]],
      image: "assets/img/aero-drone.jpg",
      alt: "A multi-rotor drone with a gimbal hanging beneath it, seen from below against a deep blue sky",
    },
    {
      id: "skybolt-drone",
      name: "Skybolt Quad Drone",
      category: "drones",
      price: 89900,
      tagline: "A quadcopter that is as steady as it is quick.",
      description:
        "A four-rotor camera drone with obstacle sensing, subject tracking and a 4K gimbal camera. It is stable in wind and quick to launch.",
      specs: [["Rotors", "4"], ["Flight time", "28 min"], ["Range", "6 km"], ["Camera", "Gimbal, 4K"]],
      image: "assets/img/skybolt-drone.jpg",
      alt: "A white quadcopter drone with red-tipped arms hovering against a clear blue sky",
    },
    {
      id: "ghost-drone",
      name: "Ghost Foldable Drone",
      category: "drones",
      price: 64900,
      tagline: "Folds into a jacket pocket, unfolds into 4K.",
      description:
        "A foldable camera drone that fits a jacket pocket. Three-axis stabilisation, 4K video and a 31-minute battery.",
      specs: [["Rotors", "4, folding"], ["Flight time", "31 min"], ["Weight", "249 g"], ["Camera", "Gimbal, 4K"]],
      image: "assets/img/ghost-drone.jpg",
      alt: "A dark foldable drone with its arms open on a white surface, seen from above",
    },
  ];

  var api = { categories: categories, products: products };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.ShopData = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
