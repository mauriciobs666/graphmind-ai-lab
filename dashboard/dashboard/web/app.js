// Dashboard page: polls GET /api/state and renders problems only (plan 4.3).
// All dynamic text goes through textContent; no markup is ever built from data.
(() => {
  'use strict';

  const API = '/api/state';
  const TIMEOUT_MS = 8000;
  const DEFAULT_POLL_S = 10;
  const MAX_ROWS = 8;
  const SCHEMA_VERSION = 1;
  const MAX_AGE_S = 45;
  const MIN_POLL_S = 5;
  const MAX_POLL_S = 60;
  const STATES = ['clear', 'problems', 'unreadable'];
  const AREA_ORDER = ['waiting', 'execution', 'health'];

  const app = {
    data: null, // last good snapshot
    failure: null, // null, or a short reason the last fetch failed
    seq: 0,
    ctl: null,
    timer: null,
    sig: '',
    open: new Set(), // data-key of every <details> the owner opened
  };

  const root = document.getElementById('areas');
  const banner = document.getElementById('banner');
  const updated = document.getElementById('updated');

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function details(key, summaryText, cls) {
    const d = el('details', cls);
    d.dataset.key = key;
    d.open = app.open.has(key);
    d.appendChild(el('summary', null, summaryText));
    return d;
  }

  function addRow(dl, name, value) {
    dl.appendChild(el('dt', null, name));
    dl.appendChild(el('dd', null, value));
  }

  function findingItem(f, areaId) {
    const li = el('li', f.cause ? 'finding caused problem' : 'finding problem');
    const d = details(areaId + ':' + f.id, f.title);
    const dl = el('dl');
    const names = Object.keys(f.detail || {});
    for (const name of names) addRow(dl, name, f.detail[name]);
    addRow(dl, 'source', f.source);
    if (f.cause) addRow(dl, 'caused by', f.cause);
    d.appendChild(dl);
    li.appendChild(d);
    return li;
  }

  function findingList(items, areaId) {
    const ul = el('ul', 'findings');
    for (const f of items) ul.appendChild(findingItem(f, areaId));
    return ul;
  }

  function renderArea(area, hideNothing) {
    const section = el('section', 'area');
    section.dataset.area = area.id;
    section.setAttribute('aria-labelledby', 'h-' + area.id);
    const head = el('div', 'area-head');
    const h = el('h2', null, area.title);
    h.id = 'h-' + area.id;
    head.appendChild(h);
    if (area.count > 0) {
      const chip = el('span', 'chip', area.count);
      chip.id = 'c-' + area.id;
      chip.setAttribute('role', 'img');
      chip.setAttribute('aria-label', area.count + (area.count === 1 ? ' problem' : ' problems'));
      head.appendChild(chip);
      section.setAttribute('aria-describedby', chip.id);
    }
    section.appendChild(head);

    const notices = area.notices || [];
    if (notices.length) {
      const ul = el('ul', 'notices');
      for (const n of notices) {
        ul.appendChild(el('li', 'notice problem', 'Cannot read ' + n.source + ': ' + n.text));
      }
      section.appendChild(ul);
    }

    const findings = area.findings || [];
    if (findings.length) {
      section.appendChild(findingList(findings.slice(0, MAX_ROWS), area.id));
    } else if (area.state === 'clear') {
      section.appendChild(
        hideNothing ? el('p', 'muted', 'Status not current') : el('p', 'muted nothing', 'Nothing to report')
      );
    }

    const rest = findings.slice(MAX_ROWS);
    const coverage = area.coverage || [];
    if (rest.length || coverage.length) {
      const label = rest.length
        ? rest.length + ' more' + (coverage.length ? ' and coverage' : '')
        : 'Coverage';
      const d = details(area.id + ':drill', label, 'drill');
      if (rest.length) d.appendChild(findingList(rest, area.id));
      for (const line of coverage) d.appendChild(el('p', 'muted coverage', line));
      section.appendChild(d);
    }
    return section;
  }

  function placeholderArea(id, title, text) {
    const section = el('section', 'area');
    section.dataset.area = id;
    section.appendChild(el('h2', null, title));
    section.appendChild(el('p', 'muted', text));
    return section;
  }

  function orderedAreas(data) {
    const rank = (a) => {
      const i = AREA_ORDER.indexOf(a.id);
      return i < 0 ? AREA_ORDER.length : i;
    };
    return data.areas.slice().sort((a, b) => rank(a) - rank(b));
  }

  function isStale(d) {
    return d.stale || d.ageS > MAX_AGE_S; // never trust the flag alone
  }

  function bannerText() {
    if (app.failure) {
      return 'Cannot get current data (' + app.failure + '). What is shown may be out of date.';
    }
    if (app.data && isStale(app.data)) {
      return 'Data is out of date: the oldest check is ' + Math.round(app.data.ageS) +
        ' s old. Nothing shown is current.';
    }
    return '';
  }

  function render() {
    const text = bannerText();
    banner.textContent = text;
    banner.hidden = text === '';
    const notCurrent = text !== '';

    const focusKey = document.activeElement && document.activeElement.parentElement
      ? document.activeElement.parentElement.dataset.key
      : undefined;

    const frag = document.createDocumentFragment();
    if (app.data) {
      for (const area of orderedAreas(app.data)) frag.appendChild(renderArea(area, notCurrent));
    } else {
      const msg = app.failure ? 'No data' : 'Loading';
      frag.appendChild(placeholderArea('waiting', 'Waiting on you', msg));
      frag.appendChild(placeholderArea('execution', 'Execution', msg));
      frag.appendChild(placeholderArea('health', 'Health', msg));
    }
    root.replaceChildren(frag);

    if (focusKey) {
      for (const d of root.querySelectorAll('details')) {
        if (d.dataset.key === focusKey) {
          d.firstElementChild.focus({ preventScroll: true });
          break;
        }
      }
    }
  }

  function signature() {
    const d = app.data;
    return JSON.stringify([app.failure, d ? [isStale(d), d.areas, isStale(d) ? Math.round(d.ageS) : 0] : null]);
  }

  function refresh() {
    const sig = signature();
    if (sig === app.sig) return; // identical content: keep DOM, focus and open state untouched
    app.sig = sig;
    try {
      render();
    } catch (e) {
      // A snapshot that slipped past valid() but cannot be drawn: drop it, never leave old text.
      app.data = null;
      app.failure = 'unexpected reply';
      app.sig = signature();
      render();
    }
  }

  function schedule() {
    clearTimeout(app.timer);
    const raw = app.data ? app.data.pollS : DEFAULT_POLL_S;
    const s = Math.min(MAX_POLL_S, Math.max(MIN_POLL_S, Number.isFinite(raw) ? raw : DEFAULT_POLL_S));
    app.timer = setTimeout(load, s * 1000);
  }

  const isObj = (x) => x !== null && typeof x === 'object' && !Array.isArray(x);
  const isStr = (x) => typeof x === 'string';
  const strList = (x) => Array.isArray(x) && x.every(isStr);

  function validFinding(f, areaId) {
    return (
      isObj(f) && isStr(f.id) && f.area === areaId && isStr(f.title) && isStr(f.source) &&
      isObj(f.detail) && Object.values(f.detail).every(isStr) &&
      (f.cause === null || isStr(f.cause))
    );
  }

  function validArea(a, id) {
    if (!isObj(a) || a.id !== id || !isStr(a.title) || !STATES.includes(a.state)) return false;
    if (!Array.isArray(a.findings) || !a.findings.every((f) => validFinding(f, id))) return false;
    if (!Array.isArray(a.notices) || !a.notices.every((n) => isObj(n) && isStr(n.source) && isStr(n.text))) {
      return false;
    }
    if (!strList(a.coverage)) return false;
    // compose: count = findings without a cause + notices (a counted notice).
    const counted = a.findings.filter((f) => f.cause === null).length + a.notices.length;
    if (a.count !== counted) return false;
    if (a.state === 'clear') return a.count === 0 && a.findings.length === 0 && a.notices.length === 0;
    if (a.state === 'problems') return a.findings.length > 0;
    return a.notices.length > 0; // unreadable
  }

  // The snapshot contract (model.py) as a gate: anything outside it is an 'unexpected reply',
  // never rendered, so a contract regression cannot show as an all-clear.
  function valid(d) {
    return (
      isObj(d) && d.schemaVersion === SCHEMA_VERSION && typeof d.stale === 'boolean' &&
      typeof d.ageS === 'number' && Number.isFinite(d.ageS) && d.ageS >= 0 &&
      typeof d.pollS === 'number' && Array.isArray(d.areas) &&
      d.areas.length === AREA_ORDER.length &&
      AREA_ORDER.every((id) => validArea(d.areas.find((a) => isObj(a) && a.id === id), id))
    );
  }

  function load() {
    clearTimeout(app.timer);
    if (app.ctl) app.ctl.abort(); // a newer request supersedes an in-flight one
    const ctl = new AbortController();
    app.ctl = ctl;
    const seq = ++app.seq;
    let timedOut = false;
    const killer = setTimeout(() => {
      timedOut = true;
      ctl.abort();
    }, TIMEOUT_MS);

    fetch(API, { method: 'GET', cache: 'no-store', credentials: 'omit', signal: ctl.signal })
      .then((r) => {
        if (!r.ok) throw new Error('server answered ' + r.status);
        return r.json();
      })
      .then((d) => {
        if (seq !== app.seq) return;
        if (!valid(d)) throw new Error('unexpected reply');
        app.data = d;
        app.failure = null;
        updated.textContent = new Date(Date.now() - d.ageS * 1000).toLocaleTimeString();
        refresh();
      })
      .catch((e) => {
        if (seq !== app.seq) return;
        app.failure = timedOut ? 'no answer within 8 s' : (e && e.message) || 'server unreachable';
        refresh();
      })
      .finally(() => {
        clearTimeout(killer);
        if (seq === app.seq) schedule();
      });
  }

  // Remember which details the owner opened, so a re-render does not collapse them.
  document.addEventListener(
    'toggle',
    (ev) => {
      const key = ev.target && ev.target.dataset ? ev.target.dataset.key : undefined;
      if (!key) return;
      if (ev.target.open) app.open.add(key);
      else app.open.delete(key);
    },
    true
  );

  // A hidden tab's timers are throttled; refetch the moment it is visible again.
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') load();
  });

  refresh();
  load();
})();
