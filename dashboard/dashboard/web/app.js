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
    route: 'summary',
    prefs: null, // the page-2 controls' values, see readPrefs
  };

  const root = document.getElementById('areas');
  const banner = document.getElementById('banner');
  const updated = document.getElementById('updated');
  const view = document.getElementById('initiatives-view');
  const viewHead = document.getElementById('initiatives-h');
  const initBody = document.getElementById('init-body');
  const initHidden = document.getElementById('init-hidden');
  const navLinks = [...document.querySelectorAll('header nav a')];
  const ctlSort = document.getElementById('init-sort');
  const ctlStage = document.getElementById('init-stage');
  const ctlComponent = document.getElementById('init-component');
  const ctlAttention = document.getElementById('init-attention');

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

  // Guidance is optional: a missing or throwing Guidance costs the guidance block, never a row.
  const FALLBACK_TEXT = 'No specific guidance for this kind of problem yet. See dashboard/README.md.';

  function guidanceFor(method, arg) {
    try {
      if (typeof Guidance !== 'undefined') {
        const node = Guidance[method](arg);
        if (node instanceof Node) return node;
      }
    } catch (e) {
      // fall through to the fallback line
    }
    return el('p', 'guidance fallback', FALLBACK_TEXT);
  }

  function addRow(dl, name, value) {
    dl.appendChild(el('dt', null, name));
    dl.appendChild(el('dd', null, value));
  }

  // --- urgency and wording (restyle R1; the tables are plan dashboard2.md section 2) ---------

  const ROUTINE_KINDS = new Set(['unplanned-requirement', 'needs-changes', 'blocked-unit', 'blocked-item']);
  const LEAD_MAX = 80;
  const TIER_LABEL = { urgent: '\u25B2 Urgent', routine: '\u25CB Routine' };

  // An unrecognised kind is urgent (fail loud); a finding with a cause is a consequence: routine.
  function tierOf(f) {
    if (f.cause) return 'routine';
    return ROUTINE_KINDS.has(f.kind) ? 'routine' : 'urgent';
  }

  function clip(text, max) {
    return text.length > max ? text.slice(0, max - 1) + '\u2026' : text;
  }

  // A path-shaped token: a word with two or more slashes, or one slash and a file extension.
  const PATHISH = /\S*\/\S*\/\S*|\S+\/\S+\.[A-Za-z0-9]{1,8}\b/;

  const baseName = (path) => path.split('/').pop().replace(/\.[^.]*$/, '');

  // "<label> \u00B7 <subject>", clipped to the lead limit.
  const labelled = (label, subject) => clip(subject ? label + ' \u00B7 ' + subject : label, LEAD_MAX);

  const has = (d, key) => typeof d[key] === 'string' && d[key] !== '';

  // {lead, secondary}: secondary is null when the row falls back to the full title.
  function present(f) {
    const d = f.detail;
    const fallback = { lead: f.title, secondary: null };
    switch (f.kind) {
      case 'service-unhealthy': {
        if (!has(d, 'reason')) return fallback;
        const tail = ': ' + d.reason;
        const lead = f.title.endsWith(tail) ? f.title.slice(0, -tail.length) : f.title;
        const parts = [d.reason];
        if (has(d, 'hint')) parts.push(d.hint);
        if (f.cause) parts.push('caused by ' + f.cause);
        return { lead: clip(lead, LEAD_MAX), secondary: parts.join(' \u00B7 ') };
      }
      case 'graph-drift':
        if (!has(d, 'files') || !has(d, 'count')) return fallback;
        return { lead: clip(f.title, LEAD_MAX), secondary: 'Open for the list of ' + d.count + ' file' + (d.count === '1' ? '' : 's') };
      case 'test-seams-enabled':
        return has(d, 'hint') ? { lead: clip(f.title, LEAD_MAX), secondary: d.hint } : fallback;
      case 'question': {
        if (!has(d, 'unit') || !has(d, 'ledger') || !f.title.startsWith(d.unit + ': ')) return fallback;
        const text = f.title.slice(d.unit.length + 2);
        const lead = PATHISH.test(text) ? 'Question from ' + d.unit : clip(text, LEAD_MAX);
        return PATHISH.test(lead) ? fallback : { lead, secondary: d.unit + ' \u00B7 ' + d.ledger };
      }
      case 'unplanned-requirement':
        return has(d, 'requirement')
          ? { lead: labelled('Requirement has no plan', baseName(d.requirement)), secondary: d.requirement }
          : fallback;
      case 'needs-changes':
        return has(d, 'review')
          ? { lead: labelled('Review needs changes', baseName(d.review)), secondary: d.review }
          : fallback;
      case 'blocked-unit':
      case 'blocked-item': {
        const who = f.kind === 'blocked-unit' ? d.unit : d.ref;
        if (!has(d, 'waiting on') || typeof who !== 'string' || who === '') return fallback;
        return { lead: labelled('Blocked work', who), secondary: who + ' waiting on ' + d['waiting on'] };
      }
      default:
        return fallback;
    }
  }

  // Urgent first, then routine, original order inside a tier; a caused finding stays under its root.
  function ordered(findings) {
    const roots = findings.filter((f) => !f.cause);
    const byTier = (t) => roots.filter((f) => tierOf(f) === t);
    const out = [];
    for (const root of [...byTier('urgent'), ...byTier('routine')]) {
      out.push(root);
      for (const c of findings) if (c.cause && c.cause === root.source) out.push(c);
    }
    for (const c of findings) if (c.cause && !out.includes(c)) out.push(c);
    return out;
  }

  function rowText(tier, lead, secondary) {
    const nodes = [el('span', 'tier', TIER_LABEL[tier]), el('span', 'lead', lead)];
    if (secondary) nodes.push(el('span', 'secondary', secondary));
    // A space between the parts keeps extracted text readable ("Urgent Cannot read x ..."); a
    // grid container ignores the whitespace for layout.
    return nodes.flatMap((n, i) => (i === 0 ? [n] : [document.createTextNode(' '), n]));
  }

  function findingItem(f, areaId) {
    const tier = tierOf(f);
    const { lead, secondary } = present(f);
    const li = el('li', 'finding problem tier-' + tier + (f.cause ? ' caused' : ''));
    li.dataset.kind = f.kind;
    li.dataset.id = f.id;
    const d = el('details');
    d.dataset.key = areaId + ':' + f.id;
    d.open = app.open.has(d.dataset.key);
    const summary = el('summary');
    for (const n of rowText(tier, lead, secondary)) summary.appendChild(n);
    d.appendChild(summary);
    const dl = el('dl');
    if (lead.endsWith('\u2026')) addRow(dl, 'title', f.title); // only when the lead was clipped
    const names = Object.keys(f.detail || {});
    for (const name of names) addRow(dl, name, f.detail[name]);
    addRow(dl, 'source', f.source);
    if (f.cause) addRow(dl, 'caused by', f.cause);
    d.appendChild(dl);
    d.appendChild(guidanceFor('forFinding', f));
    li.appendChild(d);
    return li;
  }

  function findingList(items, areaId) {
    const ul = el('ul', 'findings');
    for (const f of items) ul.appendChild(findingItem(f, areaId));
    return ul;
  }

  function noticeItem(n, areaId) {
    const li = el('li', 'notice problem tier-urgent');
    const d = el('details');
    d.dataset.key = areaId + ':notice:' + n.source;
    d.open = app.open.has(d.dataset.key);
    const summary = el('summary');
    for (const node of rowText('urgent', 'Cannot read ' + n.source, n.text)) summary.appendChild(node);
    d.appendChild(summary);
    d.appendChild(guidanceFor('forNotice', n));
    li.appendChild(d);
    return li;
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
      const urgent =
        (area.notices || []).length > 0 || (area.findings || []).some((f) => tierOf(f) === 'urgent');
      const chip = el('span', 'chip ' + (urgent ? 'tier-urgent' : 'tier-routine'), area.count);
      chip.id = 'c-' + area.id;
      chip.setAttribute('role', 'img');
      const nUrgent =
        (area.notices || []).length + (area.findings || []).filter((f) => tierOf(f) === 'urgent').length;
      chip.setAttribute(
        'aria-label',
        area.count + (area.count === 1 ? ' problem' : ' problems') + (nUrgent ? ', ' + nUrgent + ' urgent' : '')
      );
      head.appendChild(chip);
      section.setAttribute('aria-describedby', chip.id);
    }
    section.appendChild(head);

    const notices = area.notices || [];
    if (notices.length) {
      const ul = el('ul', 'notices');
      for (const n of notices) {
        ul.appendChild(noticeItem(n, area.id));
      }
      section.appendChild(ul);
    }

    const findings = ordered(area.findings || []);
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
      const hiddenUrgent = rest.filter((f) => tierOf(f) === 'urgent').length;
      const label = rest.length
        ? rest.length + ' more' + (hiddenUrgent ? ' (' + hiddenUrgent + ' urgent)' : '') +
          (coverage.length ? ' and coverage' : '')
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

  // {kind, text} of the banner, or null when the data is current.
  function bannerState() {
    if (app.failure) {
      return {
        kind: 'fetch-failed',
        text: 'Cannot get current data (' + app.failure + '). What is shown may be out of date.',
      };
    }
    if (app.data && isStale(app.data)) {
      return {
        kind: 'stale',
        text: 'Data is out of date: the oldest check is ' + Math.round(app.data.ageS) +
          ' s old. Nothing shown is current.',
      };
    }
    return null;
  }

  // The bar's text is the summary of one <details>, its guidance the body, so the alert reads once.
  function renderBanner(state) {
    banner.hidden = state === null;
    if (state === null) {
      banner.replaceChildren();
      return;
    }
    const d = details('banner', '\u26A0 ' + state.text);
    d.appendChild(guidanceFor('forBanner', state.kind));
    banner.replaceChildren(d);
  }

  function render() {
    // Read the focused row before anything is rebuilt: the banner is rebuilt too.
    const focusKey = document.activeElement && document.activeElement.parentElement
      ? document.activeElement.parentElement.dataset.key
      : undefined;

    const state = bannerState();
    renderBanner(state);
    const notCurrent = state !== null;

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

    renderInitiatives(notCurrent);

    if (focusKey) {
      for (const d of document.querySelectorAll('details')) {
        if (d.dataset.key === focusKey) {
          d.firstElementChild.focus({ preventScroll: true });
          break;
        }
      }
    }
  }

  function signature() {
    const d = app.data;
    // Page 2's section and the controls' values are part of it: a row that changes between two
    // polls, or a control that changes, must redraw page 2.
    return JSON.stringify([
      app.failure,
      d ? [isStale(d), d.areas, isStale(d) ? Math.round(d.ageS) : 0] : null,
      d ? d.initiatives : null,
      app.prefs,
    ]);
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
      (f.cause === null || isStr(f.cause)) && (f.paths === undefined || strList(f.paths))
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

  // --- page 2: the section's own gate, the route, the remembered controls (plan dashboard4.md 2.6) ---

  // The shell's shape gate; `Initiatives.valid` (when the module is loaded) is the strict one. A
  // bad section fails page 2 only: valid() above never looks at it.
  function validInitiativesShape(x) {
    return (
      isObj(x) && (x.state === 'ok' || x.state === 'unreadable') && isObj(x.coverage) &&
      Array.isArray(x.rows) &&
      x.rows.every((r) => isObj(r) && isStr(r.id) && (r.component === null || isStr(r.component))) &&
      Array.isArray(x.findings) && x.findings.every((f) => isObj(f) && validFinding(f, f.area)) &&
      Array.isArray(x.notices) && x.notices.every((n) => isObj(n) && isStr(n.source) && isStr(n.text))
    );
  }

  const BAD_SECTION = 'Cannot show initiatives: unexpected reply';

  function setHiddenLine(text) {
    initHidden.hidden = !text;
    initHidden.textContent = text || '';
  }

  function showInitiativesNote(text) {
    setHiddenLine('');
    initBody.replaceChildren(el('p', 'muted', text));
  }

  // The component list is data-driven and changes rarely: rebuild the options only when the set
  // changes, so an open dropdown and its focus survive a poll.
  function syncComponents(rows) {
    const names = [...new Set(rows.map((r) => r.component).filter((c) => c !== null && c !== ''))].sort();
    const have = [...ctlComponent.options].slice(1).map((o) => o.value);
    if (names.length !== have.length || names.some((n, i) => n !== have[i])) {
      const opts = [ctlComponent.options[0]];
      for (const n of names) {
        const o = el('option', null, n);
        o.value = n;
        opts.push(o);
      }
      ctlComponent.replaceChildren(...opts);
    }
    // The stored name is only a lookup key into the current set; anything else means All components.
    // With no rows (an unreadable check) the set is unknown: keep the choice until data returns.
    if (names.length > 0 && !names.includes(app.prefs.component)) app.prefs.component = '';
    if (names.includes(app.prefs.component)) ctlComponent.value = app.prefs.component;
    else ctlComponent.value = '';
  }

  function renderInitiatives(notCurrent) {
    const d = app.data;
    if (!d) return showInitiativesNote(app.failure ? 'No data' : 'Loading');
    if (d.initiatives === undefined) return showInitiativesNote('No initiatives data from the server.');
    let ok = false;
    try {
      ok = validInitiativesShape(d.initiatives) &&
        (typeof Initiatives === 'undefined' || Initiatives.valid(d.initiatives) === true);
    } catch (e) {
      ok = false;
    }
    if (!ok) return showInitiativesNote(BAD_SECTION);
    syncComponents(d.initiatives.rows);
    if (typeof Initiatives === 'undefined') {
      return showInitiativesNote('The initiatives list is not available in this version of the page.');
    }
    try {
      // notCurrent: true while the shared banner says the data is stale or failed, so the view must
      // not print an all-clear sentence (the Summary's `hideNothing`); the other seven are the Summary's own helpers.
      const ctx = { el, details, findingItem, noticeItem, guidanceFor, clip, open: app.open, notCurrent };
      Initiatives.render(initBody, d.initiatives, app.prefs, ctx);
    } catch (e) {
      showInitiativesNote(BAD_SECTION);
    }
  }

  // Hash route: #summary (default) and #initiatives; anything else is the summary.
  const ROUTES = ['summary', 'initiatives'];

  function routeFromHash() {
    const h = window.location.hash.slice(1);
    return ROUTES.includes(h) ? h : 'summary';
  }

  function applyRoute(moveFocus) {
    app.route = routeFromHash();
    root.hidden = app.route !== 'summary';
    view.hidden = app.route !== 'initiatives';
    for (const a of navLinks) {
      if (a.getAttribute('href') === '#' + app.route) a.setAttribute('aria-current', 'page');
      else a.removeAttribute('aria-current');
    }
    if (moveFocus) (app.route === 'initiatives' ? viewHead : root).focus({ preventScroll: true });
  }

  // Remembered controls: one versioned key, every stored value checked against the control's own
  // closed set; a blocked or throwing localStorage costs the memory, never the page.
  const PREF_KEY = 'dashboard.initiatives.view.v1';
  const PREF_MAX_RAW = 512;
  const PREF_MAX_COMPONENT = 200;
  const PREF_DEFAULTS = { sort: 'default', stage: 'default', component: '', attention: false }; // component '' = All components: no component can be named ''

  function storeGet() {
    try {
      return window.localStorage.getItem(PREF_KEY);
    } catch (e) {
      return null;
    }
  }

  function storeSet(text) {
    try {
      window.localStorage.setItem(PREF_KEY, text);
    } catch (e) {
      // in-memory only
    }
  }

  const optionValues = (select) => [...select.options].map((o) => o.value);

  function readPrefs() {
    const out = { ...PREF_DEFAULTS };
    const raw = storeGet();
    if (typeof raw !== 'string' || raw.length > PREF_MAX_RAW) return out;
    let o;
    try {
      o = JSON.parse(raw);
    } catch (e) {
      return out;
    }
    if (!isObj(o) || !Object.hasOwn(o, 'v') || o.v !== 1) return out;
    const field = (name) => (Object.hasOwn(o, name) ? o[name] : undefined);
    if (isStr(field('sort')) && optionValues(ctlSort).includes(o.sort)) out.sort = o.sort;
    if (isStr(field('stage')) && optionValues(ctlStage).includes(o.stage)) out.stage = o.stage;
    if (isStr(field('component')) && o.component.length <= PREF_MAX_COMPONENT) out.component = o.component;
    if (field('attention') === true) out.attention = true;
    return out;
  }

  function applyPrefsToControls() {
    ctlSort.value = app.prefs.sort;
    ctlStage.value = app.prefs.stage;
    ctlAttention.checked = app.prefs.attention;
    // the component select holds only "All components" until data arrives; syncComponents applies it
  }

  function onControlChange(ev) {
    // The component select holds only the options of the data seen so far: until it holds the
    // remembered name, a change to another control must write the remembered one through.
    app.prefs = {
      sort: ctlSort.value,
      stage: ctlStage.value,
      component: ev && ev.target === ctlComponent ? ctlComponent.value : app.prefs.component,
      attention: ctlAttention.checked,
    };
    storeSet(JSON.stringify({ v: 1, ...app.prefs }));
    refresh();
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

  app.prefs = readPrefs();
  applyPrefsToControls();
  applyRoute(false);
  window.addEventListener('hashchange', () => applyRoute(true));
  for (const c of [ctlSort, ctlStage, ctlComponent, ctlAttention]) c.addEventListener('change', onControlChange);

  refresh();
  load();
})();
