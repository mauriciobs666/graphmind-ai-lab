// Initiatives page (plan dashboard4.md 2.6): the strict gate for the snapshot's `initiatives`
// section and the view that draws it. Pure in (section, prefs): no request, no storage, no markup
// built from data; every dynamic string reaches the page through ctx.el (textContent only).
const Initiatives = (() => {
  'use strict';

  const STAGES = ['Requirements', 'Design', 'Building', 'Testing', 'Delivered', 'Archived'];
  const FOLDED = new Set(['delivered', 'archived']);
  const STATES = ['open', 'delivered', 'archived'];
  const COVERAGE_KEYS = ['total', 'stage', 'progress', 'blocked', 'changed'];
  const PROGRESS_KEYS = ['done', 'inFlight', 'notStarted', 'other'];
  const CHANGED_RE = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$/;
  const AREAS = ['waiting', 'execution', 'health'];

  // Caps of the gate: anything beyond them is not a snapshot this page can trust (model.py's own
  // row caps, a margin for the row count, and generous ones for the copied findings and notices).
  const MAX_ROWS = 2000;
  const MAX_TEXT = 200;
  const MAX_LIST = 5;
  const MAX_DOCS = 12;
  const MAX_COUNT = 1e9;
  const MAX_FREE = 2000;
  const MAX_FINDINGS = 100;
  const MAX_NOTICES = 20;
  const MAX_PATHS = 20;
  const LEAD_MAX = 80;
  const NOT_RECORDED = 'not recorded';

  const isObj = (x) => x !== null && typeof x === 'object' && !Array.isArray(x);
  const isStr = (x, max) => typeof x === 'string' && x.length <= max;
  const isName = (x) => isStr(x, MAX_TEXT) && x !== '';
  const isCount = (x) => Number.isInteger(x) && x >= 0 && x <= MAX_COUNT;
  const strList = (x, max, each) => Array.isArray(x) && x.length <= max && x.every((s) => isStr(s, each));

  // --- the strict gate ----------------------------------------------------------------------

  function validRow(r, staleDays) {
    if (!isObj(r) || !isName(r.id) || !isName(r.title) || !isName(r.component)) return false;
    if (r.slug !== null && !isName(r.slug)) return false;
    if (!STATES.includes(r.state)) return false;
    if (r.stage !== null && !STAGES.includes(r.stage)) return false;
    const expected = r.stage === 'Delivered' ? 'delivered' : r.stage === 'Archived' ? 'archived' : 'open';
    if (r.state !== expected) return false;
    if (r.progress !== null) {
      if (!isObj(r.progress) || Object.keys(r.progress).length !== PROGRESS_KEYS.length) return false;
      if (!PROGRESS_KEYS.every((k) => Object.hasOwn(r.progress, k) && isCount(r.progress[k]))) return false;
    }
    if (r.blocked !== null) {
      if (!isObj(r.blocked) || !strList(r.blocked.by, MAX_LIST, MAX_TEXT)) return false;
    }
    if (!strList(r.waiting, MAX_LIST, MAX_TEXT)) return false;
    if (!strList(r.docs, MAX_DOCS, MAX_TEXT) || !r.docs.every((d) => d !== '') || !isCount(r.docsMore)) {
      return false;
    }
    if (r.changed !== null && !(isStr(r.changed, 20) && CHANGED_RE.test(r.changed))) return false;
    if ((r.changed === null) !== (r.ageDays === null)) return false;
    if (r.ageDays !== null && !isCount(r.ageDays)) return false;
    if (typeof r.stale !== 'boolean' || typeof r.flagged !== 'boolean') return false;
    if (r.state !== 'open') return !r.stale && !r.flagged;
    if (r.ageDays === null ? r.stale : r.stale !== r.ageDays >= staleDays) return false;
    return r.flagged === ((r.blocked !== null && r.blocked.by.length > 0) || r.waiting.length > 0 || r.stale);
  }

  function validFinding(f) {
    return (
      isObj(f) && isName(f.id) && AREAS.includes(f.area) && isStr(f.kind, MAX_TEXT) &&
      isStr(f.title, MAX_FREE) && isStr(f.source, MAX_TEXT) && isObj(f.detail) &&
      Object.keys(f.detail).length <= 50 && Object.values(f.detail).every((v) => isStr(v, MAX_FREE)) &&
      (f.cause === null || isStr(f.cause, MAX_TEXT)) &&
      (f.paths === undefined || strList(f.paths, MAX_PATHS, MAX_TEXT))
    );
  }

  function validCoverage(c, rows) {
    if (!isObj(c) || Object.keys(c).length !== COVERAGE_KEYS.length) return false;
    if (!COVERAGE_KEYS.every((k) => Object.hasOwn(c, k) && isCount(c[k]) && c[k] <= c.total)) return false;
    // The line is only as honest as its counts: each must equal the rows' own.
    return (
      c.total === rows.length &&
      c.stage === rows.filter((r) => r.stage !== null).length &&
      c.progress === rows.filter((r) => r.progress !== null).length &&
      c.blocked === rows.filter((r) => r.blocked !== null).length &&
      c.changed === rows.filter((r) => r.changed !== null).length
    );
  }

  // True only for a section this page can draw; never throws.
  function valid(s) {
    try {
      if (!isObj(s) || (s.state !== 'ok' && s.state !== 'unreadable')) return false;
      if (!Number.isInteger(s.staleDays) || s.staleDays < 1 || s.staleDays > 3650) return false;
      if (!Array.isArray(s.rows) || s.rows.length > MAX_ROWS) return false;
      if (!s.rows.every((r) => validRow(r, s.staleDays))) return false;
      if (new Set(s.rows.map((r) => r.id)).size !== s.rows.length) return false;
      if (!validCoverage(s.coverage, s.rows)) return false;
      if (!Array.isArray(s.findings) || s.findings.length > MAX_FINDINGS || !s.findings.every(validFinding)) {
        return false;
      }
      if (!Array.isArray(s.notices) || s.notices.length > MAX_NOTICES) return false;
      if (!s.notices.every((n) => isObj(n) && isName(n.source) && isStr(n.text, MAX_FREE))) return false;
      if (s.state === 'unreadable') return s.rows.length === 0 && s.notices.length > 0;
      return true;
    } catch (e) {
      return false;
    }
  }

  // --- order, filter, counts ------------------------------------------------------------------

  const cmp = (a, b) => (a < b ? -1 : a > b ? 1 : 0);

  // Newest first, undated last. The stamps are fixed-width UTC text, so string order is time order.
  function newestFirst(a, b) {
    if (a.changed === b.changed) return 0;
    if (a.changed === null) return 1;
    if (b.changed === null) return -1;
    return a.changed < b.changed ? 1 : -1;
  }

  // FR-9: flagged efforts first, then the most recent change, a tie by ID.
  function byDefault(a, b) {
    return (a.flagged === b.flagged ? 0 : a.flagged ? -1 : 1) || newestFirst(a, b) || cmp(a.id, b.id);
  }

  const stageRank = (r) => (r.stage === null ? STAGES.length : STAGES.indexOf(r.stage));

  // An explicit sort replaces the flagged-first rule; whatever it leaves tied falls back to FR-9's.
  function comparator(sort) {
    if (sort === 'stage') return (a, b) => stageRank(a) - stageRank(b) || byDefault(a, b);
    if (sort === 'component') return (a, b) => cmp(a.component, b.component) || byDefault(a, b);
    if (sort === 'changed') return (a, b) => newestFirst(a, b) || byDefault(a, b);
    return byDefault;
  }

  const needsOwner = (r) => (r.blocked !== null && r.blocked.by.length > 0) || r.waiting.length > 0;

  function passes(r, prefs) {
    if (prefs.stage === 'none' && r.stage !== null) return false;
    if (prefs.stage !== 'default' && prefs.stage !== 'all' && prefs.stage !== 'none' && r.stage !== prefs.stage) {
      return false;
    }
    if (prefs.component !== '' && r.component !== prefs.component) return false;
    return !prefs.attention || needsOwner(r);
  }

  // shown + noStage + other = every registered effort, whatever the prefs. An effort with no stage
  // is counted in noStage (and its "Show them with Stage: Everything" hint) only when Everything
  // would show it, i.e. it passes the component and attention filters; otherwise it is `other`.
  function select(rows, prefs) {
    const out = { shown: [], noStage: [], other: 0 };
    for (const r of rows) {
      if (prefs.stage === 'default' && r.stage === null) {
        if (passes(r, { ...prefs, stage: 'all' })) out.noStage.push(r);
        else out.other += 1;
      } else if (passes(r, prefs)) out.shown.push(r);
      else out.other += 1;
    }
    out.shown.sort(comparator(prefs.sort));
    return out;
  }

  const plural = (n, one, many) => n + ' ' + (n === 1 ? one : many);

  function hiddenText(sel) {
    const parts = [];
    const n = sel.noStage.length;
    if (n > 0) {
      const flagged = sel.noStage.filter((r) => r.flagged).length;
      parts.push(
        plural(n, 'effort', 'efforts') + ' with no recorded stage hidden' +
          (flagged > 0 ? ' (' + flagged + ' flagged)' : '') + '.'
      );
    }
    if (sel.other > 0) {
      parts.push(n > 0 ? sel.other + ' more hidden by your filter.' : plural(sel.other, 'effort', 'efforts') + ' hidden by your filter.');
    }
    if (n > 0) parts.push('Show them with Stage: Everything.');
    return parts.join(' ');
  }

  // --- rows -----------------------------------------------------------------------------------

  function ageText(r) {
    if (r.ageDays === 0) return 'today';
    return plural(r.ageDays, 'day', 'days') + ' ago';
  }

  function progressText(p) {
    if (p === null) return NOT_RECORDED;
    const base = p.done + ' done, ' + p.inFlight + ' in flight, ' + p.notStarted + ' not started';
    return p.other > 0 ? base + ', ' + p.other + ' other' : base;
  }

  function blockedText(b) {
    if (b === null) return NOT_RECORDED;
    return b.by.length > 0 ? b.by.join(', ') : 'nothing unmet';
  }

  function reasons(r) {
    const out = [];
    if (r.blocked !== null && r.blocked.by.length > 0) out.push('Blocked');
    if (r.waiting.length > 0) out.push('Waiting on you');
    if (r.stale) out.push('Stale: ' + r.ageDays + ' days');
    return out.join(' \u00B7 ');
  }

  // The date is the UTC calendar date of the stamp; the age is elapsed time (ageDays), so a change
  // 20 hours ago can read "(today)" next to yesterday's date just after midnight UTC.
  function secondary(r) {
    return [
      'Stage: ' + (r.stage === null ? NOT_RECORDED : r.stage),
      'Progress: ' + progressText(r.progress),
      'Blocked by: ' + blockedText(r.blocked),
      'Changed: ' + (r.changed === null ? NOT_RECORDED : r.changed.slice(0, 10) + ' (' + ageText(r) + ')'),
    ].join(' \u00B7 ');
  }

  function addRow(ctx, dl, name, value) {
    dl.appendChild(ctx.el('dt', null, name));
    dl.appendChild(ctx.el('dd', null, value));
  }

  function listText(items, empty) {
    return items.length > 0 ? items.join('\n') : empty;
  }

  function effortItem(r, ctx) {
    const li = ctx.el('li', 'effort' + (r.flagged ? ' tier-routine' : ''));
    li.dataset.id = r.id;
    li.dataset.state = r.state;
    if (r.flagged) li.dataset.flagged = 'true';
    const d = ctx.el('details');
    d.dataset.key = 'init:' + r.id;
    d.open = ctx.open.has(d.dataset.key);
    const summary = ctx.el('summary');
    const lead = ctx.clip(r.title, LEAD_MAX);
    const nodes = [];
    if (r.flagged) nodes.push(ctx.el('span', 'tier', '\u25CB Routine'));
    nodes.push(ctx.el('span', 'lead', lead));
    if (r.flagged) nodes.push(ctx.el('span', 'reason', reasons(r)));
    nodes.push(ctx.el('span', 'secondary', secondary(r)));
    nodes.forEach((n, i) => {
      if (i > 0) summary.appendChild(document.createTextNode(' '));
      summary.appendChild(n);
    });
    d.appendChild(summary);
    const dl = ctx.el('dl');
    if (lead !== r.title) addRow(ctx, dl, 'title', r.title);
    addRow(ctx, dl, 'ID', r.id);
    addRow(ctx, dl, 'component', r.component);
    addRow(ctx, dl, 'stage', r.stage === null ? NOT_RECORDED : r.stage);
    const docs = r.docs.slice();
    if (r.docsMore > 0) docs.push('and ' + r.docsMore + ' more');
    addRow(ctx, dl, 'documents', listText(docs, NOT_RECORDED));
    addRow(ctx, dl, 'progress', progressText(r.progress));
    addRow(ctx, dl, 'blocked by', r.blocked === null ? NOT_RECORDED : listText(r.blocked.by, 'nothing unmet'));
    addRow(ctx, dl, 'waiting on you', listText(r.waiting, 'nothing'));
    addRow(ctx, dl, 'changed', r.changed === null ? NOT_RECORDED : r.changed + ' (' + ageText(r) + ')');
    d.appendChild(dl);
    li.appendChild(d);
    return li;
  }

  function effortList(rows, ctx) {
    const ul = ctx.el('ul', 'efforts');
    for (const r of rows) ul.appendChild(effortItem(r, ctx));
    return ul;
  }

  // --- the page -------------------------------------------------------------------------------

  function coverageBlock(c, ctx) {
    const t = c.total;
    const line =
      'Recorded: stage ' + c.stage + ' of ' + t + ', progress ' + c.progress + ' of ' + t +
      ', what blocks it ' + c.blocked + ' of ' + t + ', last change ' + c.changed + ' of ' + t;
    const d = ctx.details('init:coverage', line, 'drill');
    d.appendChild(ctx.el('p', 'muted coverage', t - c.stage + ' of ' + t + ' efforts have no recorded stage'));
    d.appendChild(ctx.el('p', 'muted coverage', t - c.progress + ' have no progress recorded (no coordination ledger)'));
    d.appendChild(ctx.el('p', 'muted coverage', t - c.blocked + ' have no dependency recorded, so what blocks them is not recorded'));
    d.appendChild(ctx.el('p', 'muted coverage', t - c.changed + ' have no known change date'));
    return d;
  }

  function hiddenLine(root, text) {
    const view = root.closest('section');
    const line = view ? view.querySelector('#init-hidden') : null;
    if (!line) return;
    line.hidden = text === '';
    line.textContent = text;
  }

  // Draws `section` (already past valid()) into `root` for the controls' `prefs`.
  function render(root, section, prefs, ctx) {
    const frag = document.createDocumentFragment();

    if (section.notices.length > 0) {
      const ul = ctx.el('ul', 'notices');
      for (const n of section.notices) ul.appendChild(ctx.noticeItem(n, 'init'));
      frag.appendChild(ul);
    }
    if (section.findings.length > 0) {
      const ul = ctx.el('ul', 'findings');
      for (const f of section.findings) ul.appendChild(ctx.findingItem(f, 'initf'));
      frag.appendChild(ul);
    }

    let hidden = '';
    if (section.state === 'ok') {
      if (section.rows.length === 0) {
        frag.appendChild(ctx.el('p', 'muted', ctx.notCurrent ? 'Status not current' : 'No registered features'));
      } else {
        frag.appendChild(coverageBlock(section.coverage, ctx));
        const sel = select(section.rows, prefs);
        hidden = hiddenText(sel);
        const open = sel.shown.filter((r) => !FOLDED.has(r.state));
        const folded = sel.shown.filter((r) => FOLDED.has(r.state));
        frag.appendChild(ctx.el('h3', 'sub', 'Open efforts (' + open.length + ')'));
        if (open.length > 0) frag.appendChild(effortList(open, ctx));
        else frag.appendChild(ctx.el('p', 'muted', sel.shown.length === 0 ? 'No efforts match the filters' : 'No open efforts shown'));
        if (folded.length > 0) {
          const d = ctx.details('init:section', 'Delivered and archived (' + folded.length + ')', 'drill');
          d.appendChild(effortList(folded, ctx));
          frag.appendChild(d);
        }
      }
    }
    hiddenLine(root, hidden);
    root.replaceChildren(frag);
  }

  return { valid, render };
})();
