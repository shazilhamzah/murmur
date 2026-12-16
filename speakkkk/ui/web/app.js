/* speakkkk — settings & history window. Vanilla JS, no build step. */
(() => {
  'use strict';

  // ── Theme (applied early to avoid a flash) ────────────────────────────────
  const THEME_KEY = 'speakkkk.theme';
  const darkQuery = matchMedia('(prefers-color-scheme: dark)');
  try {
    const last = localStorage.getItem(THEME_KEY);
    if (last === 'light' || last === 'dark') document.documentElement.dataset.theme = last;
  } catch { /* storage unavailable */ }

  // ── Token & API ───────────────────────────────────────────────────────────
  const TOKEN_KEY = 'speakkkk.t';
  let token = new URLSearchParams(location.search).get('t');
  if (token) {
    try { sessionStorage.setItem(TOKEN_KEY, token); } catch { /* ignore */ }
    history.replaceState(null, '', location.pathname + location.hash);
  } else {
    try { token = sessionStorage.getItem(TOKEN_KEY); } catch { token = null; }
  }

  class ApiError extends Error {
    constructor(message, status) { super(message); this.status = status; }
  }

  async function api(path, { method = 'GET', body } = {}) {
    const init = { method, cache: 'no-store', headers: { 'X-Speakkkk-Token': token || '' } };
    if (body !== undefined) {
      init.headers['Content-Type'] = 'application/json';
      init.body = JSON.stringify(body);
    }
    let res;
    try { res = await fetch(path, init); } catch { throw new ApiError("Can't reach speakkkk.", 0); }
    let data = null;
    try { data = await res.json(); } catch { /* empty body */ }
    if (!res.ok) throw new ApiError((data && data.error) || `Request failed (${res.status}).`, res.status);
    return data;
  }
  const runAction = (name, ...args) => api('/api/action', { method: 'POST', body: { name, args } });

  // ── State ─────────────────────────────────────────────────────────────────
  const S = {
    config: null, status: null, models: [], choices: {}, devices: [], actions: [], version: '',
    page: 'general', connected: false, closing: false,
    hist: { items: [], stats: null, total: 0, q: '', limit: 100, loaded: false, seen: new Set() },
  };
  const PAGES = ['general', 'dictation', 'text', 'history', 'about'];
  const canAct = (name) => S.actions.includes(name);

  // ── DOM helpers ───────────────────────────────────────────────────────────
  const $ = (sel, root = document) => root.querySelector(sel);
  const SVG_NS = 'http://www.w3.org/2000/svg';
  let uidSeq = 0;
  const uid = (p = 'u') => `${p}${++uidSeq}`;

  function h(tag, props, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(props || {})) {
      if (v == null || v === false) continue;
      if (k === 'class') el.className = v;
      else if (k === 'text') el.textContent = v;
      else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2).toLowerCase(), v);
      else if (typeof v !== 'string' && k in el) el[k] = v;
      else el.setAttribute(k, v === true ? '' : String(v));
    }
    add(el, kids);
    return el;
  }
  function add(el, kids) {
    for (const k of kids.flat(Infinity)) {
      if (k == null || k === false) continue;
      el.append(k instanceof Node ? k : document.createTextNode(String(k)));
    }
    return el;
  }
  function icon(name, cls = 'icon') {
    const s = document.createElementNS(SVG_NS, 'svg');
    s.setAttribute('class', cls);
    s.setAttribute('aria-hidden', 'true');
    s.setAttribute('focusable', 'false');
    const u = document.createElementNS(SVG_NS, 'use');
    u.setAttribute('href', `#i-${name}`);
    s.append(u);
    return s;
  }
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  // Reactive bindings: each control registers an updater that reads S.
  let binders = [];
  function bind(fn) { binders.push(fn); fn(); }
  let syncDeferred = false;
  function sync() {
    for (const fn of binders) {
      try { fn(); } catch (e) { console.error(e); }
    }
  }

  // ── Formatting ────────────────────────────────────────────────────────────
  const nf = new Intl.NumberFormat();
  const modelLabel = (id) => (S.models.find((m) => m.id === id) || {}).label || id || '—';
  const deviceLabel = (d) => ({ cuda: 'GPU', cpu: 'CPU', auto: 'Auto' }[String(d || '').toLowerCase()] || (d ? String(d).toUpperCase() : '—'));
  const isMultilingual = (id) => !!id && !id.endsWith('.en') && !id.startsWith('distil');

  function fmtSeconds(v) {
    v = Math.round(v);
    if (v < 60) return `${v} s`;
    const m = Math.floor(v / 60), s = v % 60;
    return s ? `${m} min ${s} s` : `${m} min`;
  }
  function parseTs(ts) {
    const d = new Date(ts);
    return Number.isNaN(d.getTime()) ? null : d;
  }
  function sameDay(a, b) {
    return a.getFullYear() === b.getFullYear() && a.getMonth() === b.getMonth() && a.getDate() === b.getDate();
  }
  function dayLabel(d) {
    const now = new Date();
    const yest = new Date(now); yest.setDate(now.getDate() - 1);
    if (sameDay(d, now)) return 'Today';
    if (sameDay(d, yest)) return 'Yesterday';
    return d.toLocaleDateString(undefined, {
      weekday: 'long', month: 'short', day: 'numeric',
      year: d.getFullYear() !== now.getFullYear() ? 'numeric' : undefined,
    });
  }
  function relTime(d) {
    const now = new Date();
    const s = Math.max(0, (now - d) / 1000);
    if (s < 45) return 'Just now';
    if (s < 3600) return `${Math.max(1, Math.round(s / 60))}m ago`;
    if (sameDay(d, now) && s < 6 * 3600) return `${Math.round(s / 3600)}h ago`;
    return d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
  }

  const KEY_LABELS = {
    ctrl: 'Ctrl', alt: 'Alt', shift: 'Shift', windows: 'Win', win: 'Win', space: 'Space',
    enter: 'Enter', tab: 'Tab', backspace: 'Backspace', delete: 'Del', insert: 'Ins', esc: 'Esc',
    'page up': 'PgUp', 'page down': 'PgDn', up: '↑', down: '↓', left: '←', right: '→',
    'caps lock': 'Caps', 'print screen': 'PrtSc', 'scroll lock': 'ScrLk', pause: 'Pause', home: 'Home', end: 'End',
  };
  const keyLabel = (k) => KEY_LABELS[k] || (k.length === 1 ? k.toUpperCase() : k.replace(/^f(\d+)$/, 'F$1'));
  const splitHotkey = (hk) => String(hk || '').split('+').map((s) => s.trim()).filter(Boolean);
  function kbdCombo(hk, cls = 'kbd') {
    const out = [];
    splitHotkey(hk).forEach((k, i) => {
      if (i) out.push(h('span', { class: 'kbd-plus', 'aria-hidden': 'true' }, '+'));
      out.push(h('kbd', { class: cls }, keyLabel(k)));
    });
    return out;
  }

  // ── Theme ─────────────────────────────────────────────────────────────────
  function applyTheme() {
    const pref = (S.config && S.config.theme) || 'dark';
    const resolved = pref === 'system' ? (darkQuery.matches ? 'dark' : 'light') : pref;
    document.documentElement.dataset.theme = resolved;
    try { localStorage.setItem(THEME_KEY, resolved); } catch { /* ignore */ }
  }
  darkQuery.addEventListener('change', applyTheme);

  // ── Toasts ────────────────────────────────────────────────────────────────
  let toastEl = null, toastTimer = 0;
  function toast(message, kind = 'ok') {
    const region = $('#toasts');
    clearTimeout(toastTimer);
    if (!toastEl || !toastEl.isConnected) {
      toastEl = h('div', { class: 'toast' });
      region.append(toastEl);
    } else {
      toastEl.classList.remove('out');
    }
    toastEl.className = `toast${kind === 'error' ? ' error' : ''}`;
    toastEl.replaceChildren(icon(kind === 'error' ? 'alert' : 'check'), h('span', {}, message));
    const el = toastEl;
    toastTimer = setTimeout(() => {
      el.classList.add('out');
      setTimeout(() => { el.remove(); if (toastEl === el) toastEl = null; }, 170);
    }, kind === 'error' ? 4200 : 1500);
  }

  // ── Confirm dialog ────────────────────────────────────────────────────────
  function confirmDialog({ title, body, ok = 'Confirm' }) {
    const dlg = $('#confirm');
    $('#confirm-title').textContent = title;
    $('#confirm-body').textContent = body;
    $('#confirm-ok').textContent = ok;
    return new Promise((resolve) => {
      const done = (val) => {
        dlg.removeEventListener('cancel', onCancel);
        $('#confirm-ok').onclick = null;
        $('#confirm-cancel').onclick = null;
        if (dlg.open) dlg.close();
        resolve(val);
      };
      const onCancel = (e) => { e.preventDefault(); done(false); };
      dlg.addEventListener('cancel', onCancel);
      $('#confirm-ok').onclick = () => done(true);
      $('#confirm-cancel').onclick = () => done(false);
      dlg.showModal();
      $('#confirm-cancel').focus();
    });
  }

  // ── Saving ────────────────────────────────────────────────────────────────
  async function save(changes, { message = 'Saved' } = {}) {
    const before = S.config;
    S.config = { ...S.config, ...changes };
    if ('theme' in changes) applyTheme();
    sync();
    try {
      const res = await api('/api/config', { method: 'POST', body: { changes } });
      S.config = res.config;
      applyTheme();
      sync();
      if (message) toast(message);
      return true;
    } catch (e) {
      S.config = before;
      applyTheme();
      sync();
      toast(e.message || "Couldn't save.", 'error');
      return false;
    }
  }
  const setter = (key, opts) => (value) => save({ [key]: value }, opts);
  const getter = (key) => () => (S.config ? S.config[key] : undefined);

  // ── Controls ──────────────────────────────────────────────────────────────

  function toggle({ label, get, set, disabled }) {
    const sw = h('button', { class: 'switch', type: 'button', role: 'switch', 'aria-label': label });
    sw.addEventListener('click', () => set(!get()));
    bind(() => {
      sw.setAttribute('aria-checked', String(!!get()));
      if (disabled) sw.disabled = !!disabled();
    });
    return sw;
  }

  function segmented({ label, options, get, set, disabled }) {
    const thumb = h('span', { class: 'seg-thumb', 'aria-hidden': 'true' });
    const root = h('div', { class: 'segmented', role: 'radiogroup', 'aria-label': label }, thumb);
    const btns = options.map((o) => {
      const b = h('button', { class: 'seg-btn', type: 'button', role: 'radio', onclick: () => choose(o.value) }, o.label);
      root.append(b);
      return b;
    });
    function choose(v) { if (v !== get()) set(v); }
    root.addEventListener('keydown', (e) => {
      const dir = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
      if (!dir) return;
      e.preventDefault();
      const i = Math.max(0, options.findIndex((o) => o.value === get()));
      const n = (i + dir + options.length) % options.length;
      choose(options[n].value);
      btns[n].focus();
    });
    let placed = false;
    function place() {
      const i = options.findIndex((o) => o.value === get());
      const b = btns[i];
      if (!b || !b.offsetWidth) { thumb.style.opacity = i < 0 ? '0' : ''; return; }
      if (!placed) thumb.style.transition = 'none';
      thumb.style.opacity = '';
      thumb.style.width = `${b.offsetWidth}px`;
      thumb.style.transform = `translateX(${b.offsetLeft}px)`;
      if (!placed) { void thumb.offsetWidth; thumb.style.transition = ''; placed = true; }
    }
    bind(() => {
      const v = get();
      let any = false;
      btns.forEach((b, i) => {
        const on = options[i].value === v;
        any = any || on;
        b.setAttribute('aria-checked', String(on));
        b.tabIndex = on ? 0 : -1;
      });
      if (!any) btns[0].tabIndex = 0;
      if (disabled) {
        const off = !!disabled();
        root.classList.toggle('is-disabled', off);
        btns.forEach((b) => { b.disabled = off; });
      }
      place();
    });
    new ResizeObserver(place).observe(root);
    return root;
  }

  // Select menu (custom listbox)
  let openMenu = null;
  function closeMenu(returnFocus = false) {
    if (!openMenu) return;
    const m = openMenu;
    openMenu = null;
    m.menu.remove();
    m.btn.setAttribute('aria-expanded', 'false');
    if (returnFocus) m.btn.focus();
  }
  document.addEventListener('pointerdown', (e) => {
    if (openMenu && !openMenu.menu.contains(e.target) && !openMenu.btn.contains(e.target)) closeMenu();
  }, true);
  window.addEventListener('resize', () => closeMenu());
  window.addEventListener('blur', () => closeMenu());

  function select({ label, options, get, set, disabled }) {
    const valueEl = h('span', { class: 'select-value' });
    const btn = h('button', {
      class: 'select-btn', type: 'button', 'aria-haspopup': 'listbox', 'aria-expanded': 'false', 'aria-label': label,
    }, valueEl, icon('chevron', 'icon icon-sm'));
    const opts = () => (typeof options === 'function' ? options() : options);
    bind(() => {
      const cur = get();
      const o = opts().find((x) => x.value === cur);
      valueEl.textContent = o ? o.label : (cur == null ? '—' : String(cur));
      if (disabled) btn.disabled = !!disabled();
    });
    btn.addEventListener('click', () => (openMenu && openMenu.btn === btn ? closeMenu() : open()));
    btn.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); open(); }
    });

    function open() {
      closeMenu();
      const list = opts();
      const cur = get();
      const id = uid('m');
      const menu = h('div', { class: 'menu', role: 'listbox', tabindex: '-1', 'aria-label': label });
      let active = Math.max(0, list.findIndex((o) => o.value === cur));
      const items = list.map((o, i) => h('div', {
        class: 'menu-item', role: 'option', id: `${id}-${i}`, 'aria-selected': String(o.value === cur),
        onclick: () => pick(i), onpointermove: () => setActive(i, false),
      }, icon('check'), h('span', { class: 'menu-label' }, o.label), o.hint ? h('span', { class: 'menu-hint' }, o.hint) : null));
      add(menu, items);
      document.body.append(menu);

      const r = btn.getBoundingClientRect();
      menu.style.minWidth = `${r.width}px`;
      const mh = menu.offsetHeight, mw = menu.offsetWidth;
      const below = innerHeight - r.bottom - 8;
      if (below < mh && r.top > below) { menu.style.top = `${Math.max(8, r.top - mh - 4)}px`; menu.classList.add('up'); }
      else menu.style.top = `${r.bottom + 4}px`;
      const left = mw > r.width + 1 ? r.right - mw : r.left;
      menu.style.left = `${Math.max(8, Math.min(left, innerWidth - 8 - mw))}px`;
      btn.setAttribute('aria-expanded', 'true');
      openMenu = { btn, menu };

      let typed = '', typedAt = 0;
      function setActive(i, scroll = true) {
        active = i;
        items.forEach((it, j) => it.classList.toggle('active', j === i));
        if (items[i]) {
          menu.setAttribute('aria-activedescendant', items[i].id);
          if (scroll) items[i].scrollIntoView({ block: 'nearest' });
        }
      }
      function pick(i) {
        const v = list[i].value;
        closeMenu(true);
        if (v !== get()) set(v);
      }
      menu.addEventListener('keydown', (e) => {
        switch (e.key) {
          case 'ArrowDown': e.preventDefault(); setActive(Math.min(items.length - 1, active + 1)); break;
          case 'ArrowUp': e.preventDefault(); setActive(Math.max(0, active - 1)); break;
          case 'Home': e.preventDefault(); setActive(0); break;
          case 'End': e.preventDefault(); setActive(items.length - 1); break;
          case 'Enter': case ' ': e.preventDefault(); pick(active); break;
          case 'Escape': e.preventDefault(); e.stopPropagation(); closeMenu(true); break;
          case 'Tab': closeMenu(); break;
          default:
            if (e.key.length === 1 && !e.ctrlKey && !e.altKey) {
              const now = Date.now();
              typed = now - typedAt > 700 ? e.key.toLowerCase() : typed + e.key.toLowerCase();
              typedAt = now;
              const hit = list.findIndex((o) => o.label.toLowerCase().startsWith(typed));
              if (hit >= 0) setActive(hit);
            }
        }
      });
      setActive(active);
      menu.focus({ preventScroll: true });
    }
    return btn;
  }

  // Hotkey recorder
  const MOD_ORDER = ['ctrl', 'alt', 'shift', 'windows'];
  const MOD_KEYS = { Control: 'ctrl', Alt: 'alt', Shift: 'shift', Meta: 'windows', OS: 'windows' };
  const CODE_KEYS = {
    Space: 'space', Enter: 'enter', NumpadEnter: 'enter', Tab: 'tab', Backspace: 'backspace', Delete: 'delete',
    Insert: 'insert', Home: 'home', End: 'end', PageUp: 'page up', PageDown: 'page down', ArrowUp: 'up',
    ArrowDown: 'down', ArrowLeft: 'left', ArrowRight: 'right', CapsLock: 'caps lock', Backquote: '`',
    Minus: '-', Equal: '=', BracketLeft: '[', BracketRight: ']', Backslash: '\\', Semicolon: ';', Quote: "'",
    Comma: ',', Period: '.', Slash: '/', PrintScreen: 'print screen', ScrollLock: 'scroll lock', Pause: 'pause',
  };
  function codeToKey(e) {
    const c = e.code || '';
    if (/^Key[A-Z]$/.test(c)) return c.slice(3).toLowerCase();
    if (/^Digit\d$/.test(c)) return c.slice(5);
    if (/^Numpad\d$/.test(c)) return c.slice(6);
    if (/^F\d{1,2}$/.test(c)) return c.toLowerCase();
    return CODE_KEYS[c] || null;
  }
  const orderMods = (set) => MOD_ORDER.filter((m) => set.has(m));

  function hotkeyRecorder({ label, get, set }) {
    const keys = h('span', { class: 'hotkey-keys' });
    const btn = h('button', { class: 'hotkey', type: 'button', 'aria-label': label, title: 'Click to change' }, keys);
    let recording = false, held = new Set(), peak = [], hintTimer = 0, hintText = '';
    let plain = null;  // a non-modifier key held down, waiting for a second key (e.g. PgDn → Right)

    function render() {
      keys.replaceChildren();
      const combo = recording ? orderMods(held) : splitHotkey(get());
      if (recording && (hintText || !combo.length)) {
        keys.append(h('span', { class: 'hotkey-hint' }, hintText || 'Press keys…'));
        return;
      }
      add(keys, kbdCombo(combo.join('+')));
    }
    function start() {
      recording = true; held = new Set(); peak = []; hintText = ''; plain = null;
      btn.classList.add('recording');
      btn.setAttribute('aria-label', `${label}. Recording — press the new shortcut, or Escape to cancel.`);
      render();
    }
    function stop() {
      recording = false; hintText = ''; clearTimeout(hintTimer);
      btn.classList.remove('recording');
      btn.setAttribute('aria-label', `${label}: ${splitHotkey(get()).join(' + ')}`);
      render();
    }
    function hint(text) {
      hintText = text; render();
      clearTimeout(hintTimer);
      hintTimer = setTimeout(() => { hintText = ''; if (recording) render(); }, 1600);
    }
    function commit(combo) {
      stop();
      if (combo !== get()) set(combo);
    }
    btn.addEventListener('click', () => (recording ? stop() : start()));
    btn.addEventListener('blur', () => { if (recording) stop(); });
    btn.addEventListener('keydown', (e) => {
      if (!recording) return;
      e.preventDefault(); e.stopPropagation();
      if (e.repeat) return;
      if (e.key === 'Escape' && !held.size) { stop(); return; }
      const mod = MOD_KEYS[e.key];
      if (mod) {
        held.add(mod);
        if (held.size > peak.length) peak = orderMods(held);
        hintText = '';
        render();
        return;
      }
      const k = codeToKey(e);
      if (!k) return;
      const mods = new Set(held);
      if (e.ctrlKey) mods.add('ctrl');
      if (e.altKey) mods.add('alt');
      if (e.shiftKey) mods.add('shift');
      if (e.metaKey) mods.add('windows');
      const list = orderMods(mods);
      if (!list.length && !/^f\d+$/.test(k)) {
        if (plain && plain !== k) { commit([plain, k].join('+')); return; }   // two-key combo
        plain = k;
        hint(`Hold ${k}, then press a second key`);
        return;
      }
      commit([...list, k].join('+'));
    });
    btn.addEventListener('keyup', (e) => {
      if (!recording) return;
      e.preventDefault();
      const mod = MOD_KEYS[e.key];
      if (!mod) {
        if (plain && codeToKey(e) === plain) { plain = null; hint('Add Ctrl, Alt, Shift or Win — or hold two keys'); }
        return;
      }
      held.delete(mod);
      if (!held.size && peak.length >= 2) { commit(peak.join('+')); return; }
      if (!held.size) peak = [];
      render();
    });
    bind(() => { if (!recording) { btn.setAttribute('aria-label', `${label}: ${splitHotkey(get()).join(' + ')}`); render(); } });
    return btn;
  }

  // Chips editor (vocabulary)
  function chipsEditor({ label, get, set, placeholder }) {
    const list = h('span', { class: 'chips-list' });
    const input = h('input', {
      class: 'chips-input', type: 'text', placeholder, 'aria-label': label, spellcheck: 'false', autocomplete: 'off',
    });
    const box = h('div', { class: 'chips' }, list, input);
    box.addEventListener('mousedown', (e) => { if (e.target === box || e.target === list) { e.preventDefault(); input.focus(); } });
    let shown = null;

    function words() { return Array.isArray(get()) ? get() : []; }
    function addWords(raw) {
      const cur = words();
      const seen = new Set(cur.map((w) => w.toLowerCase()));
      const fresh = [];
      for (let w of raw.split(/[,\n;]/)) {
        w = w.replace(/\s+/g, ' ').trim();
        if (w && !seen.has(w.toLowerCase())) { seen.add(w.toLowerCase()); fresh.push(w); }
      }
      input.value = '';
      if (fresh.length) set([...cur, ...fresh]);
    }
    function removeAt(i) {
      const cur = words().slice();
      cur.splice(i, 1);
      set(cur);
    }
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ',') {
        e.preventDefault();
        if (input.value.trim()) addWords(input.value);
      } else if (e.key === 'Backspace' && !input.value && words().length) {
        e.preventDefault();
        removeAt(words().length - 1);
      }
    });
    input.addEventListener('paste', (e) => {
      const text = (e.clipboardData || window.clipboardData).getData('text');
      if (/[,\n;]/.test(text)) { e.preventDefault(); addWords(input.value + text); }
    });
    input.addEventListener('blur', () => { if (input.value.trim()) addWords(input.value); });

    bind(() => {
      const ws = words();
      const key = JSON.stringify(ws);
      if (shown && shown.key === key) return;
      const prev = shown ? new Set(shown.words) : null;
      list.replaceChildren(...ws.map((w, i) => h('span', { class: `chip${prev && !prev.has(w) ? ' chip-new' : ''}` },
        h('span', {}, w),
        h('button', { type: 'button', 'aria-label': `Remove ${w}`, title: 'Remove', onclick: (e) => { e.stopPropagation(); removeAt(i); } }, icon('x')))));
      input.placeholder = ws.length ? 'Add another…' : placeholder;
      shown = { key, words: ws.slice() };
    });
    return box;
  }

  // Key → value editor (replacements)
  function kvEditor({ get, set }) {
    const head = h('div', { class: 'kv-head', 'aria-hidden': 'true' },
      h('span', {}, 'When I say'), h('span'), h('span', {}, 'Type'), h('span'));
    const rowsEl = h('div', { class: 'kv-rows' });
    const empty = h('div', { class: 'kv-empty' }, 'No replacements yet.');
    const addBtn = h('button', { class: 'btn', type: 'button', onclick: () => { rows.push({ k: '', v: '' }); render(rows.length - 1); } },
      icon('plus'), 'Add replacement');
    const root = h('div', { class: 'kv' }, head, rowsEl, empty, h('div', { class: 'kv-foot' }, addBtn));
    let rows = [];

    const current = () => (get() && typeof get() === 'object' ? get() : {});
    function fromConfig() { rows = Object.entries(current()).map(([k, v]) => ({ k, v })); }
    function commit() {
      const obj = {};
      for (const r of rows) { const k = r.k.trim(); if (k) obj[k] = r.v; }
      if (JSON.stringify(obj) !== JSON.stringify(current())) set(obj);
    }
    function rowEl(r, i) {
      const k = h('input', { class: 'input', type: 'text', value: r.k, placeholder: 'gee pee tee', 'aria-label': `Spoken phrase ${i + 1}`, spellcheck: 'false', autocomplete: 'off' });
      const v = h('input', { class: 'input', type: 'text', value: r.v, placeholder: 'GPT', 'aria-label': `Replacement ${i + 1}`, spellcheck: 'false', autocomplete: 'off' });
      k.addEventListener('input', () => { r.k = k.value; });
      v.addEventListener('input', () => { r.v = v.value; });
      for (const inp of [k, v]) {
        inp.addEventListener('change', commit);
        inp.addEventListener('keydown', (e) => {
          if (e.key === 'Enter') { e.preventDefault(); (inp === k ? v : inp).focus(); if (inp === v) inp.blur(); }
        });
      }
      const del = h('button', {
        class: 'icon-btn danger', type: 'button', 'aria-label': `Remove replacement ${i + 1}`, title: 'Remove',
        onclick: () => { rows.splice(i, 1); render(); commit(); },
      }, icon('trash'));
      return h('div', { class: 'kv-row' }, k, h('span', { class: 'arrow', 'aria-hidden': 'true' }, icon('arrow-right')), v, del);
    }
    function render(focusIdx) {
      rowsEl.replaceChildren(...rows.map(rowEl));
      empty.hidden = rows.length > 0;
      head.hidden = rows.length === 0;
      if (focusIdx != null) { const inp = rowsEl.children[focusIdx]?.querySelector('input'); if (inp) inp.focus(); }
    }
    bind(() => { if (!root.contains(document.activeElement)) { fromConfig(); render(); } });
    return root;
  }

  function slider({ label, min, max, step, get, set, format }) {
    const input = h('input', { class: 'slider', type: 'range', 'aria-label': label });
    input.min = String(min); input.max = String(max); input.step = String(step);
    const out = h('output', { class: 'slider-value' });
    function paint(v) {
      const pct = ((v - min) / (max - min)) * 100;
      input.style.setProperty('--pct', `${Math.max(0, Math.min(100, pct))}%`);
      out.textContent = format(v);
      input.setAttribute('aria-valuetext', format(v));
    }
    input.addEventListener('input', () => paint(+input.value));
    input.addEventListener('change', () => set(+input.value));
    bind(() => {
      if (document.activeElement === input && input.matches(':active')) return;
      const v = Math.max(min, Math.min(max, +get() || min));
      input.value = String(v);
      paint(+input.value);
    });
    return h('div', { class: 'slider-wrap' }, input, out);
  }

  // ── Layout builders ───────────────────────────────────────────────────────

  function pageHead(title, sub) {
    return h('header', { class: 'page-head' }, h('h1', { class: 'page-title' }, title), sub ? h('p', { class: 'page-sub' }, sub) : null);
  }
  function section(title, ...content) {
    let note = null;
    if (content.length && typeof content[0] === 'string') note = content.shift();
    return h('section', { class: 'section' },
      title ? h('div', { class: 'section-head' }, h('h2', { class: 'section-title' }, title), note ? h('span', { class: 'section-note' }, note) : null) : null,
      ...content);
  }
  const card = (...kids) => h('div', { class: 'card' }, ...kids);

  function row(label, desc, control, { disabled, block = false } = {}) {
    const descEl = h('div', { class: 'row-desc' });
    const el = h('div', { class: block ? 'row-block' : 'row' },
      h('div', { class: 'row-text' }, h('div', { class: 'row-label' }, label), descEl),
      block ? control : h('div', { class: 'row-control' }, control));
    if (typeof desc === 'function') bind(() => { descEl.textContent = desc(); });
    else if (desc) descEl.textContent = desc;
    else descEl.remove();
    if (disabled) bind(() => el.classList.toggle('is-disabled', !!disabled()));
    return el;
  }

  // ── Pages ─────────────────────────────────────────────────────────────────

  const HISTORY_SIZES = [100, 250, 500, 1000, 5000, 10000];

  function pageGeneral() {
    const histOptions = () => {
      const cur = S.config.history_size;
      const vals = HISTORY_SIZES.includes(cur) ? HISTORY_SIZES : [...HISTORY_SIZES, cur].sort((a, b) => a - b);
      return vals.map((v) => ({ value: v, label: v === 0 ? "Don't keep history" : `Last ${nf.format(v)}` }));
    };
    return [
      pageHead('General', 'Shortcut, appearance and startup.'),
      section('Shortcut', card(
        row('Dictation shortcut', 'Works everywhere in Windows. Click to record a new one.',
          hotkeyRecorder({ label: 'Dictation shortcut', get: getter('hotkey'), set: setter('hotkey') })),
        row('Mode',
          () => (S.config.mode === 'hold'
            ? 'Hold the shortcut while you talk, release to finish.'
            : 'Press once to start listening, press again to finish.'),
          segmented({
            label: 'Mode', get: getter('mode'), set: setter('mode'),
            options: [{ value: 'toggle', label: 'Toggle' }, { value: 'hold', label: 'Hold' }],
          })),
      )),
      section('Appearance', card(
        row('Theme', 'Follow Windows, or choose light or dark.', segmented({
          label: 'Theme', get: getter('theme'), set: setter('theme'),
          options: [{ value: 'system', label: 'System' }, { value: 'light', label: 'Light' }, { value: 'dark', label: 'Dark' }],
        })),
        row('Status overlay', 'A small pill shows while listening and transcribing.',
          toggle({ label: 'Status overlay', get: getter('overlay'), set: setter('overlay') })),
        row('Live captions', 'See your words in the overlay as you speak. Uses more CPU while you talk.',
          toggle({ label: 'Live captions', get: getter('live_captions'), set: setter('live_captions'),
            disabled: () => !S.config.overlay }), { disabled: () => !S.config.overlay }),
        row('Overlay position', 'Where the pill sits on your screen.', segmented({
          label: 'Overlay position', get: getter('overlay_position'), set: setter('overlay_position'),
          disabled: () => !S.config.overlay,
          options: [{ value: 'bottom', label: 'Bottom' }, { value: 'top', label: 'Top' }],
        }), { disabled: () => !S.config.overlay }),
        row('Sounds', 'Soft chimes when listening starts and stops.',
          toggle({ label: 'Sounds', get: getter('sounds'), set: setter('sounds') })),
      )),
      section('System', card(
        row('Start with Windows', 'Open quietly in the tray when you sign in.',
          toggle({ label: 'Start with Windows', get: getter('start_with_windows'), set: setter('start_with_windows') })),
        row('History', 'How many recent dictations to keep on this PC.',
          select({ label: 'History size', get: getter('history_size'), set: setter('history_size'), options: histOptions })),
      )),
    ];
  }

  function modelCards() {
    const grid = h('div', { class: 'models', role: 'radiogroup', 'aria-label': 'Speech model' });
    const cards = S.models.map((m) => {
      const badge = h('span', { class: 'badge' });
      const b = h('button', { class: 'model', type: 'button', role: 'radio', onclick: () => pick(m.id) },
        h('span', { class: 'model-name' }, m.label),
        h('span', { class: 'model-size' }, m.size),
        h('span', { class: 'model-note' }, m.note),
        badge);
      grid.append(b);
      return { m, b, badge };
    });
    function pick(id) { if (id !== S.config.model) save({ model: id }, { message: `Switching to ${modelLabel(id)}` }); }
    grid.addEventListener('keydown', (e) => {
      const step = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: 3, ArrowUp: -3 }[e.key];
      if (!step) return;
      e.preventDefault();
      const i = cards.findIndex((c) => c.b === document.activeElement);
      const n = Math.max(0, Math.min(cards.length - 1, (i < 0 ? 0 : i) + step));
      cards[n].b.focus();
    });
    bind(() => {
      const cur = S.config.model;
      const loading = S.status && S.status.state === 'loading';
      let any = false;
      for (const { m, b, badge } of cards) {
        const on = m.id === cur;
        any = any || on;
        b.setAttribute('aria-checked', String(on));
        b.tabIndex = on ? 0 : -1;
        badge.hidden = !on;
        badge.className = on && loading ? 'badge loading' : 'badge';
        badge.textContent = on && loading ? 'Loading' : 'Current';
      }
      if (!any && cards[0]) cards[0].b.tabIndex = 0;
    });
    return grid;
  }

  function engineLine() {
    const text = h('span', { class: 'engine-text' });
    const reload = canAct('reload_model') ? h('button', {
      class: 'btn btn-quiet', type: 'button',
      onclick: async () => {
        try { await runAction('reload_model'); toast('Reloading model'); } catch (e) { toast(e.message, 'error'); }
      },
    }, icon('refresh'), 'Reload') : null;
    bind(() => {
      const st = S.status || {};
      const strong = (t) => h('strong', {}, t);
      let parts;
      if (st.state === 'loading') parts = ['Loading ', strong(modelLabel(st.model || S.config.model)), '…'];
      else if (st.model_loaded) {
        parts = ['Running ', strong(modelLabel(st.model)), ' on ', strong(deviceLabel(st.device))];
        if (st.compute_type) parts.push(` · ${st.compute_type}`);
      } else if (st.state === 'error') parts = [st.message || 'The model failed to load.'];
      else parts = ['Model loads on first use. Larger models download once.'];
      text.replaceChildren(...parts.map((p) => (typeof p === 'string' ? document.createTextNode(p) : p)));
    });
    return h('div', { class: 'engine-line' }, icon('chip'), text, h('span', { class: 'spacer' }), reload);
  }

  const LANGUAGES = [
    ['auto', 'Detect automatically'], ['en', 'English'], ['es', 'Spanish'], ['fr', 'French'], ['de', 'German'],
    ['it', 'Italian'], ['pt', 'Portuguese'], ['nl', 'Dutch'], ['pl', 'Polish'], ['tr', 'Turkish'], ['ru', 'Russian'],
    ['uk', 'Ukrainian'], ['ar', 'Arabic'], ['hi', 'Hindi'], ['ur', 'Urdu'], ['ja', 'Japanese'], ['ko', 'Korean'], ['zh', 'Chinese'],
  ];

  function pageDictation() {
    const multi = () => isMultilingual(S.config.model);
    const langOptions = () => {
      const list = LANGUAGES.map(([value, label]) => ({ value, label }));
      if (!list.some((o) => o.value === S.config.language)) list.push({ value: S.config.language, label: S.config.language });
      return list;
    };
    const computeLabels = { auto: 'Automatic', int8: 'int8', int8_float16: 'int8 + float16', float16: 'float16', float32: 'float32' };
    const computeOptions = (S.choices.compute_types || Object.keys(computeLabels)).map((v) => ({ value: v, label: computeLabels[v] || v }));
    const threadOptions = () => {
      const vals = [0, 2, 4, 6, 8, 12, 16];
      const cur = S.config.cpu_threads;
      if (!vals.includes(cur)) vals.push(cur);
      return vals.sort((a, b) => a - b).map((v) => ({ value: v, label: v === 0 ? 'Automatic' : `${v} threads` }));
    };
    const deviceOptions = () => {
      const list = [{ value: null, label: 'System default' }, ...S.devices.map((d) => ({ value: d, label: d }))];
      const cur = S.config.input_device;
      if (cur && !S.devices.includes(cur)) list.push({ value: cur, label: cur, hint: 'Not connected' });
      return list;
    };
    const refresh = h('button', {
      class: 'icon-btn', type: 'button', 'aria-label': 'Refresh microphones', title: 'Refresh',
      onclick: async () => {
        refresh.classList.remove('spin'); void refresh.offsetWidth; refresh.classList.add('spin');
        try {
          const res = await runAction('list_input_devices');
          if (Array.isArray(res.result)) S.devices = res.result;
          sync();
        } catch (e) { toast(e.message, 'error'); }
      },
    }, icon('refresh'));

    return [
      pageHead('Dictation', 'Speech model, engine and microphone.'),
      section('Model', 'Downloaded once, then fully offline', card(modelCards(), engineLine())),
      section('Engine', card(
        row('Processor', 'Auto uses an NVIDIA GPU when one is available.', segmented({
          label: 'Processor', get: getter('device'), set: setter('device'),
          options: [{ value: 'auto', label: 'Auto' }, { value: 'cpu', label: 'CPU' }, { value: 'cuda', label: 'GPU' }],
        })),
        row('Precision', 'Lower precision is faster and lighter on memory.',
          select({ label: 'Precision', get: getter('compute_type'), set: setter('compute_type'), options: computeOptions })),
        row('Language',
          () => (multi() ? 'The language you speak, or let the model detect it.' : 'This model is English-only. Pick a multilingual model to change it.'),
          select({ label: 'Language', get: getter('language'), set: setter('language'), options: langOptions, disabled: () => !multi() }),
          { disabled: () => !multi() }),
        row('CPU threads', 'Used when running on the CPU.',
          select({ label: 'CPU threads', get: getter('cpu_threads'), set: setter('cpu_threads'), options: threadOptions })),
      )),
      section('Microphone', card(
        row('Input device', 'The microphone speakkkk listens to.', [
          canAct('list_input_devices') ? refresh : null,
          select({ label: 'Input device', get: getter('input_device'), set: setter('input_device'), options: deviceOptions }),
        ]),
        row('Maximum length', 'Listening stops automatically after this long.', slider({
          label: 'Maximum recording length', min: 15, max: 900, step: 15,
          get: getter('max_record_seconds'), set: setter('max_record_seconds'), format: fmtSeconds,
        })),
      )),
    ];
  }

  function pageText() {
    return [
      pageHead('Text', 'How your words are cleaned up before they land.'),
      section('Cleanup', card(
        row('Remove filler words', 'Drops “um”, “uh” and “er”.',
          toggle({ label: 'Remove filler words', get: getter('remove_fillers'), set: setter('remove_fillers') })),
        row('Voice commands', 'Say “new line”, “period” or “comma” to insert them.',
          toggle({ label: 'Voice commands', get: getter('voice_commands'), set: setter('voice_commands') })),
        row('Auto-capitalize', 'Capitalize the first word of each sentence.',
          toggle({ label: 'Auto-capitalize', get: getter('auto_capitalize'), set: setter('auto_capitalize') })),
        row('Trailing space', 'Add a space after each dictation so the next one flows on.',
          toggle({ label: 'Trailing space', get: getter('trailing_space'), set: setter('trailing_space') })),
      )),
      section('Vocabulary', card(
        row('Custom words', 'Names, jargon and acronyms the model should expect.',
          chipsEditor({ label: 'Custom words', get: getter('vocabulary'), set: setter('vocabulary'), placeholder: 'Add a word and press Enter' }),
          { block: true }),
      )),
      section('Replacements', card(
        row('Replace what you say', 'Swap a spoken phrase for the exact text you want.',
          kvEditor({ get: getter('replacements'), set: setter('replacements') }), { block: true }),
      )),
      section('Output', card(
        row('Insert method', 'Paste is instant. Type sends keystrokes, for apps that block pasting.', segmented({
          label: 'Insert method', get: getter('inject_method'), set: setter('inject_method'),
          options: [{ value: 'paste', label: 'Paste' }, { value: 'type', label: 'Type' }],
        })),
        row('Restore clipboard', 'Put back whatever you had copied after pasting.',
          toggle({ label: 'Restore clipboard', get: getter('restore_clipboard'), set: setter('restore_clipboard'), disabled: () => S.config.inject_method !== 'paste' }),
          { disabled: () => S.config.inject_method !== 'paste' }),
      )),
    ];
  }

  // ── History page ──────────────────────────────────────────────────────────

  let histEls = null;
  let histReq = 0;

  async function loadHistory({ more = false } = {}) {
    const st = S.hist;
    if (more) st.limit += 100;
    const req = ++histReq;
    try {
      const data = await api(`/api/history?limit=${st.limit}&q=${encodeURIComponent(st.q)}`);
      if (req !== histReq) return;
      st.items = data.items || [];
      st.total = data.total || 0;
      st.stats = data.stats;
      st.loaded = true;
      renderHistory();
    } catch (e) {
      if (req === histReq) toast(e.message, 'error');
    }
  }

  function statTile(label) {
    const value = h('div', { class: 'stat-value' }, '—');
    return { el: h('div', { class: 'stat' }, h('div', { class: 'stat-label' }, label), value), value };
  }

  function pageHistory() {
    const tiles = {
      words: statTile('Words dictated'),
      today: statTile('Words today'),
      latency: statTile('Avg. latency'),
      count: statTile('Recordings'),
    };
    const input = h('input', {
      class: 'input', type: 'search', placeholder: 'Search your dictations', 'aria-label': 'Search history',
      spellcheck: 'false', autocomplete: 'off', value: S.hist.q,
    });
    const clearSearch = h('button', { class: 'icon-btn clear', type: 'button', 'aria-label': 'Clear search', title: 'Clear', hidden: !S.hist.q }, icon('x'));
    let t = 0;
    input.addEventListener('input', () => {
      clearSearch.hidden = !input.value;
      clearTimeout(t);
      t = setTimeout(() => { S.hist.q = input.value.trim(); S.hist.limit = 100; loadHistory(); }, 160);
    });
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && input.value) { e.preventDefault(); e.stopPropagation(); input.value = ''; input.dispatchEvent(new Event('input')); }
    });
    clearSearch.addEventListener('click', () => { input.value = ''; input.dispatchEvent(new Event('input')); input.focus(); });
    const clearAll = h('button', {
      class: 'btn btn-danger', type: 'button',
      onclick: async () => {
        const ok = await confirmDialog({
          title: 'Clear all history?',
          body: 'Every saved dictation will be permanently deleted from this PC. This can’t be undone.',
          ok: 'Clear history',
        });
        if (!ok) return;
        try {
          await api('/api/history/clear', { method: 'POST', body: {} });
          toast('History cleared');
          S.hist.seen = new Set();
          loadHistory();
        } catch (e) { toast(e.message, 'error'); }
      },
    }, icon('trash'), 'Clear all');
    const list = h('div', { class: 'history-list' });
    const more = h('div', { class: 'more' });
    histEls = { tiles, list, more, clearAll, input };

    if (S.hist.loaded) queueMicrotask(renderHistory);
    loadHistory();

    return [
      pageHead('History', 'Everything you’ve dictated, kept only on this PC.'),
      h('div', { class: 'stats' }, Object.values(tiles).map((x) => x.el)),
      h('div', { class: 'toolbar' },
        h('div', { class: 'search' }, icon('search'), input, clearSearch),
        clearAll),
      list,
      more,
    ];
  }

  function highlight(text, q) {
    if (!q) return [text];
    const out = [];
    const lower = text.toLowerCase(), needle = q.toLowerCase();
    let i = 0;
    for (;;) {
      const j = lower.indexOf(needle, i);
      if (j < 0) { out.push(text.slice(i)); break; }
      if (j > i) out.push(text.slice(i, j));
      out.push(h('mark', {}, text.slice(j, j + needle.length)));
      i = j + needle.length;
    }
    return out;
  }

  function renderStats() {
    if (!histEls) return;
    const s = S.hist.stats || {};
    const { tiles } = histEls;
    tiles.words.value.textContent = nf.format(s.words || 0);
    tiles.today.value.textContent = nf.format(s.words_today || 0);
    tiles.count.value.textContent = nf.format(s.count || 0);
    tiles.latency.value.replaceChildren(
      s.count ? document.createTextNode((s.avg_latency_s || 0).toFixed(2)) : document.createTextNode('—'),
      s.count ? h('small', {}, 's') : '',
    );
  }

  function entryEl(item, fresh) {
    const d = parseTs(item.ts);
    const time = h('time', { datetime: item.ts || '', title: d ? d.toLocaleString() : '', 'data-ts': item.ts || '' }, d ? relTime(d) : '');
    const parts = [time];
    const words = item.words ?? String(item.text || '').split(/\s+/).filter(Boolean).length;
    parts.push(h('span', {}, `${nf.format(words)} ${words === 1 ? 'word' : 'words'}`));
    if (typeof item.duration_s === 'number') parts.push(h('span', { title: 'Length of the recording' }, `${item.duration_s.toFixed(1)} s audio`));
    if (typeof item.latency_s === 'number') parts.push(h('span', { title: 'Time to transcribe' }, `${item.latency_s.toFixed(2)} s latency`));
    if (item.model) parts.push(h('span', { title: item.model }, modelLabel(item.model)));
    const meta = [];
    parts.forEach((p, i) => { if (i) meta.push(h('span', { class: 'sep', 'aria-hidden': 'true' }, '·')); meta.push(p); });

    const textEl = h('div', { class: 'entry-text' }, highlight(String(item.text || ''), S.hist.q));
    const el = h('article', { class: `entry${fresh ? ' entry-new' : ''}`, 'data-id': item.id });
    textEl.addEventListener('dblclick', () => el.classList.toggle('expanded'));

    const actions = h('div', { class: 'entry-actions' },
      h('button', { class: 'icon-btn', type: 'button', title: 'Copy', 'aria-label': 'Copy text', onclick: () => copyText(item.text) }, icon('copy')),
      canAct('paste_text') ? h('button', { class: 'icon-btn', type: 'button', title: 'Paste into last app', 'aria-label': 'Paste into the app you were using', onclick: () => pasteText(item.text) }, icon('paste')) : null,
      h('button', { class: 'icon-btn danger', type: 'button', title: 'Delete', 'aria-label': 'Delete entry', onclick: () => deleteEntry(item, el) }, icon('trash')));
    add(el, [h('div', { class: 'entry-body' }, textEl, h('div', { class: 'entry-meta' }, meta)), actions]);
    return el;
  }

  function renderHistory() {
    if (!histEls || S.page !== 'history') return;
    const { list, more, clearAll } = histEls;
    const st = S.hist;
    renderStats();
    clearAll.disabled = !(st.stats && st.stats.count);

    if (!st.items.length) {
      const hk = S.config ? S.config.hotkey : 'ctrl+alt+space';
      list.replaceChildren(card(st.q
        ? h('div', { class: 'empty' },
          h('div', { class: 'empty-art' }, icon('search')),
          h('div', { class: 'empty-title' }, 'No matches'),
          h('p', { class: 'empty-body' }, `Nothing you’ve dictated contains “${st.q}”.`))
        : h('div', { class: 'empty' },
          h('div', { class: 'empty-art' }, icon('wave')),
          h('div', { class: 'empty-title' }, 'Nothing here yet'),
          h('p', { class: 'empty-body' }, 'Press ', kbdCombo(hk, 'kbd inline'), ' anywhere and start talking. What you say shows up here.'))));
      more.replaceChildren();
      return;
    }

    const firstLoad = st.seen.size === 0;
    const groups = [];
    let cur = null;
    for (const item of st.items) {
      const d = parseTs(item.ts);
      const key = d ? d.toDateString() : 'unknown';
      if (!cur || cur.key !== key) { cur = { key, label: d ? dayLabel(d) : 'Earlier', items: [] }; groups.push(cur); }
      cur.items.push(item);
    }
    list.replaceChildren(...groups.map((g) => h('div', { class: 'day' },
      h('h3', { class: 'day-label' }, g.label),
      h('div', { class: 'card entries' }, g.items.map((it) => entryEl(it, !firstLoad && !st.seen.has(it.id)))))));
    for (const it of st.items) st.seen.add(it.id);

    more.replaceChildren(st.total > st.items.length
      ? h('button', { class: 'btn', type: 'button', onclick: () => loadHistory({ more: true }) }, `Show more (${nf.format(st.total - st.items.length)})`)
      : '');
  }

  async function copyText(text) {
    try {
      if (canAct('copy_text')) await runAction('copy_text', text);
      else await navigator.clipboard.writeText(text);
      toast('Copied');
    } catch (e) {
      try { await navigator.clipboard.writeText(text); toast('Copied'); } catch { toast(e.message || "Couldn't copy.", 'error'); }
    }
  }
  async function pasteText(text) {
    try { await runAction('paste_text', text); toast('Pasted'); } catch (e) { toast(e.message, 'error'); }
  }
  async function deleteEntry(item, el) {
    el.classList.add('leaving');
    try {
      const res = await api('/api/history/delete', { method: 'POST', body: { id: item.id } });
      await sleep(140);
      S.hist.items = S.hist.items.filter((x) => x.id !== item.id);
      S.hist.total = Math.max(0, S.hist.total - 1);
      if (res && res.stats) S.hist.stats = res.stats;
      renderHistory();
    } catch (e) {
      el.classList.remove('leaving');
      toast(e.message, 'error');
    }
  }

  function tickRelative() {
    for (const t of document.querySelectorAll('time[data-ts]')) {
      const d = parseTs(t.dataset.ts);
      if (d) t.textContent = relTime(d);
    }
  }

  // ── About page ────────────────────────────────────────────────────────────

  function infoRow(label, valueFn, mono = false) {
    const v = h('span', { class: `value${mono ? ' mono' : ''}` });
    bind(() => { v.textContent = valueFn(); });
    return row(label, null, v);
  }

  function pageAbout() {
    const st = () => S.status || {};
    const stateText = () => {
      const s = st();
      if (s.state === 'loading') return 'Loading…';
      if (s.state === 'error') return s.message || 'Error';
      if (s.state === 'recording') return 'Listening';
      if (s.state === 'transcribing') return 'Transcribing';
      return s.model_loaded ? 'Ready' : 'Not loaded yet';
    };
    const actionBtn = (name, label, iconName, done) => (canAct(name) ? h('button', {
      class: 'btn', type: 'button',
      onclick: async () => {
        try { await runAction(name); if (done) toast(done); } catch (e) { toast(e.message, 'error'); }
      },
    }, icon(iconName), label) : h('span', { class: 'value' }, 'Unavailable'));

    return [
      h('div', { class: 'card hero' },
        h('div', { class: 'hero-mark', 'aria-hidden': 'true' }, $('.brand-mark').cloneNode(true)),
        h('div', {},
          h('div', { class: 'wordmark' }, 'speak', h('span', { class: 'k1' }, 'k'), h('span', { class: 'k2' }, 'k'), h('span', { class: 'k3' }, 'k')),
          h('div', { class: 'hero-sub' }, h('span', { class: 'badge quiet tabular' }, `v${S.version}`), 'Private voice dictation for Windows.'))),
      section('Engine', card(h('div', { class: 'kv-list' },
        infoRow('Model', () => {
          const id = st().model || S.config.model;
          return `${modelLabel(id)}  ·  ${id}`;
        }),
        infoRow('Processor', () => deviceLabel(st().device || S.config.device)),
        infoRow('Precision', () => st().compute_type || S.config.compute_type),
        infoRow('Status', stateText),
        canAct('reload_model') ? row('Reload model', 'Free memory and load the model again.', actionBtn('reload_model', 'Reload', 'refresh', 'Reloading model')) : null,
      ))),
      section('Tools', card(
        row('Configuration folder', 'Settings, history and logs live here.', actionBtn('open_config_folder', 'Open folder', 'folder')),
        row('Test sound', 'Play the start chime.', actionBtn('test_sound', 'Play', 'volume')),
      )),
      section(null, card(h('div', { class: 'privacy' },
        h('div', { class: 'privacy-icon' }, icon('shield')),
        h('div', {},
          h('div', { class: 'privacy-title' }, 'Everything runs locally'),
          h('p', { class: 'privacy-body' }, 'Speech is transcribed on this PC and audio never leaves it. Your history is stored only in your config folder. No account, no cloud.'))))),
      h('p', { class: 'foot-note' }, 'Built on Whisper and faster-whisper.'),
    ];
  }

  // ── Status chip ───────────────────────────────────────────────────────────

  function updateStatus() {
    const chip = $('#status-chip');
    const st = S.status || {};
    let state = st.state || 'idle', label, sub = '';
    if (!S.connected && S.config) { state = 'offline'; }
    switch (state) {
      case 'offline': label = 'Not connected'; sub = 'Reopen from the tray'; break;
      case 'recording': label = 'Listening'; break;
      case 'transcribing': label = 'Transcribing'; break;
      case 'loading': label = 'Loading model'; break;
      case 'error': label = 'Needs attention'; sub = st.message || ''; break;
      default: label = st.model_loaded ? 'Ready' : 'Idle';
    }
    if (!sub && state !== 'offline') {
      const m = st.model || (S.config && S.config.model);
      sub = [modelLabel(m), st.device ? deviceLabel(st.device) : ''].filter(Boolean).join(' · ');
    }
    chip.dataset.state = state;
    $('#status-label').textContent = label;
    $('#status-sub').textContent = sub;
    chip.title = st.message || '';
  }

  // ── Router ────────────────────────────────────────────────────────────────

  const RENDERERS = { general: pageGeneral, dictation: pageDictation, text: pageText, history: pageHistory, about: pageAbout };
  const ALIASES = { settings: 'general' };

  function normalizePage(p) {
    p = String(p || '').replace(/^#/, '').toLowerCase();
    p = ALIASES[p] || p;
    return PAGES.includes(p) ? p : 'general';
  }

  function go(page, { force = false } = {}) {
    page = normalizePage(page);
    if (page === S.page && !force && $('#page').childElementCount) return;
    closeMenu();
    S.page = page;
    history.replaceState(null, '', `#${page}`);
    for (const a of document.querySelectorAll('.nav-item')) {
      if (a.dataset.page === page) a.setAttribute('aria-current', 'page');
      else a.removeAttribute('aria-current');
    }
    const el = $('#page');
    binders = [];
    histEls = null;
    el.replaceChildren(...[RENDERERS[page]()].flat(Infinity).filter(Boolean));
    el.classList.remove('enter');
    void el.offsetWidth;
    el.classList.add('enter');
    $('#main').scrollTop = 0;
    document.title = 'speakkkk';
  }

  function wireNav() {
    for (const a of document.querySelectorAll('.nav-item')) {
      a.addEventListener('click', (e) => { e.preventDefault(); go(a.dataset.page); });
    }
    $('#status-chip').addEventListener('click', () => go('about'));
    // Links and typed URLs change the hash; go() itself uses replaceState, which doesn't fire this.
    window.addEventListener('hashchange', () => go(location.hash));
    $('#main').addEventListener('scroll', () => closeMenu(), { passive: true });
    document.addEventListener('keydown', (e) => {
      if (e.ctrlKey && !e.altKey && !e.shiftKey && /^[1-5]$/.test(e.key)) {
        e.preventDefault();
        go(PAGES[+e.key - 1]);
      } else if ((e.ctrlKey && e.key.toLowerCase() === 'f') || (e.key === '/' && !isTyping(e.target))) {
        if (S.page !== 'history') go('history');
        e.preventDefault();
        if (histEls) histEls.input.focus();
      }
    });
    // Config pushed while the user is typing is applied once they leave the field.
    document.addEventListener('focusout', () => {
      if (syncDeferred) setTimeout(() => { if (!isTyping(document.activeElement)) { syncDeferred = false; sync(); } }, 0);
    });
  }
  const isTyping = (el) => !!el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') && el.type !== 'range';

  // ── Live events ───────────────────────────────────────────────────────────

  function handleEvent(type, data) {
    switch (type) {
      case 'hello':
      case 'status':
        S.status = data.status || data;
        updateStatus();
        sync();
        break;
      case 'config': {
        if (JSON.stringify(data.config) === JSON.stringify(S.config)) break;
        S.config = data.config;
        applyTheme();
        if (isTyping(document.activeElement)) syncDeferred = true;
        else sync();
        break;
      }
      case 'history':
        if (S.page === 'history') loadHistory();
        else S.hist.loaded = false;
        break;
      case 'navigate':
        go(data.page);
        try { window.focus(); } catch { /* ignore */ }
        if (data.nonce) api('/api/ack', { method: 'POST', body: { nonce: data.nonce } }).catch(() => {});
        break;
      case 'close':
        S.closing = true;
        window.close();
        break;
      default:
        break;
    }
  }

  function parseBlock(block) {
    let type = 'message';
    const data = [];
    for (const line of block.split('\n')) {
      if (!line || line.startsWith(':')) continue;
      const i = line.indexOf(':');
      const field = i < 0 ? line : line.slice(0, i);
      const value = i < 0 ? '' : line.slice(i + 1).replace(/^ /, '');
      if (field === 'event') type = value;
      else if (field === 'data') data.push(value);
    }
    if (!data.length) return;
    try { handleEvent(type, JSON.parse(data.join('\n'))); } catch (e) { console.error('bad event', e); }
  }

  async function connectEvents() {
    let backoff = 800;
    while (!S.closing) {
      try {
        const res = await fetch('/api/events', { headers: { 'X-Speakkkk-Token': token }, cache: 'no-store' });
        if (res.status === 401 || res.status === 403) break;
        if (!res.ok || !res.body) throw new Error(`events ${res.status}`);
        const wasOffline = !S.connected;
        S.connected = true;
        backoff = 800;
        if (wasOffline) updateStatus();
        const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
        let buf = '';
        for (;;) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += value.replace(/\r\n/g, '\n');
          let i;
          while ((i = buf.indexOf('\n\n')) >= 0) {
            parseBlock(buf.slice(0, i));
            buf = buf.slice(i + 2);
          }
        }
      } catch { /* fall through to reconnect */ }
      if (S.closing) return;
      S.connected = false;
      updateStatus();
      await sleep(backoff);
      backoff = Math.min(backoff * 2, 5000);
    }
    S.connected = false;
    updateStatus();
  }

  // ── Boot ──────────────────────────────────────────────────────────────────

  function renderGate(message) {
    $('#app').replaceChildren(h('div', { class: 'gate' }, h('div', {},
      h('div', { class: 'wordmark' }, 'speak', h('span', { class: 'k1' }, 'k'), h('span', { class: 'k2' }, 'k'), h('span', { class: 'k3' }, 'k')),
      h('p', {}, message))));
  }

  async function boot() {
    if (!token) { renderGate('Open settings from the speakkkk tray icon.'); return; }
    let st;
    try {
      st = await api('/api/state');
    } catch (e) {
      renderGate(e.status === 401 || e.status === 403
        ? 'This window has expired. Open settings again from the tray icon.'
        : "Can't reach speakkkk. Make sure it’s running.");
      return;
    }
    Object.assign(S, {
      config: st.config, status: st.status, models: st.models || [], choices: st.choices || {},
      devices: st.input_devices || [], actions: st.actions || [], version: st.version || '',
      connected: true,
    });
    applyTheme();
    wireNav();
    go(location.hash || 'general', { force: true });
    updateStatus();
    connectEvents();
    setInterval(tickRelative, 30000);
  }

  boot();
})();
