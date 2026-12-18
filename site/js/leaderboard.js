/* TextPrefBench table (benchmark.html): built from data/leaderboard.json, like the chart above it. */
(function () {
  'use strict';
  var D = document, box = D.querySelector('[data-leaderboard]'), PF = window.PaperFigs, data = (window.PAPERFIGS_DATA || {}).leaderboard;
  if (!box || !PF || !data) return;
  var U = PF._util, card = PF._R.leaderboard.card, HEAD = 'ndcg10';
  var state = { view: 'overall', metric: HEAD, sort: 'ndcg10', desc: true };
  var models = data.methods.filter(function (m) { return m.kind === 'llm' && !m.variant_of; }).sort(by(HEAD, true));
  var top = Math.max.apply(0, data.methods.map(function (m) { return m.scores[HEAD].overall.mean; }));

  function el(tag, cls, parent, text) {
    var e = D.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function value(m, col) { // a column is a metric, a dataset or the cost
    if (col === 'cost') return m.cost ? m.cost.total_usd : null;
    if (state.view === 'datasets') return m.scores[state.metric].datasets[col].mean;
    return m.scores[col].overall.mean;
  }
  function by(col, desc) { // methods without a value go last in both directions
    return function (a, b) {
      var x = value(a, col), y = value(b, col);
      if (x == null || y == null) return (x == null) - (y == null);
      return desc ? y - x : x - y;
    };
  }
  function score(td, s) {
    el('b', '', td, U.fmtV(s.mean));
    if (s.ci95) el('span', 'pm', td, ' ± ' + U.fmtV((s.ci95[1] - s.ci95[0]) / 2));
  }
  function tipOn(e, html) { // hover, keyboard focus and tap
    function show() { var r = e.getBoundingClientRect(); U.showTip(html(), r.left + Math.min(r.width, 60), r.top, true); }
    e.addEventListener('pointerenter', function (ev) { if (ev.pointerType !== 'touch') show(); });
    e.addEventListener('pointerleave', U.hideTip);
    e.addEventListener('focus', show);
    e.addEventListener('blur', U.hideTip);
    e.addEventListener('click', show);
    e.addEventListener('keydown', function (ev) { if (ev.key === 'Escape') U.hideTip(); });
  }
  function costTip(m) {
    var c = m.cost;
    return '<b>' + U.usd(c.per_1000_usd) + '</b> per 1,000 recommendations<div class="pf-note">One recommendation is one scored user–item pair.' +
      (c.extrapolated ? ' Total scaled up from a run on ' + c.n_scored.toLocaleString('en') + ' pairs.' : '') + '</div>';
  }

  function tabs(label, items, pick) {
    var list = el('div', 'qtabs'), buttons = items.map(function (it) {
      var b = el('button', '', list, it.label);
      b.type = 'button';
      b.addEventListener('click', function () { pick(it.key); });
      return b;
    });
    list.setAttribute('role', 'group');
    list.setAttribute('aria-label', label);
    list.mark = function (key) { items.forEach(function (it, i) { buttons[i].setAttribute('aria-pressed', it.key === key ? 'true' : 'false'); }); };
    return list;
  }

  function columns() {
    if (state.view === 'datasets') return data.datasets.map(function (d) { return { key: d.key, label: d.label }; });
    return data.metrics.map(function (m) { return { key: m.key, label: m.label }; }).concat({ key: 'cost', label: 'Cost' });
  }
  function head() {
    thead.textContent = '';
    var tr = el('tr', '', thead), r = el('th', 'lb-rank', tr);
    r.scope = 'col';
    el('span', 'sr', r, 'Rank');
    el('th', 'lb-m', tr, 'Model').scope = 'col';
    columns().forEach(function (c) {
      var th = el('th', 'lb-' + c.key, tr), b = el('button', 'sort', th);
      th.scope = 'col'; th.dataset.col = c.key;
      b.type = 'button';
      el('span', '', b, c.label);
      el('span', 'arrow', b).setAttribute('aria-hidden', 'true');
      b.addEventListener('click', function () {
        state.desc = state.sort === c.key ? !state.desc : c.key !== 'cost';
        state.sort = c.key;
        body();
      });
      if (c.key === 'cost') tipOn(b, function () {
        return 'Full benchmark: ' + data.n_pairs.toLocaleString('en') + ' recommendations<div class="pf-note">6 datasets, about 1,000 users each, about 50 items per user.</div>';
      });
    });
  }
  function body() {
    tbody.textContent = '';
    thead.querySelectorAll('[data-col]').forEach(function (th) {
      var on = th.dataset.col === state.sort;
      if (on) th.setAttribute('aria-sort', state.desc ? 'descending' : 'ascending'); else th.removeAttribute('aria-sort');
      th.querySelector('.arrow').textContent = on ? (state.desc ? '↓' : '↑') : '↕';
    });
    var all = state.view === 'datasets';
    data.methods.filter(function (m) { return all || (!m.variant_of && !m.detail_only); }).sort(by(state.sort, state.desc)).forEach(function (m) {
      var tr = el('tr', m.kind === 'llm' ? 'is-llm' : 'is-base', tbody), rank = models.indexOf(m);
      el('td', 'lb-rank', tr, rank < 0 ? '' : rank + 1);
      var th = el('th', 'lb-m', tr), b = el('button', 'lb-name', th);
      th.scope = 'row'; b.type = 'button';
      b.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true">' + window.ModelLogos.icon(m, dark() ? U.tone : null) + '</svg>';
      var name = el('span', '', b, m.name + (m.footnote ? '*' : ''));
      if (m.variant) el('small', '', name, m.variant);
      tipOn(b, function () { return card(data, m); });
      columns().forEach(function (c) {
        var td = el('td', 'lb-' + c.key, tr);
        if (c.key === 'cost') {
          if (!m.cost) { td.textContent = m.kind === 'llm' ? '–' : ''; return; }
          var cb = el('button', 'lb-cost-b', td, U.usd(m.cost.total_usd) + (m.cost.extrapolated ? '*' : ''));
          cb.type = 'button';
          tipOn(cb, function () { return costTip(m); });
          return;
        }
        var s = all ? m.scores[state.metric].datasets[c.key] : m.scores[c.key].overall;
        score(td, s);
        if (!all && c.key === HEAD) {
          var i = el('i', 'lb-bar', el('span', 'lb-track', td));
          i.style.width = (100 * s.mean / top).toFixed(1) + '%';
          if (m.kind === 'llm') {
            var color = window.ModelLogos.maker(m.maker).color;
            i.style.background = dark() ? U.tone(color) : color;
          }
        }
      });
    });
  }
  function dark() { return D.documentElement.getAttribute('data-theme') === 'dark'; }
  function draw() {
    table.className = 'ref lb-table lb-' + state.view;
    caption.textContent = state.view === 'overall' ? 'Mean scores over six datasets' : data.metrics.filter(function (m) { return m.key === state.metric; })[0].label + ' on each dataset';
    metricTabs.hidden = state.view === 'overall';
    viewTabs.mark(state.view); metricTabs.mark(state.metric);
    head(); body();
  }
  function setView(v) {
    if (v === state.view) return;
    state.view = v; state.desc = true;
    state.sort = v === 'overall' ? HEAD : data.datasets[0].key;
    draw();
  }

  box.textContent = '';
  var bar = el('div', 'lb-tabs', box);
  var viewTabs = bar.appendChild(tabs('View', [{ key: 'overall', label: 'Overall' }, { key: 'datasets', label: 'By dataset' }], setView));
  var metricTabs = bar.appendChild(tabs('Metric', data.metrics, function (k) { state.metric = k; draw(); }));
  var wrap = el('div', 'tablewrap', box), table = el('table', '', wrap), caption = el('caption', 'sr', table), thead = el('thead', '', table), tbody = el('tbody', '', table);
  draw();
  var notes = [];
  data.methods.forEach(function (m) { if (m.footnote && !m.variant_of && notes.indexOf(m.footnote) < 0) notes.push(m.footnote); });
  notes.forEach(function (n) { el('p', 'source', box, '* ' + n); });

  // the dataset card links to #reference: the per-dataset scores
  function hash() { if (location.hash === '#reference') setView('datasets'); }
  window.addEventListener('hashchange', hash);
  hash();
  new MutationObserver(draw).observe(D.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
})();
