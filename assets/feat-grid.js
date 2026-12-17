/**
 * feat-grid.js — the capability cards of the landing page (from MORFE.jl's website)
 *
 * Usage: add <div id="feat-grid-mount"></div> in the page and
 *        <script src="assets/feat-grid.js"></script> in <head>.
 *
 * To edit content, update the FEATS array below.
 * Each entry: { num, color, title, short, detail: { body, bullets[], link: { href, label } } }
 *
 * Interaction:
 *   Click a card → it expands in-place (stays in its grid column, grows vertically).
 *   The row below slides down; nothing else reflows.
 *   Click the same card again → collapses.
 */
(function () {

  // ─── Feature data ────────────────────────────────────────────────────────
  // Edit only this array to update grid content.
  // tint: rgba overlay applied as background when the card is active.

  var KATEX_OPTS = {
    delimiters: [
      { left: '$$', right: '$$', display: true },
      { left: '$',  right: '$',  display: false }
    ]
  };

  // In these strings a backslash is written twice: '$\\mathbf{z}$'.
  var FEATS = [
    {
      num: 'F.01',
      color: '--jl-purple',
      tint: 'rgba(149,88,178,0.10)',
      title: 'One build, every load history',
      short: 'The build needs the structure and the places where the loads act, not their histories. One build serves every history of the same loads.',
      detail: {
        body: 'The coefficients come from linear systems on the structure’s own matrices. No run of the full model is needed.',
        bullets: ['Another pulse, road or earthquake is one more call of <code>integrate_product</code>.',
                  'A load at another place, or of another shape, needs a new build.'],
        link: { href: 'tutorials/car.html', label: 'Fifty roads, one build →' }
      }
    },
    {
      num: 'F.02',
      color: '--jl-red',
      tint: 'rgba(203,60,51,0.10)',
      title: 'Impacts, records and noise',
      short: 'A load is a history sampled at every half step: a pulse, a recorded ground motion, a rough road. It can also be an impact or white noise.',
      detail: {
        body: 'The load does not have to come from a small system of equations, and it does not have to be periodic.',
        bullets: ['An impact is a jump of the state, taken at a step boundary.',
                  'White noise is read in the Stratonovich sense.',
                  'The mean and the variance of a response can come from the coefficients, without sampled paths.'],
        link: { href: 'tutorials/chain_moments.html', label: 'Mean and variance of a chain →' }
      }
    },
    {
      num: 'F.03',
      color: '--jl-green',
      tint: 'rgba(56,152,38,0.10)',
      title: 'Loads that multiply the state',
      short: 'A load can change a stiffness or a damping, $\\mathbf{G}_l(\\mathbf{x}, \\dot{\\mathbf{x}})\\,u_l(t)$, such as a spring that varies in time.',
      detail: {
        body: 'In the code, <code>Load</code> takes the constant part of $\\mathbf{G}_l$ and, if there are any, the parts linear in the displacement or the velocity and the quadratic and cubic parts.',
        bullets: ['Forces and loads that multiply the state act together in one model.',
                  'With <code>max_load_letters = 2</code> the reduced model keeps the products of two loads.'],
        link: { href: 'tutorials/two_masses.html', label: 'Two masses →' }
      }
    },
    {
      num: 'F.04',
      color: '--jl-blue',
      tint: 'rgba(64,99,216,0.10)',
      title: 'Kept slaves through convolutions',
      short: 'The modes that are not masters still answer the load. The reduced model keeps their response instead of dropping it.',
      detail: {
        body: 'Each convolution of the load with a decaying oscillation obeys $\\dot{\\mathcal{Z}} = \\nu\\,\\mathcal{Z} + u_l(t)$, a first-order filter integrated beside the masters.',
        bullets: ['On the two masses the error falls from 0.36, with the load on the master only, to 0.0021.',
                  '<code>kept_slaves</code> proposes which slaves to keep.'],
        link: { href: 'features.html', label: 'Method →' }
      }
    },
    {
      num: 'F.05',
      color: '--jl-purple',
      tint: 'rgba(149,88,178,0.10)',
      title: 'Compared with the full model',
      short: 'The package integrates the full model too. The two masses, the car, the arch, the tower and the blade are each compared with a full run, computed on the spot or stored.',
      detail: {
        body: 'The invariance residual checks a build without a full run: the full model’s equation, evaluated on the reduced model.',
        bullets: ['<code>integrate_full_order</code> runs the full model.',
                  '<code>invariance_error_residual</code> gives the residual.'],
        link: { href: 'tutorials/arch.html', label: 'Shallow arch →' }
      }
    },
    {
      num: 'F.06',
      color: '--jl-red',
      tint: 'rgba(203,60,51,0.10)',
      title: 'Identification from records',
      short: 'Where no equations are at hand, a reduced model of the same form is identified from recorded loads and sensor readings.',
      detail: {
        body: 'The identified model is then simulated from rest under loads it has not seen. The readings never correct the simulation.',
        bullets: ['A beam struck by hammers, from three velocity sensors.',
                  'A swimmer of three links and a television tower, from their records.'],
        link: { href: 'tutorials/hammer_beam.html', label: 'Hammer beam →' }
      }
    }
  ];

  // ─── CSS ─────────────────────────────────────────────────────────────────
  // Injected inside DOMContentLoaded — appended last in <head>, wins over
  // the page's embedded <style> block at equal specificity.

  var CSS = [
    /* ── Summary (click target) ── */
    '.feat-summary {',
    '  display: block;',
    '  cursor: pointer;',
    '}',

    /* ── Chevron ── */
    '.feat-summary .feat-chevron {',
    '  position: absolute; bottom: 14px; right: 16px;',
    '  font-family: var(--mono); font-size: 16px; color: var(--ink-3);',
    '  line-height: 1;',
    '  transition: transform 0.3s ease, color 0.2s;',
    '  pointer-events: none; user-select: none;',
    '}',
    '.feat.is-active .feat-summary .feat-chevron {',
    '  transform: rotate(45deg);',
    '  color: var(--ink-2);',
    '}',

    /* ── Active card: highlight only — no grid-column change ── */
    /* The card stays in its column. The row grows vertically. Cards in the */
    /* row below slide down. Nothing else moves. */
    /* Background tint is applied via inline style in JS (colour-per-card). */
    '.feat.is-active {',
    '  transition: background 0.3s;',
    '}',
    '.feat.is-active .accent-bar {',
    '  width: 100%;',
    '  transition: width 0.4s cubic-bezier(0.4,0,0.2,1);',
    '}',

    /* ── Expand panel ── */
    /* margin: 0 -32px pulls the panel to the card's left/right inner edges */
    /* so the border-top divider runs edge-to-edge. Collapsed height = 0. */
    '.feat-expand-panel {',
    '  display: grid;',
    '  grid-template-rows: 0fr;',
    '  transition:',
    '    grid-template-rows 0.38s cubic-bezier(0.4,0,0.2,1),',
    '    margin-top         0.38s cubic-bezier(0.4,0,0.2,1);',
    '  margin: 0 -32px 0;',
    '}',
    '.feat.is-active .feat-expand-panel {',
    '  grid-template-rows: 1fr;',
    '  margin-top: 20px;',
    '}',
    '.feat-expand-inner {',
    '  overflow: hidden;',
    '  min-height: 0;',
    '}',

    /* ── Detail content: single-column, fits the 1/3-width card ── */
    '.feat-expand-body {',
    '  padding: 22px 32px 28px;',
    '  border-top: 1px solid var(--hair);',
    '}',
    '.feat-expand-text {',
    '  color: var(--ink-2);',
    '  font-size: 14px;',
    '  line-height: 1.7;',
    '  margin: 0 0 14px;',
    '}',
    '.feat-expand-bullets {',
    '  margin: 14px 0 14px;',
    '  padding-left: 16px;',
    '  color: var(--ink-2);',
    '  font-size: 14px;',
    '  line-height: 1.7;',
    '}',
    '.feat-expand-bullets li { margin-bottom: 5px; }',
    '.feat-expand-link {',
    '  display: inline-block;',
    '  font-family: var(--mono); font-size: 12px;',
    '  color: var(--ink-3); text-decoration: none;',
    '  border-bottom: 1px solid var(--hair); padding-bottom: 1px;',
    '  transition: color 0.2s, border-color 0.2s;',
    '}',
    '.feat-expand-link:hover { color: var(--ink); border-color: var(--hair-2); }'
  ].join('\n');

  // ─── HTML builders ────────────────────────────────────────────────────────

  function buildBullets(bullets) {
    if (!bullets || !bullets.length) { return ''; }
    var items = '';
    for (var i = 0; i < bullets.length; i++) {
      items += '<li>' + bullets[i] + '</li>';
    }
    return '<ul class="feat-expand-bullets">' + items + '</ul>';
  }

  function buildCard(f, idx) {
    var d = f.detail;
    var linkHTML = d.link
      ? '<a class="feat-expand-link" href="' + d.link.href + '">' + d.link.label + '</a>'
      : '';

    return (
      '<div class="feat" data-feat-idx="' + idx + '" aria-expanded="false">' +
        '<div class="accent-bar"></div>' +
        '<div class="feat-summary" tabindex="0" role="button">' +
          '<div class="num">' + f.num + '</div>' +
          '<h3>' + f.title + '</h3>' +
          '<p>' + f.short + '</p>' +
          '<span class="feat-chevron" aria-hidden="true">+</span>' +
        '</div>' +
        '<div class="feat-expand-panel">' +
          '<div class="feat-expand-inner">' +
            '<div class="feat-expand-body">' +
              '<p class="feat-expand-text">' + d.body + '</p>' +
              buildBullets(d.bullets) +
              linkHTML +
            '</div>' +
          '</div>' +
        '</div>' +
      '</div>'
    );
  }

  function buildGrid() {
    var html = '<div class="feat-grid">';
    for (var i = 0; i < FEATS.length; i++) {
      html += buildCard(FEATS[i], i);
    }
    return html + '</div>';
  }

  // ─── Interaction ──────────────────────────────────────────────────────────

  function mount(mountEl) {
    mountEl.innerHTML = buildGrid();

    var cards = mountEl.querySelectorAll('.feat');
    var activeIdx = -1;

    function openCard(idx) {
      for (var i = 0; i < cards.length; i++) {
        var active = (i === idx);
        cards[i].classList.toggle('is-active', active);
        cards[i].setAttribute('aria-expanded', active ? 'true' : 'false');
        cards[i].style.background = active ? FEATS[i].tint : '';
      }
      activeIdx = idx;
    }

    function closeCard() {
      for (var i = 0; i < cards.length; i++) {
        cards[i].classList.remove('is-active');
        cards[i].setAttribute('aria-expanded', 'false');
        cards[i].style.background = '';
      }
      activeIdx = -1;
    }

    for (var i = 0; i < cards.length; i++) {
      (function (idx) {
        var summary = cards[idx].querySelector('.feat-summary');

        summary.addEventListener('click', function () {
          if (activeIdx === idx) { closeCard(); } else { openCard(idx); }
        });

        summary.addEventListener('keydown', function (e) {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            if (activeIdx === idx) { closeCard(); } else { openCard(idx); }
          }
        });
      }(i));
    }
  }

  // ─── Init ─────────────────────────────────────────────────────────────────

  function renderKaTeX(el) {
    if (window.renderMathInElement) {
      window.renderMathInElement(el, KATEX_OPTS);
    }
  }

  document.addEventListener('DOMContentLoaded', function () {
    var s = document.createElement('style');
    s.textContent = CSS;
    document.head.appendChild(s);

    var el = document.getElementById('feat-grid-mount');
    if (!el) { return; }
    mount(el);
    // Defer scripts (katex + auto-render) execute before DOMContentLoaded, so
    // renderMathInElement(document.body) already fired against an empty mount
    // point. Re-render the injected content explicitly here.
    renderKaTeX(el);
    // Fallback: if CDN scripts were still loading, retry on window.load.
    if (!window.renderMathInElement) {
      window.addEventListener('load', function () { renderKaTeX(el); });
    }
  });

}());
