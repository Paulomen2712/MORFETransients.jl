/* Behaviour shared by the tutorial pages. Load it last in <body>, after ../assets/highlight.js and tutorial-nav.js.
   1. a Copy button on every code block, except the output blocks;
   2. the list "On this page" from the headings with an id (h2, and h3 as sub-entries), if #toc-list is empty,
      and the mark of the section being read;
   3. the previous and next links in #page-nav, from the list in tutorial-nav.js. */
(function () {
  document.querySelectorAll('.docs-main pre.code:not(.output)').forEach(function (pre) {
    var wrap = document.createElement('div'), btn = document.createElement('button');
    wrap.className = 'pre-wrap'; btn.className = 'copy-btn'; btn.type = 'button'; btn.textContent = 'Copy';
    pre.parentNode.insertBefore(wrap, pre); wrap.appendChild(pre); wrap.appendChild(btn);
    btn.addEventListener('click', function () {
      navigator.clipboard.writeText(pre.innerText).then(function () {
        btn.textContent = 'Copied!'; btn.classList.add('copied');
        setTimeout(function () { btn.textContent = 'Copy'; btn.classList.remove('copied'); }, 2000);
      });
    });
  });

  var toc = document.getElementById('toc-list');
  if (toc) {
    if (!toc.children.length) {
      document.querySelectorAll('.docs-main h1[id], .docs-main h2[id], .docs-main h3[id]').forEach(function (h) {
        var li = document.createElement('li'), a = document.createElement('a');
        a.href = '#' + h.id;
        a.textContent = h.getAttribute('data-toc') || (h.tagName === 'H1' ? 'Overview' : h.textContent);
        if (h.tagName === 'H3') li.className = 'h3';
        li.appendChild(a); toc.appendChild(li);
      });
    }
    var links = toc.querySelectorAll('a');
    var targets = Array.prototype.map.call(links, function (a) { return document.getElementById(a.getAttribute('href').slice(1)); });
    var mark = function () {
      var active = 0;
      targets.forEach(function (t, i) { if (t && t.getBoundingClientRect().top < 140) active = i; });
      links.forEach(function (l, i) { l.classList.toggle('active', i === active); });
    };
    addEventListener('scroll', mark, { passive: true });
    mark();
  }

  var box = document.getElementById('page-nav'), side = document.getElementById('tutorial-nav');
  if (box && side && window.TUTORIALS) {
    var list = window.TUTORIALS, here = side.getAttribute('data-active'), k = -1;
    list.forEach(function (t, i) { if (t.href === here) k = i; });
    var link = function (t, cls, word) { return t ? '<a class="' + cls + '" href="' + t.href + '"><span>' + word + '</span>' + t.label + '</a>' : ''; };
    if (k >= 0) box.innerHTML = link(list[k - 1], 'prev', '← Previous') + link(list[k + 1], 'next', 'Next →');
  }
})();
