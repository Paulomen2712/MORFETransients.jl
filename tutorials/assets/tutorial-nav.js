(function () {
  var nav = document.getElementById('tutorial-nav');
  if (!nav) return;

  var active = nav.getAttribute('data-active') || 'index.html';
  // The one list of the tutorials, in reading order. tutorial.js makes the previous and next links from it.
  var tutorials = [
    { href: 'installation.html', label: 'Installation' },
    { href: 'two_masses.html', label: 'Two masses' },
    { href: 'model_with_loads.html', label: 'Building a model with loads' },
    { href: 'car.html', label: 'Car on a rough road' },
    { href: 'clamped_beam.html', label: 'From a mesh, under an impact' },
    { href: 'tower.html', label: 'Television tower' },
    { href: 'hammer_beam.html', label: 'Hammer beam' },
    { href: 'arch.html', label: 'Shallow arch' },
    { href: 'blade.html', label: 'Turbine blade' },
    { href: 'swimmer.html', label: 'Swimmer' },
    { href: 'tower_identification.html', label: 'Tower identified' },
    { href: 'chain_moments.html', label: 'Mean and variance of a chain' }
  ];
  window.TUTORIALS = tutorials;
  // The guides: pages to read beside the tutorials, outside their reading order.
  var guides = [
    { href: 'from_morfe.html', label: 'Coming from MORFE.jl' },
    { href: 'choosing.html', label: 'Choosing masters and orders' },
    { href: 'troubles.html', label: 'What goes wrong and why' },
    { href: 'glossary.html', label: 'Glossary' }
  ];

  function activeClass(href) {
    return href === active ? ' class="active"' : '';
  }

  nav.innerHTML =
    '<a class="docs-install-btn' + (active === 'installation.html' ? ' active' : '') + '" href="installation.html">Installation<span>→</span></a>' +
    '<ul class="tutorial-utility-links"><li><a href="../documentation.html">Documentation</a></li></ul>' +
    '<div class="ver tutorial-nav-heading"><span><a href="index.html"' + activeClass('index.html') + '>Tutorials</a></span></div>' +
    '<ul class="tutorial-list">' + tutorials.slice(1).map(function (tutorial) {
      return '<li><a href="' + tutorial.href + '"' + activeClass(tutorial.href) + '>' + tutorial.label + '</a></li>';
    }).join('') + '</ul>' +
    '<div class="ver tutorial-nav-heading" style="margin-top:28px;"><span>Guides</span></div>' +
    '<ul class="tutorial-list">' + guides.map(function (guide) {
      return '<li><a href="' + guide.href + '"' + activeClass(guide.href) + '>' + guide.label + '</a></li>';
    }).join('') + '</ul>';
})();
