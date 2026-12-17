/* MORFETransients.jl: shared site footer.
   Set data-base="../" when mounting from a nested directory and optionally set
   data-repo / data-package for a companion-package page. */
(function () {
  var footer = document.getElementById('site-footer');
  if (!footer) return;

  var base = footer.getAttribute('data-base') || '';
  var repo = footer.getAttribute('data-repo') || 'https://github.com/Paulomen2712/MORFETransients.jl';
  var packageName = footer.getAttribute('data-package') || 'MORFETransients.jl';
  var description = footer.getAttribute('data-description') ||
    'Reduced models of nonlinear structures under loads that change in time, built on MORFE.jl.';

  footer.innerHTML =
    '<div class="wrap">' +
      '<div class="foot-grid">' +
        '<div>' +
          '<a class="nav-logo" href="' + base + 'index.html" style="margin-bottom:14px;">' +
            '<span class="dot"></span> <span>MORFETransients<span style="color:var(--ink-3)">.jl</span></span>' +
          '</a>' +
          '<p style="color:var(--ink-3);font-size:13px;max-width:36ch;">' + description + '</p>' +
        '</div>' +
        '<div><h4>Project</h4><ul>' +
          '<li><a href="' + base + 'features.html">Method</a></li>' +
          '<li><a href="' + base + 'tutorials/index.html">Tutorials</a></li>' +
          '<li><a href="' + base + 'documentation.html">Documentation</a></li>' +
          '<li><a href="' + base + 'publications.html">Publications</a></li>' +
        '</ul></div>' +
        '<div><h4>MORFE.jl</h4><ul>' +
          '<li><a href="https://morfeproject.github.io/MORFE.jl/" target="_blank" rel="noopener">Website</a></li>' +
          '<li><a href="https://morfeproject.github.io/MORFE.jl/team.html" target="_blank" rel="noopener">Team</a></li>' +
          '<li><a href="https://morfeproject.github.io/MORFE.jl/publications.html" target="_blank" rel="noopener">Publications</a></li>' +
        '</ul></div>' +
        '<div><h4>Code</h4><ul>' +
          '<li><a href="' + repo + '" target="_blank" rel="noopener">GitHub</a></li>' +
          '<li><a href="' + repo + '/releases" target="_blank" rel="noopener">Releases</a></li>' +
          '<li><a href="' + repo + '/issues" target="_blank" rel="noopener">Issues</a></li>' +
        '</ul></div>' +
      '</div>' +
      '<div class="foot-meta">' +
        '<div>© MORFE contributors · MIT license</div>' +
        '<div class="mono">' + packageName + ' · Julia</div>' +
      '</div>' +
    '</div>';
})();
