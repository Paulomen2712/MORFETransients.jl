/* Colours <pre class="code julia"> and <pre class="code shell"> with the classes of site.css
   (kw, fn, num, str, cm, var, op), so that pages hold plain code. Loaded with `defer`. */
(function () {
  var KW = /^(?:using|import|export|const|function|return|end|if|else|elseif|for|while|in|isa|do|let|begin|struct|mutable|module|where|macro|quote|try|catch|finally|break|continue|true|false|nothing|global|local)$/;
  var JULIA = new RegExp([
    '(#=[\\s\\S]*?=#|#[^\\n]*)',                                              // 1 comment
    '((?:[A-Za-z_]+)?"""[\\s\\S]*?"""|(?:[A-Za-z_]+)?"(?:\\\\.|[^"\\\\])*"|\'(?:\\\\.|[^\'\\\\\\n])\')', // 2 string
    '((?<![\\p{L}\\p{N}_\\)\\]])[:][\\p{L}_][\\p{L}\\p{N}_!]*)',              // 3 symbol
    '(@?[\\p{L}_∂∇][\\p{L}\\p{M}\\p{N}\\p{No}_!′]*)',                   // 4 name
    '((?:0x[0-9a-fA-F]+|\\d[\\d_]*(?:\\.\\d+)?(?:[eE][+-]?\\d+)?)(?:im\\b)?)', // 5 number
    '([-+*/\\\\^=<>!&|%~÷≤≥≈∈×⋅?:.]+)'                                       // 6 operator
  ].join('|'), 'gu');
  function esc(s) { return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }
  function span(c, s) { return '<span class="' + c + '">' + esc(s) + '</span>'; }

  function julia(src) {
    var out = '', last = 0, m;
    JULIA.lastIndex = 0;
    while ((m = JULIA.exec(src))) {
      out += esc(src.slice(last, m.index));
      last = JULIA.lastIndex;
      if (m[1]) out += span('cm', m[1]);
      else if (m[2]) out += span('str', m[2]);
      else if (m[3]) out += span('str', m[3]);
      else if (m[4]) out += span(KW.test(m[4]) ? 'kw' : /^(?:\.?\(|\{[^}\n]*\}\()/.test(src.slice(last)) ? 'fn' : 'var', m[4]);
      else if (m[5]) out += span('num', m[5]);
      else out += span('op', m[6]);
    }
    return out + esc(src.slice(last));
  }
  function shell(src) {
    return src.split('\n').map(function (line) {
      if (/^\s*#/.test(line)) return span('cm', line);
      return line.split(/("[^"]*"|'[^']*')/).map(function (part, k) {
        if (k % 2) return span('str', part);
        return esc(part).replace(/(^|\s)(--?[A-Za-z][\w-]*)/g, '$1<span class="op">$2</span>')
          .replace(/^(\s*)([\w.\/]+)/, k === 0 ? '$1<span class="fn">$2</span>' : '$&');
      }).join('');
    }).join('\n');
  }
  document.querySelectorAll('pre.code.julia').forEach(function (p) { p.innerHTML = julia(p.textContent); });
  document.querySelectorAll('pre.code.shell').forEach(function (p) { p.innerHTML = shell(p.textContent); });
})();
