(function () {
  // Pengaturan tema gelap & terang
  var root = document.documentElement;
  var themeBtn = document.getElementById('theme-toggle');
  var darkQuery = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;

  function activeTheme() {
    var attr = root.getAttribute('data-theme');
    if (attr === 'light' || attr === 'dark') return attr;
    return darkQuery && darkQuery.matches ? 'dark' : 'light';
  }

  function syncThemeButton(theme) {
    if (!themeBtn) return;
    var isDark = theme === 'dark';
    var label = isDark ? 'Ganti ke mode terang' : 'Ganti ke mode gelap';
    themeBtn.setAttribute('aria-label', label);
    themeBtn.setAttribute('title', label);
    themeBtn.setAttribute('aria-pressed', isDark ? 'true' : 'false');
  }

  if (themeBtn) {
    syncThemeButton(activeTheme());
    themeBtn.addEventListener('click', function () {
      var next = activeTheme() === 'dark' ? 'light' : 'dark';
      root.setAttribute('data-theme', next);
      try { localStorage.setItem('theme', next); } catch (e) {}
      syncThemeButton(next);
    });
  }

  if (darkQuery && darkQuery.addEventListener) {
    darkQuery.addEventListener('change', function () {
      var saved = null;
      try { saved = localStorage.getItem('theme'); } catch (e) {}
      if (!saved) syncThemeButton(activeTheme());
    });
  }

  // Menu mobile
  var burger = document.querySelector('.burger'), menu = document.getElementById('menu');
  if (burger && menu) {
    burger.addEventListener('click', function () {
      var open = menu.classList.toggle('open');
      burger.setAttribute('aria-expanded', open ? 'true' : 'false');
    });
  }
  // Isi cepat formulir
  var el = document.getElementById('presets');
  if (el) {
    var presets = JSON.parse(el.textContent);
    document.querySelectorAll('[data-preset]').forEach(function (btn) {
      btn.addEventListener('click', function () {
        var p = presets[btn.dataset.preset] || {};
        Object.keys(p).forEach(function (k) { var f = document.getElementById(k); if (f) f.value = p[k]; });
      });
    });
  }
  // Gulir ke hasil
  var hasil = document.getElementById('hasil');
  if (hasil) { hasil.scrollIntoView({ behavior: 'smooth', block: 'start' }); hasil.focus({ preventScroll: true }); }
})();
