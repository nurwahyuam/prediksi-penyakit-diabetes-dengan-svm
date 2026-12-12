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

  function mk(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }

  function renderModelBars(container, rows, metricKey, chosenName) {
    if (!container || !rows || !rows.length) return;
    container.innerHTML = '';
    var valid = rows.filter(function (r) { return typeof r[metricKey] === 'number'; });
    if (!valid.length) {
      container.appendChild(mk('p', 'muted small', '-'));
      return;
    }
    var axis = mk('div', 'mbar-axis');
    ['0', '0,25', '0,50', '0,75', '1,00'].forEach(function (t) { axis.appendChild(mk('span', '', t)); });
    container.appendChild(axis);
    var list = mk('div', 'mbar-list');
    valid.forEach(function (r) {
      var val = Math.max(0, Math.min(1, Number(r[metricKey]) || 0));
      var row = mk('div', 'mbar-row' + (r.Model === chosenName ? ' is-chosen' : ''));
      row.appendChild(mk('span', 'mbar-name', r.Model));
      var track = mk('div', 'mbar-track');
      var fill = mk('span', 'mbar-fill');
      fill.style.width = (val * 100).toFixed(1) + '%';
      track.appendChild(fill);
      row.appendChild(track);
      row.appendChild(mk('span', 'mbar-val', val.toFixed(3).replace('.', ',')));
      list.appendChild(row);
    });
    container.appendChild(list);
  }

  function renderConfusionMatrix(container, cm, classNames) {
    if (!container || !cm || !cm.length) return;
    container.innerHTML = '';
    var n = cm.length;
    var labels = (classNames && classNames.length === n) ? classNames : cm.map(function (_, i) { return String(i); });
    var wrap = mk('div', 'cm-wrap');
    var table = mk('table', 'cm-table');
    var thead = table.createTHead();
    var hr = thead.insertRow();
    hr.appendChild(mk('th', 'cm-corner', 'Aktual \\ Prediksi'));
    labels.forEach(function (l) { hr.appendChild(mk('th', '', l)); });
    var tbody = table.createTBody();
    cm.forEach(function (rowVals, i) {
      var tr = tbody.insertRow();
      tr.appendChild(mk('th', '', labels[i]));
      var rowSum = rowVals.reduce(function (a, b) { return a + b; }, 0) || 1;
      rowVals.forEach(function (v, j) {
        var ratio = v / rowSum;
        var td = mk('td', 'cm-cell' + (i === j ? ' cm-diag' : ''));
        td.style.setProperty('--alpha', (0.08 + ratio * 0.72).toFixed(3));
        td.appendChild(mk('b', '', Number(v).toLocaleString('id-ID')));
        td.appendChild(mk('small', '', (ratio * 100).toFixed(1).replace('.', ',') + '%'));
        tr.appendChild(td);
      });
    });
    wrap.appendChild(table);
    container.appendChild(wrap);
  }

  function bindModelPanel(res, metricSel, modelsEl, cmSel, cmEl) {
    if (!res || !res.results || !res.results.length) return;
    var rows = res.results;
    function drawBars() {
      renderModelBars(modelsEl, rows, metricSel.value, res.chosen);
    }
    metricSel.onchange = drawBars;
    drawBars();

    var withCm = rows.filter(function (r) { return Array.isArray(r.Confusion_matrix); });
    cmSel.innerHTML = '';
    withCm.forEach(function (r) {
      var opt = document.createElement('option');
      opt.value = r.Model;
      opt.textContent = r.Model;
      if (r.Model === res.chosen) opt.selected = true;
      cmSel.appendChild(opt);
    });
    function drawCm() {
      var found = withCm.filter(function (r) { return r.Model === cmSel.value; })[0] || withCm[0];
      if (found) renderConfusionMatrix(cmEl, found.Confusion_matrix, res.class_names);
    }
    cmSel.onchange = drawCm;
    drawCm();
  }

  function renderFeatureComparison(container, items, classes) {
    if (!container || !items || !items.length) return;
    container.innerHTML = '';
    var legend = mk('div', 'cmp-legend');
    var palette = ['c-user', 'c-0', 'c-1', 'c-2'];
    var hasUser = items[0].user !== undefined;
    if (hasUser) {
      var lu = mk('span', 'cmp-tag');
      lu.appendChild(mk('i', 'cmp-dot ' + palette[0]));
      lu.appendChild(document.createTextNode('Input Anda'));
      legend.appendChild(lu);
    }
    classes.forEach(function (c, idx) {
      var lt = mk('span', 'cmp-tag');
      lt.appendChild(mk('i', 'cmp-dot ' + palette[(idx + 1) % palette.length]));
      lt.appendChild(document.createTextNode(c));
      legend.appendChild(lt);
    });
    container.appendChild(legend);

    var grid = mk('div', 'cmp-grid');
    items.forEach(function (item) {
      var block = mk('div', 'cmp-item');
      block.appendChild(mk('div', 'cmp-title', item.label));
      if (hasUser) {
        var rUser = mk('div', 'cmp-bar-row');
        rUser.appendChild(mk('span', 'cmp-lbl', 'Anda'));
        var tUser = mk('div', 'cmp-track');
        var fUser = mk('span', 'cmp-fill ' + palette[0]);
        fUser.style.width = Math.min(100, (item.user / item.max) * 100).toFixed(1) + '%';
        tUser.appendChild(fUser);
        rUser.appendChild(tUser);
        rUser.appendChild(mk('span', 'cmp-val', String(item.user).replace('.', ',')));
        block.appendChild(rUser);
      }
      item.series.forEach(function (s, idx) {
        var rCls = mk('div', 'cmp-bar-row');
        rCls.appendChild(mk('span', 'cmp-lbl', s.nama));
        var tCls = mk('div', 'cmp-track');
        var fCls = mk('span', 'cmp-fill ' + palette[(idx + 1) % palette.length]);
        fCls.style.width = Math.min(100, (s.nilai / item.max) * 100).toFixed(1) + '%';
        tCls.appendChild(fCls);
        rCls.appendChild(tCls);
        rCls.appendChild(mk('span', 'cmp-val', String(s.nilai).replace('.', ',')));
        block.appendChild(rCls);
      });
      grid.appendChild(block);
    });
    container.appendChild(grid);
  }

  window.AppCharts = {
    bindModelPanel: bindModelPanel,
    renderFeatureComparison: renderFeatureComparison
  };

  var cmpEl = document.getElementById('compare-data');
  var cmpBox = document.getElementById('compare-chart');
  if (cmpEl && cmpBox) {
    var cmpData = JSON.parse(cmpEl.textContent);
    renderFeatureComparison(cmpBox, cmpData.items, cmpData.classes);
  }

  var ringEl = document.getElementById('ringkasan-data');
  if (ringEl) {
    var ring = JSON.parse(ringEl.textContent);
    var tm = document.getElementById('tentang-means');
    if (tm && ring.summary && ring.summary.rata_fitur) {
      var rata = ring.summary.rata_fitur;
      var clsList = Object.keys(rata);
      var metaMap = [
        { key: 'BMI', label: 'BMI', max: 40 },
        { key: 'GenHlth', label: 'Kesehatan Umum (1-5)', max: 5 },
        { key: 'Age', label: 'Kelompok Usia (1-13)', max: 13 },
        { key: 'Income', label: 'Pendapatan (1-8)', max: 8 },
        { key: 'HighBP', label: 'Tekanan Darah Tinggi', max: 1 },
        { key: 'HighChol', label: 'Kolesterol Tinggi', max: 1 }
      ];
      var items = metaMap.map(function (m) {
        return {
          label: m.label,
          max: m.max,
          series: clsList.filter(function (c) { return rata[c] && rata[c][m.key] !== undefined; })
            .map(function (c) { return { nama: c, nilai: rata[c][m.key] }; })
        };
      }).filter(function (it) { return it.series.length > 0; });
      renderFeatureComparison(tm, items, clsList);
    }
    var tMetric = document.getElementById('tentang-metric');
    var tModels = document.getElementById('tentang-models');
    var tCmSel = document.getElementById('tentang-cm-model');
    var tCm = document.getElementById('tentang-cm');
    if (tMetric && tModels && tCmSel && tCm) {
      bindModelPanel(ring, tMetric, tModels, tCmSel, tCm);
    }
  }
})();
