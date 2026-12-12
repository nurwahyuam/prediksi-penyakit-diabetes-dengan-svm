(function () {
  var $ = function (id) { return document.getElementById(id); };
  var timer = null;

  function setText(el, t) { el.textContent = t; }

  function loadDataset() {
    fetch('/api/dataset').then(function (r) { return r.json(); }).then(function (d) {
      var el = $('ds-status');
      if (!d.found) { setText(el, 'Dataset belum ada. Unggah berkas di bawah ini.'); return; }
      if (d.error) { setText(el, 'Berkas ' + d.file + ' tidak valid: ' + d.error); return; }
      setText(el, 'Dataset siap: ' + d.file + ' (' + d.baris.toLocaleString('id-ID') + ' baris, ' + d.kolom +
        ' kolom, duplikat ' + d.duplikat.toLocaleString('id-ID') + ').');
    });
  }

  $('ds-form').addEventListener('submit', function (e) {
    e.preventDefault();
    var f = $('ds-file').files[0];
    if (!f) { setText($('ds-status'), 'Pilih berkas terlebih dahulu.'); return; }
    var fd = new FormData(); fd.append('file', f);
    setText($('ds-status'), 'Mengunggah…');
    fetch('/api/dataset', { method: 'POST', body: fd }).then(function (r) { return r.json(); }).then(function (d) {
      if (d.error) { setText($('ds-status'), 'Gagal: ' + d.error); } else { loadDataset(); }
    }).catch(function () { setText($('ds-status'), 'Gagal mengunggah.'); });
  });

  function collect() {
    var preset = document.querySelector('input[name=preset]:checked').value;
    var body = { preset: preset, task: $('o-task').value, select_by: $('o-select').value,
                 drop_duplicates: $('o-dup').checked, run_smote: $('o-smote').checked };
    if (!$('o-tune').checked) { body.run_tuning = false; body.run_tuning_smote = false; }
    if (!$('o-smote').checked) { body.run_tuning_smote = false; }
    return body;
  }

  $('btn-start').addEventListener('click', function () {
    $('btn-start').disabled = true;
    fetch('/api/train', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(collect()) })
      .then(function (r) { return r.json().then(function (d) { return { ok: r.ok, d: d }; }); })
      .then(function (x) {
        if (!x.ok) { alert(x.d.error || 'Gagal memulai pelatihan.'); $('btn-start').disabled = false; return; }
        $('run').hidden = false; $('res').hidden = true; $('btn-cancel').hidden = false;
        poll(); timer = setInterval(poll, 1500);
      });
  });

  $('btn-cancel').addEventListener('click', function () { fetch('/api/train/cancel', { method: 'POST' }); });

  function pct(v) { return (v * 100).toFixed(1).replace('.', ',') + '%'; }
  function num(v) { return Number(v).toFixed(3).replace('.', ','); }

  function renderResults(res) {
    var rows = res.results.filter(function (r) { return r.Model !== 'Baseline mayoritas' || true; });
    var recKeys = Object.keys(rows[0]).filter(function (k) { return k.indexOf('Recall_') === 0; });
    var aucKeys = Object.keys(rows[0]).filter(function (k) { return k.indexOf('AUC_') === 0; });
    var t = $('res-table'); t.innerHTML = '';
    var head = t.createTHead().insertRow();
    ['Model', 'N latih', 'Accuracy', 'Balanced acc.', 'Macro-F1'].concat(recKeys.map(function (k) {
      return 'Recall ' + k.slice(7).replace(/_/g, ' ').toLowerCase(); })).concat(aucKeys.map(function (k) {
      return 'AUC ' + k.slice(4).replace(/_/g, ' ').toLowerCase(); })).forEach(function (h) {
      var th = document.createElement('th'); th.textContent = h; head.appendChild(th); });
    var tb = t.createTBody();
    rows.forEach(function (r) {
      var tr = tb.insertRow(); if (r.Model === res.chosen) tr.className = 'chosen';
      var cells = [r.Model, r.N_latih.toLocaleString('id-ID'), num(r.Accuracy), num(r.Balanced_Acc), num(r.Macro_F1)]
        .concat(recKeys.map(function (k) { return num(r[k]); }))
        .concat(aucKeys.map(function (k) { return r[k] === undefined ? '-' : num(r[k]); }));
      cells.forEach(function (c, i) { var td = tr.insertCell(); td.textContent = c; if (i > 0) td.className = 'n'; });
    });
    setText($('res-chosen'), 'Model terpilih untuk aplikasi: ' + res.chosen + ' (kriteria ' + res.select_by.replace(/_/g, ' ') +
      '). Total waktu ' + res.total_seconds + ' detik.');
    if (window.AppCharts) {
      window.AppCharts.bindModelPanel(res, $('chart-metric'), $('chart-models'), $('chart-cm-model'), $('chart-cm'));
    }
    $('res').hidden = false;
  }

  function poll() {
    fetch('/api/train/status').then(function (r) { return r.json(); }).then(function (s) {
      var bar = $('prog-bar'); bar.style.width = s.progress + '%';
      document.querySelector('.prog').setAttribute('aria-valuenow', Math.round(s.progress));
      var states = { running: 'Berjalan', done: 'Selesai', error: 'Galat', cancelled: 'Dibatalkan', idle: '' };
      setText($('prog-text'), (states[s.state] || s.state) + (s.stage ? ' · ' + s.stage : '') + ' · ' + Math.round(s.progress) + '%');
      var log = $('log'); setText(log, s.log.join('\n')); log.scrollTop = log.scrollHeight;
      if (s.state !== 'running') {
        clearInterval(timer); $('btn-start').disabled = false; $('btn-cancel').hidden = true;
        if (s.state === 'done' && s.result) { renderResults(s.result); }
        if (s.state === 'error') { setText($('prog-text'), 'Galat: ' + s.error); }
      }
    });
  }

  loadDataset();
  fetch('/api/train/status').then(function (r) { return r.json(); }).then(function (s) {
    if (s.state === 'running') {
      $('run').hidden = false; $('btn-start').disabled = true; $('btn-cancel').hidden = false; poll(); timer = setInterval(poll, 1500);
    } else {
      fetch('/api/results').then(function (r) { return r.json(); }).then(function (res) {
        if (res && res.available && res.results && res.results.length) { renderResults(res); }
      });
    }
  });
})();
