/* Experiment Runner Controller */
document.addEventListener('DOMContentLoaded', async () => {
  await JSTApi.initLayout('experiment', '<a href="/pages/dashboard.html">Home</a> / <strong>Eksperimen</strong>');

  const dsSel = document.getElementById('exp-dataset');
  const methodSel = document.getElementById('exp-method');
  const form = document.getElementById('experiment-form');
  const statusBox = document.getElementById('exp-status-box');
  let catalog = [];
  let datasets = [];

  async function initOptions() {
    try {
      const [dsRes, catRes] = await Promise.all([
        JSTApi.get('/api/datasets'),
        JSTApi.get('/api/algorithms/catalog'),
      ]);
      datasets = dsRes.datasets || [];
      dsSel.innerHTML = datasets
        .map((d) => `<option value="${d.id}">${d.name} (${d.row_count} baris, ${d.task_type})</option>`)
        .join('');

      catalog = catRes.methods || [];
      methodSel.innerHTML = catalog
        .map((m) => `<option value="${m.id}">${m.name} — [${m.category}]</option>`)
        .join('');

      const qMethod = JSTApi.getQueryParam('method');
      if (qMethod) methodSel.value = qMethod;
      applyMethodDefaults();
    } catch (err) {
      statusBox.innerHTML = `<div class="alert alert-danger">Gagal memuat konfigurasi: ${err.message}</div>`;
    }
  }

  function applyMethodDefaults() {
    const m = catalog.find((item) => item.id === methodSel.value);
    const ds = datasets.find((item) => String(item.id) === String(dsSel.value));
    if (!m) return;
    const dp = m.default_params || {};

    let compatWarn = '';
    if (ds && ds.task_type === 'regression' && !(m.tasks || []).includes('regression')) {
      compatWarn = `<div style="margin-top:6px;color:#b45309;"><strong>Catatan:</strong> Metode <em>${m.name}</em> dikhususkan untuk ${(m.tasks || []).join('/')}, sedangkan dataset terpilih bertipe <strong>regression</strong>.</div>`;
    }

    document.getElementById('method-desc-box').innerHTML =
      `<strong>${m.name}</strong> (${m.category}): ${m.short_desc}${compatWarn}`;
    if (dp.learning_rate !== undefined) document.getElementById('exp-lr').value = dp.learning_rate;
    if (dp.max_epochs !== undefined) document.getElementById('exp-epochs').value = dp.max_epochs;
    if (dp.hidden_layers !== undefined) {
      document.getElementById('exp-hidden').value = Array.isArray(dp.hidden_layers) ? dp.hidden_layers.join(',') : dp.hidden_layers;
    } else if (dp.num_centers !== undefined) {
      document.getElementById('exp-hidden').value = dp.num_centers;
    } else if (dp.hidden_neurons !== undefined) {
      document.getElementById('exp-hidden').value = dp.hidden_neurons;
    } else if (dp.num_clusters !== undefined) {
      document.getElementById('exp-hidden').value = dp.num_clusters;
    } else if (dp.latent_dim !== undefined) {
      document.getElementById('exp-hidden').value = dp.latent_dim;
    }
    if (dp.hidden_activation) document.getElementById('exp-activation').value = dp.hidden_activation;
    if (dp.optimizer) document.getElementById('exp-optimizer').value = dp.optimizer;
  }

  methodSel.addEventListener('change', applyMethodDefaults);
  dsSel.addEventListener('change', applyMethodDefaults);

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const runBtn = document.getElementById('run-exp-btn');
    runBtn.disabled = true;
    runBtn.textContent = 'Menjalankan Pelatihan...';
    statusBox.innerHTML = '<div class="alert alert-info">Sedang menjalankan preprocessing & pelatihan JST...</div>';

    const hiddenRaw = document.getElementById('exp-hidden').value.trim();
    const hiddenLayers = hiddenRaw.split(',').map((v) => parseInt(v.trim(), 10)).filter((n) => !isNaN(n) && n > 0);
    const firstSize = hiddenLayers[0] || 5;

    const payload = {
      name: document.getElementById('exp-name').value.trim() || null,
      dataset_id: parseInt(dsSel.value, 10),
      method_id: methodSel.value,
      params: {
        learning_rate: parseFloat(document.getElementById('exp-lr').value),
        max_epochs: parseInt(document.getElementById('exp-epochs').value, 10),
        hidden_layers: hiddenLayers.length ? hiddenLayers : [5],
        hidden_neurons: firstSize,
        num_centers: firstSize,
        num_clusters: firstSize,
        latent_dim: firstSize,
        hidden_activation: document.getElementById('exp-activation').value,
        optimizer: document.getElementById('exp-optimizer').value,
        random_seed: parseInt(document.getElementById('exp-seed').value, 10),
      },
      preprocessing: {
        scaler_type: document.getElementById('exp-scaler').value,
        missing_strategy: document.getElementById('exp-missing').value,
        train_ratio: 0.70,
        val_ratio: 0.15,
        test_ratio: 0.15,
      },
    };

    try {
      const res = await JSTApi.post('/api/experiments/run', payload);
      const exp = res.experiment;
      const metricSummary = exp.accuracy !== null && exp.accuracy !== undefined
        ? `Akurasi/Skor: <strong>${exp.accuracy}%</strong>`
        : `RMSE: <strong>${exp.metrics?.rmse ?? '-'}</strong>`;
      statusBox.innerHTML = `
        <div class="alert alert-success">
          <strong>Pelatihan Selesai!</strong> Eksperimen #${exp.id} (${exp.method_name}) • Arsitektur: <strong>${exp.architecture}</strong> •
          ${metricSummary} • Loss: <strong>${exp.loss}</strong>
          <div style="margin-top:10px;display:flex;gap:8px;flex-wrap:wrap;">
            <a class="btn btn-primary btn-sm" href="/pages/calculation.html?exp_id=${exp.id}">Lihat Detail Perhitungan Neuron</a>
            <a class="btn btn-outline btn-sm" href="/pages/dashboard.html?exp_id=${exp.id}">Buka di Dashboard</a>
            <a class="btn btn-outline btn-sm" href="/pages/visualization.html?exp_id=${exp.id}">Visualisasi Lengkap</a>
          </div>
        </div>`;

      const vis = exp.result?.visualizations || {};
      document.getElementById('exp-preview-card').style.display = 'block';
      NeuronRenderer.render(document.getElementById('exp-arch-preview'), vis.architecture_graph, { width: 420, height: 240 });
      JSTCharts.drawLineChart(document.getElementById('exp-loss-preview'), [
        { label: 'Train', data: vis.loss_curve?.train_loss || [], color: '#1d6ce0' },
        { label: 'Val', data: vis.loss_curve?.val_loss || [], color: '#f59e0b' },
      ]);
    } catch (err) {
      statusBox.innerHTML = `<div class="alert alert-danger">${err.message}</div>`;
    } finally {
      runBtn.disabled = false;
      runBtn.textContent = 'Jalankan Eksperimen JST';
    }
  });

  await initOptions();
});
