/* Dashboard Laboratorium JST Controller */
document.addEventListener('DOMContentLoaded', async () => {
  await JSTApi.initLayout('dashboard', '<strong>Dashboard</strong>');

  let currentExp = null;
  let allExps = [];

  async function loadDashboard(expId = null) {
    try {
      const [sys, expsData] = await Promise.all([
        JSTApi.get('/api/admin/system'),
        JSTApi.get('/api/experiments?limit=20'),
      ]);

      document.getElementById('kpi-methods').textContent = sys.methods_count ?? 19;
      document.getElementById('kpi-datasets').textContent = sys.datasets_count ?? 0;
      document.getElementById('kpi-experiments').textContent = sys.experiments_count ?? 0;
      document.getElementById('kpi-best-acc').textContent = `${Number(sys.best_accuracy || 0).toFixed(1)}%`;

      allExps = expsData.experiments || [];
      const targetId = expId || (allExps[0] ? allExps[0].id : null);
      renderHistoryTable(allExps, targetId);

      if (targetId) {
        const detail = await JSTApi.get(`/api/experiments/${targetId}`);
        currentExp = detail.experiment;
        renderExperimentVisuals(currentExp);
      }
    } catch (err) {
      console.error(err);
    }
  }

  function renderExperimentVisuals(exp) {
    if (!exp) return;
    const vis = exp.result?.visualizations || {};
    const labelEl = document.getElementById('active-exp-badge');
    if (labelEl) {
      labelEl.textContent = `${exp.method_name} • ${exp.dataset_name} (${exp.architecture})`;
    }

    // 1. Arsitektur Jaringan Saraf Tiruan
    NeuronRenderer.render(
      document.getElementById('dash-arch-svg'),
      vis.architecture_graph,
      {
        width: 440,
        height: 295,
        biasContainer: document.getElementById('dash-bias-strip'),
        onSelect: (nid) => {
          window.location.href = `/pages/calculation.html?exp_id=${exp.id}&neuron=${encodeURIComponent(nid)}`;
        },
      }
    );

    // 2. Kurva Loss Pelatihan
    const lc = vis.loss_curve || {};
    JSTCharts.drawLineChart(document.getElementById('chart-loss'), [
      { label: 'Train Loss', data: lc.train_loss || [], color: '#1d6ce0' },
      { label: 'Val Loss', data: lc.val_loss || [], color: '#f59e0b' },
    ], { yMin: 0 });

    // 3. Kurva Akurasi
    const ac = vis.accuracy_curve || {};
    JSTCharts.drawLineChart(document.getElementById('chart-acc'), [
      { label: 'Train Acc', data: ac.train_acc || [], color: '#1d6ce0' },
      { label: 'Val Acc', data: ac.val_acc || [], color: '#f59e0b' },
    ], { yMin: 0, yMax: 1.05 });

    // 4. Distribusi Error
    JSTCharts.drawHistogram(
      document.getElementById('chart-err-dist'),
      vis.activations?.error_distribution,
      '#0891b2',
      'Error'
    );

    // 5. Confusion Matrix
    JSTCharts.renderConfusionMatrix(
      document.getElementById('dash-cm-wrap'),
      vis.confusion_matrix
    );

    // 6. Perubahan Bobot (ΔW)
    const wd = vis.weight_delta || {};
    JSTCharts.drawLineChart(document.getElementById('chart-delta-w'), [
      { label: 'ΔW', data: wd.delta_w || [], color: '#1d6ce0' },
    ]);

    // 7. Distribusi Aktivasi
    JSTCharts.drawHistogram(
      document.getElementById('chart-act-dist'),
      vis.activations?.activation_distribution,
      '#06b6d4',
      exp.params?.hidden_activation || 'Aktivasi'
    );
  }

  function renderHistoryTable(exps, activeId = null) {
    const tbody = document.getElementById('dash-history-tbody');
    if (!tbody) return;
    if (!exps.length) {
      tbody.innerHTML = '<tr><td colspan="9" style="text-align:center;color:#94a3b8;">Belum ada eksperimen.</td></tr>';
      return;
    }
    tbody.innerHTML = exps
      .slice(0, 8)
      .map(
        (e) => `
      <tr class="${Number(e.id) === Number(activeId) ? 'active-row' : ''}">
        <td>${JSTApi.fmtDate(e.created_at)}</td>
        <td><strong>${e.method_name}</strong></td>
        <td>${e.dataset_name}</td>
        <td>${e.architecture}</td>
        <td>${e.epochs_run}</td>
        <td><strong>${e.accuracy !== null && e.accuracy !== undefined ? Number(e.accuracy).toFixed(1) + '%' : '-'}</strong></td>
        <td>${e.loss !== null && e.loss !== undefined ? Number(e.loss).toFixed(4) : '-'}</td>
        <td><span class="badge ${e.status === 'completed' ? 'badge-success' : 'badge-warning'}">${e.status === 'completed' ? 'Selesai' : e.status}</span></td>
        <td>
          <div class="action-group">
            <button class="btn btn-primary btn-sm" type="button" onclick="window.selectDashExp(${e.id})">Tampilkan</button>
            <a class="btn btn-outline btn-sm" href="/pages/calculation.html?exp_id=${e.id}">Detail</a>
          </div>
        </td>
      </tr>`
      )
      .join('');
  }

  window.selectDashExp = (id) => loadDashboard(id);
  window.addEventListener('resize', () => {
    if (currentExp) renderExperimentVisuals(currentExp);
  });

  await loadDashboard(JSTApi.getQueryParam('exp_id'));
});
