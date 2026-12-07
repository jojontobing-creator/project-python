/* Detail Perhitungan Neuron & Manual Panduan JST Calculator */
document.addEventListener('DOMContentLoaded', async () => {
  await JSTApi.initLayout(
    'calculation',
    '<a href="/pages/dashboard.html">Home</a> / <a href="/pages/calculation.html">Perhitungan</a> / <strong>Detail Perhitungan</strong>'
  );

  let expId = JSTApi.getQueryParam('exp_id');
  let availableEpochs = [];
  let currentEpoch = 1;
  let currentTrace = null;
  let currentGraph = null;
  let currentTrajectories = null;
  let selectedNeuronId = JSTApi.getQueryParam('neuron') || null;
  let activeStepNo = 1;

  const expSelect = document.getElementById('calc-exp-select');

  async function loadExperimentList() {
    const data = await JSTApi.get('/api/experiments?limit=30');
    const exps = data.experiments || [];
    expSelect.innerHTML = exps
      .map((e) => `<option value="${e.id}">#${e.id} ${e.method_name} (${e.dataset_name})</option>`)
      .join('');
    if (!expId && exps.length) expId = String(exps[0].id);
    if (expId) expSelect.value = expId;
  }

  async function loadTrace(epoch = null) {
    if (!expId) return;
    const url = `/api/calculations/experiment/${expId}/trace` + (epoch ? `?epoch=${epoch}` : '');
    const data = await JSTApi.get(url);
    availableEpochs = data.available_epochs || [1];
    currentEpoch = data.current_epoch || availableEpochs[availableEpochs.length - 1];
    currentTrace = data.trace;
    currentGraph = data.architecture_graph;
    currentTrajectories = data.neuron_trajectories;

    document.getElementById('calc-title').textContent = `Detail Perhitungan Neuron ${data.experiment.method_name}`;
    if (!selectedNeuronId && currentTrace?.neurons?.length) {
      selectedNeuronId = currentTrace.neurons[0].id;
    }
    renderEpochNav();
    renderTraceView();
  }

  function renderEpochNav() {
    const idx = availableEpochs.indexOf(currentEpoch);
    const prevEp = idx > 0 ? availableEpochs[idx - 1] : null;
    const nextEp = idx >= 0 && idx < availableEpochs.length - 1 ? availableEpochs[idx + 1] : null;
    const maxEp = currentTrace?.max_epochs || availableEpochs[availableEpochs.length - 1] || currentEpoch;

    const prevBtn = document.getElementById('btn-prev-epoch');
    const currBtn = document.getElementById('btn-curr-epoch');
    const nextBtn = document.getElementById('btn-next-epoch');

    prevBtn.disabled = !prevEp;
    prevBtn.textContent = prevEp ? `‹ Epoch ${prevEp}` : '‹ Awal';
    prevBtn.onclick = () => prevEp && loadTrace(prevEp);

    currBtn.textContent = `Epoch ${currentEpoch} / ${maxEp}`;

    nextBtn.disabled = !nextEp;
    nextBtn.textContent = nextEp ? `Epoch ${nextEp} ›` : 'Akhir ›';
    nextBtn.onclick = () => nextEp && loadTrace(nextEp);
  }

  function renderTraceView() {
    if (!currentTrace) return;
    const neurons = currentTrace.neurons || [];
    const activeNeuron = neurons.find((n) => n.id === selectedNeuronId) || neurons[0];
    if (activeNeuron) selectedNeuronId = activeNeuron.id;

    // 1. Visualisasi Neuron yang Dipilih
    NeuronRenderer.render(document.getElementById('calc-neuron-svg'), currentGraph, {
      width: 310,
      height: 215,
      selectedId: selectedNeuronId,
      showLayerTitles: false,
      showSideLabels: false,
      nodeRadius: 14,
      onSelect: (nid) => {
        selectedNeuronId = nid;
        renderTraceView();
      },
    });
    const selLabel = document.getElementById('selected-neuron-label');
    if (selLabel && activeNeuron) {
      selLabel.innerHTML = `<span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#fb923c;margin-right:6px;"></span>Neuron Terpilih: <strong>${activeNeuron.label}</strong>`;
    }

    // 2. Langkah Perhitungan
    const stepBox = document.getElementById('calc-steps-list');
    const steps = currentTrace.steps || [];
    stepBox.innerHTML = steps
      .map(
        (s) => `
      <div class="step-item ${s.step_no === activeStepNo ? 'active' : ''}" data-step="${s.step_no}">
        <span class="step-badge">${s.step_no}</span>
        <div>
          <div>${s.title}</div>
          <div style="font-size:11px;color:#64748b;">Hasil: <strong>${s.result}</strong></div>
        </div>
      </div>`
      )
      .join('');
    stepBox.querySelectorAll('.step-item').forEach((el) => {
      el.addEventListener('click', () => {
        activeStepNo = parseInt(el.getAttribute('data-step'), 10);
        renderTraceView();
      });
    });

    // 3. Rumus dan Substitusi
    const activeStep = steps.find((s) => s.step_no === activeStepNo);
    const formulaText = activeNeuron ? formatReadableFormula(activeNeuron.formula_latex) : formatReadableFormula(activeStep?.formula_latex || '');
    document.getElementById('calc-formula-main').textContent = formulaText;
    document.getElementById('calc-substitution-text').innerHTML =
      `<div><strong>${activeNeuron ? activeNeuron.label : 'Langkah ' + activeStepNo}</strong></div>` +
      `<div style="margin-top:4px;">${activeNeuron ? activeNeuron.substitution : (activeStep?.substitution_text || '')}</div>` +
      (activeStep ? `<div style="margin-top:6px;color:#475569;font-size:11.5px;">Langkah ${activeStep.step_no}: ${activeStep.substitution_text}</div>` : '');

    // 4. Hasil Perhitungan
    if (activeNeuron) {
      document.getElementById('calc-results-kv').innerHTML = `
        <div class="kv-row"><span class="kv-label">Net Input (${activeNeuron.id})</span><span class="kv-val">${activeNeuron.net_input}</span></div>
        <div class="kv-row"><span class="kv-label">Aktivasi (${activeNeuron.activation_name})</span><span class="kv-val">${activeNeuron.activation}</span></div>
        <div class="kv-row"><span class="kv-label">Target (t)</span><span class="kv-val">${activeNeuron.target !== null ? activeNeuron.target : '-'}</span></div>
        <div class="kv-row"><span class="kv-label">Error (e/δ)</span><span class="kv-val">${activeNeuron.error !== null ? activeNeuron.error : '-'}</span></div>
        <div class="kv-row"><span class="kv-label">Delta (Δ)</span><span class="kv-val">${activeNeuron.delta !== null ? activeNeuron.delta : '-'}</span></div>
      `;

      // 5. Update Bobot & Bias
      const wBefore = activeNeuron.weights_before || [];
      const wAfter = activeNeuron.weights_after || [];
      let updHtml = `<div class="update-row" style="font-weight:700;color:#64748b;font-size:11px;"><span>Param</span><span>Sebelum</span><span></span><span>Sesudah</span></div>`;
      wBefore.slice(0, 6).forEach((wb, i) => {
        const wa = wAfter[i] !== undefined ? wAfter[i] : wb;
        updHtml += `<div class="update-row"><strong>w${i + 1}</strong><span>${Number(wb).toFixed(4)}</span><span class="update-arrow">→</span><strong>${Number(wa).toFixed(4)}</strong></div>`;
      });
      updHtml += `<div class="update-row"><strong>b</strong><span>${Number(activeNeuron.bias_before).toFixed(4)}</span><span class="update-arrow">→</span><strong>${Number(activeNeuron.bias_after).toFixed(4)}</strong></div>`;
      document.getElementById('calc-weight-updates').innerHTML = updHtml;
    }

    // 6. Tabel Bobot Jaringan
    const wt = currentTrace.weight_table || [];
    const maxW = Math.min(Math.max(...wt.map((r) => (r.weights || []).length), 1), 5);
    const wtHead = document.getElementById('calc-wt-head');
    const wtBody = document.getElementById('calc-wt-body');
    let headHtml = '<tr><th>Dari → Ke</th>';
    for (let i = 0; i < maxW; i++) headHtml += `<th>w${i + 1}</th>`;
    headHtml += '<th>Bias</th></tr>';
    wtHead.innerHTML = headHtml;
    wtBody.innerHTML = wt
      .slice(0, 10)
      .map((r) => {
        let cols = `<td><strong>${r.from_to}</strong></td>`;
        for (let i = 0; i < maxW; i++) {
          const val = r.weights && r.weights[i] !== undefined ? Number(r.weights[i]).toFixed(3) : '-';
          cols += `<td>${val}</td>`;
        }
        cols += `<td>${Number(r.bias).toFixed(3)}</td>`;
        return `<tr>${cols}</tr>`;
      })
      .join('');

    // 7. Grafik Aktivasi Neuron
    const trajSeries = currentTrajectories?.series || {};
    const trajList = Object.entries(trajSeries).map(([k, arr], idx) => ({
      label: k,
      data: arr,
      color: JSTCharts.palette[idx % JSTCharts.palette.length],
    }));
    JSTCharts.drawLineChart(document.getElementById('calc-neuron-act-chart'), trajList);
    document.getElementById('calc-traj-legend').innerHTML = trajList
      .map((s) => `<span><span class="legend-dot" style="background:${s.color};"></span>${s.label}</span>`)
      .join('');

    // 8. Detail Iterasi
    const m = currentTrace.metrics || {};
    document.getElementById('calc-iter-kv').innerHTML = `
      <div class="kv-row"><span class="kv-label">Iterasi</span><span class="kv-val">${m.iteration || '-'}</span></div>
      <div class="kv-row"><span class="kv-label">Loss</span><span class="kv-val">${m.loss ?? '-'}</span></div>
      <div class="kv-row"><span class="kv-label">Akurasi</span><span class="kv-val">${m.accuracy !== null && m.accuracy !== undefined ? m.accuracy + '%' : '-'}</span></div>
      <div class="converged-pill">${m.status === 'Konvergen' ? '✓ Konvergen' : '● ' + (m.status || 'Berjalan')}</div>
    `;
  }

  function formatReadableFormula(latex) {
    if (!latex) return 'z = Σ(xᵢ · wᵢ) + b';
    if (latex.includes('1 + e^{-net}')) return 'y = 1 / (1 + e^(-net))';
    if (latex.includes('1 + e^{-z_h}')) return 'h = 1 / (1 + e^(-z_h))';
    if (latex.includes('\\phi_j')) return 'φⱼ(x) = exp( -||x - cⱼ||² / (2σⱼ²) )';
    if (latex.includes('\\sqrt')) return 'dⱼ = √Σ (xᵢ - wⱼᵢ)²';
    if (latex.includes('t - y')) return 'y = Σ xᵢwᵢ + b ,  E = ½(t - y)²';
    if (latex.includes('w_i')) return 'wᵢ(baru) = wᵢ(lama) + η(t - ŷ)xᵢ';
    return latex.replace(/\\text\{([^}]+)\}/g, '$1').replace(/\\/g, '');
  }

  expSelect.addEventListener('change', () => {
    expId = expSelect.value;
    selectedNeuronId = null;
    loadTrace();
  });

  // Tab switcher: Experiment Trace vs Manual Panduan JST Calculator
  document.querySelectorAll('.tab-btn[data-tab]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn[data-tab]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      const tab = btn.getAttribute('data-tab');
      document.getElementById('tab-trace').style.display = tab === 'trace' ? 'block' : 'none';
      document.getElementById('tab-manual').style.display = tab === 'manual' ? 'block' : 'none';
      if (tab === 'trace') renderTraceView();
    });
  });

  // Manual Panduan JST Calculator presets
  const manualPresets = {
    perceptron: { inputs: '[1, 1]', target: '1', params: '{"weights":[0.2,-0.1],"bias":0,"learning_rate":0.1,"threshold":0}' },
    adaline: { inputs: '[1, 1]', target: '1', params: '{"weights":[0.2,-0.1],"bias":0,"learning_rate":0.1}' },
    mlp: { inputs: '[1, 0]', target: '1', params: '{"v_weights":[[0.2],[-0.1]],"b_hidden":[0.1],"w_weights":[[0.3]],"b_output":[-0.2],"learning_rate":0.1}' },
    rbfn: { inputs: '[1, 1]', target: '0.5', params: '{"centers":[[0,0],[2,2]],"sigmas":[1,1],"beta":[[0.6],[0.4]],"bias_out":[0.1]}' },
    lvq: { inputs: '[1, 1]', target: 'A', params: '{"prototypes":[[0.5,0.5],[2,2]],"prototype_classes":["A","B"],"learning_rate":0.2}' },
  };

  const manualMethodEl = document.getElementById('manual-method');
  function applyManualPreset() {
    const p = manualPresets[manualMethodEl.value];
    if (!p) return;
    document.getElementById('manual-inputs').value = p.inputs;
    document.getElementById('manual-target').value = p.target;
    document.getElementById('manual-params').value = p.params;
  }
  manualMethodEl?.addEventListener('change', applyManualPreset);
  applyManualPreset();

  document.getElementById('manual-calc-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const m = manualMethodEl.value;
      const inputs = JSON.parse(document.getElementById('manual-inputs').value);
      const rawT = document.getElementById('manual-target').value.trim();
      const params = JSON.parse(document.getElementById('manual-params').value);
      const body = {
        method_id: m,
        inputs,
        params,
        target: rawT === '' ? null : (isNaN(Number(rawT)) ? null : Number(rawT)),
        target_label: rawT === '' ? null : (isNaN(Number(rawT)) ? rawT : null),
      };
      const res = await JSTApi.post('/api/calculations/manual', body);
      const t = res.trace;
      const outEl = document.getElementById('manual-result-box');
      outEl.innerHTML = `
        <div class="alert alert-success"><strong>Hasil Hitung Manual (${m.toUpperCase()}) sesuai Panduan JST</strong></div>
        <div class="step-list" style="margin-bottom:14px;">
          ${t.steps.map((s) => `<div class="step-item active"><span class="step-badge">${s.step_no}</span><div><strong>${s.title}</strong>: <code>${s.substitution_text}</code> → <strong>${s.result}</strong></div></div>`).join('')}
        </div>
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>Neuron</th><th>Net / Jarak</th><th>Aktivasi</th><th>Error</th><th>Delta</th><th>Substitusi</th><th>Bobot Baru</th></tr></thead>
            <tbody>
              ${t.neurons.map((n) => `<tr><td><strong>${n.label}</strong></td><td>${n.net_input}</td><td>${n.activation}</td><td>${n.error ?? '-'}</td><td>${n.delta ?? '-'}</td><td><code>${n.substitution}</code></td><td><code>${JSON.stringify(n.weights_after)}</code></td></tr>`).join('')}
            </tbody>
          </table>
        </div>`;
    } catch (err) {
      document.getElementById('manual-result-box').innerHTML = `<div class="alert alert-danger">${err.message}</div>`;
    }
  });

  await loadExperimentList();
  await loadTrace();
});
