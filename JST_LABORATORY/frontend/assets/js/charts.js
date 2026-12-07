/* High-DPI Canvas Charts & Confusion Matrix Renderer (Zero external dependencies) */
const JSTCharts = {
  palette: ['#1d6ce0', '#f59e0b', '#10b981', '#8b5cf6', '#ef4444', '#06b6d4', '#ec4899'],

  _prepCanvas(canvas) {
    const parent = canvas.parentElement;
    const width = Math.max(parent ? parent.clientWidth : 340, 220);
    const height = Math.max(parent ? parent.clientHeight : 175, 140);
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    return { ctx, width, height };
  },

  drawLineChart(canvas, seriesList, options = {}) {
    if (!canvas) return;
    const { ctx, width, height } = this._prepCanvas(canvas);
    const pad = { top: 14, right: 14, bottom: 26, left: 40 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const validSeries = (seriesList || []).filter((s) => Array.isArray(s.data) && s.data.length > 0);
    if (validSeries.length === 0) {
      ctx.fillStyle = '#94a3b8';
      ctx.font = '12px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Belum ada data grafik', width / 2, height / 2);
      return;
    }

    let allVals = [];
    let maxLen = 1;
    validSeries.forEach((s) => {
      allVals = allVals.concat(s.data.map(Number).filter(Number.isFinite));
      if (s.data.length > maxLen) maxLen = s.data.length;
    });

    let yMin = options.yMin !== undefined ? options.yMin : Math.min(...allVals);
    let yMax = options.yMax !== undefined ? options.yMax : Math.max(...allVals);
    if (Math.abs(yMax - yMin) < 1e-6) {
      yMin -= 0.5;
      yMax += 0.5;
    } else {
      const margin = (yMax - yMin) * 0.08;
      if (options.yMin === undefined) yMin -= margin;
      if (options.yMax === undefined) yMax += margin;
    }

    // Gridlines
    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 1;
    ctx.fillStyle = '#64748b';
    ctx.font = '10.5px Inter, sans-serif';
    const ticks = 4;
    for (let i = 0; i <= ticks; i++) {
      const frac = i / ticks;
      const yPos = pad.top + plotH * (1 - frac);
      ctx.beginPath();
      ctx.moveTo(pad.left, yPos);
      ctx.lineTo(width - pad.right, yPos);
      ctx.stroke();

      const val = yMin + (yMax - yMin) * frac;
      ctx.textAlign = 'right';
      ctx.fillText(Math.abs(val) < 10 ? val.toFixed(2) : val.toFixed(0), pad.left - 6, yPos + 3);
    }

    // X axis labels
    ctx.textAlign = 'center';
    const xTicks = Math.min(4, Math.max(1, maxLen - 1));
    for (let i = 0; i <= xTicks; i++) {
      const idx = Math.round((i / xTicks) * (maxLen - 1));
      const xPos = pad.left + (maxLen > 1 ? (idx / (maxLen - 1)) * plotW : plotW / 2);
      ctx.fillText(String(idx + 1), xPos, height - 8);
    }

    // Zero line if range crosses 0
    if (yMin < 0 && yMax > 0) {
      const zeroY = pad.top + plotH * (1 - (0 - yMin) / (yMax - yMin));
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = '#cbd5e1';
      ctx.beginPath();
      ctx.moveTo(pad.left, zeroY);
      ctx.lineTo(width - pad.right, zeroY);
      ctx.stroke();
      ctx.restore();
    }

    // Draw series lines
    validSeries.forEach((s, sIdx) => {
      const color = s.color || this.palette[sIdx % this.palette.length];
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      s.data.forEach((v, i) => {
        const x = pad.left + (s.data.length > 1 ? (i / (s.data.length - 1)) * plotW : plotW / 2);
        const y = pad.top + plotH * (1 - (Number(v) - yMin) / (yMax - yMin));
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      // Single point dot if length == 1
      if (s.data.length === 1) {
        const x = pad.left + plotW / 2;
        const y = pad.top + plotH * (1 - (Number(s.data[0]) - yMin) / (yMax - yMin));
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(x, y, 4, 0, Math.PI * 2);
        ctx.fill();
      }
    });
  },

  drawHistogram(canvas, histData, color = '#06b6d4', xLabel = '') {
    if (!canvas) return;
    const { ctx, width, height } = this._prepCanvas(canvas);
    const pad = { top: 14, right: 12, bottom: 26, left: 36 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const counts = histData?.counts || [];
    const labels = histData?.labels || [];
    if (!counts.length) {
      ctx.fillStyle = '#94a3b8';
      ctx.font = '12px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Belum ada distribusi data', width / 2, height / 2);
      return;
    }

    const maxC = Math.max(...counts, 1);
    ctx.strokeStyle = '#e2e8f0';
    ctx.fillStyle = '#64748b';
    ctx.font = '10.5px Inter, sans-serif';
    for (let i = 0; i <= 3; i++) {
      const y = pad.top + plotH * (1 - i / 3);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(width - pad.right, y);
      ctx.stroke();
      ctx.textAlign = 'right';
      ctx.fillText(String(Math.round((maxC * i) / 3)), pad.left - 5, y + 3);
    }

    const barW = plotW / counts.length;
    counts.forEach((c, i) => {
      const h = (c / maxC) * plotH;
      const x = pad.left + i * barW + 1;
      const y = pad.top + plotH - h;
      ctx.fillStyle = color;
      ctx.fillRect(x, y, Math.max(barW - 2, 2), h);

      if (i % Math.max(1, Math.floor(counts.length / 4)) === 0) {
        ctx.fillStyle = '#64748b';
        ctx.textAlign = 'center';
        ctx.fillText(labels[i] || '', x + barW / 2, height - 8);
      }
    });

    if (xLabel) {
      ctx.fillStyle = '#475569';
      ctx.font = '10px Inter, sans-serif';
      ctx.textAlign = 'right';
      ctx.fillText(xLabel, width - pad.right, height - 8);
    }
  },

  drawBarChart(canvas, labels, values, color = '#1d6ce0') {
    if (!canvas) return;
    const { ctx, width, height } = this._prepCanvas(canvas);
    const pad = { top: 18, right: 16, bottom: 34, left: 42 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    if (!values.length) return;
    const minV = Math.min(0, ...values);
    const maxV = Math.max(1, ...values);
    const span = Math.max(maxV - minV, 1);
    const slot = plotW / values.length;
    const barW = Math.min(48, slot * 0.6);

    ctx.strokeStyle = '#e2e8f0';
    for (let i = 0; i <= 4; i++) {
      const y = pad.top + plotH * (1 - i / 4);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(width - pad.right, y);
      ctx.stroke();
    }

    values.forEach((val, i) => {
      const h = (Math.max(0, val - minV) / span) * plotH;
      const x = pad.left + i * slot + (slot - barW) / 2;
      const y = pad.top + plotH - h;
      ctx.fillStyle = this.palette[i % this.palette.length] || color;
      ctx.fillRect(x, y, barW, h);
      ctx.fillStyle = '#0f172a';
      ctx.font = 'bold 11px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(String(val), x + barW / 2, y - 4);
      ctx.fillStyle = '#475569';
      ctx.font = '10.5px Inter, sans-serif';
      const lbl = String(labels[i] || '').slice(0, 14);
      ctx.fillText(lbl, x + barW / 2, height - 10);
    });
  },

  renderConfusionMatrix(container, cm) {
    if (!container) return;
    if (!cm || !cm.matrix || !cm.matrix.length) {
      container.innerHTML = '<div style="color:#94a3b8;font-size:12.5px;">Tidak ada confusion matrix (Regresi / Clustering)</div>';
      return;
    }
    const labels = cm.labels || cm.matrix.map((_, i) => String(i));
    const maxV = Math.max(cm.max_value || 1, 1);
    let html = '<table class="cm-table"><thead><tr><th></th>';
    labels.forEach((l) => {
      html += `<th>${l}</th>`;
    });
    html += '</tr></thead><tbody>';
    cm.matrix.forEach((row, rIdx) => {
      html += `<tr><th>${labels[rIdx]}</th>`;
      row.forEach((val) => {
        const ratio = val / maxV;
        const alpha = 0.1 + ratio * 0.82;
        const textCol = ratio > 0.55 ? '#ffffff' : '#0f172a';
        html += `<td style="background:rgba(29, 108, 224, ${alpha.toFixed(2)});color:${textCol};">${val}</td>`;
      });
      html += '</tr>';
    });
    html += '</tbody></table>';
    container.innerHTML = html;
  },
};

window.JSTCharts = JSTCharts;
