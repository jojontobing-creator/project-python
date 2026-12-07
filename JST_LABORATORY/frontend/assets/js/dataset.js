/* Dataset Management Controller */
document.addEventListener('DOMContentLoaded', async () => {
  await JSTApi.initLayout('dataset', '<a href="/pages/dashboard.html">Home</a> / <strong>Dataset</strong>');

  let datasets = [];
  let selectedId = null;

  function renderListRows() {
    const tbody = document.getElementById('dataset-list-tbody');
    const countBadge = document.getElementById('ds-count-badge');
    if (countBadge) countBadge.textContent = `${datasets.length} dataset`;

    if (!datasets.length) {
      tbody.innerHTML = '<tr><td colspan="6" style="text-align:center;color:#94a3b8;">Belum ada dataset.</td></tr>';
      return;
    }

    tbody.innerHTML = datasets
      .map(
        (d) => `
      <tr class="${Number(d.id) === Number(selectedId) ? 'active-row' : ''}" data-ds-id="${d.id}">
        <td><strong>${escapeHtml(d.name)}</strong><div style="font-size:11px;color:#64748b;">${escapeHtml(d.filename)}</div></td>
        <td><span class="badge badge-primary">${escapeHtml(d.task_type)}</span></td>
        <td>${d.row_count}</td>
        <td>${d.col_count}</td>
        <td><code>${escapeHtml(d.target_column || '-')}</code></td>
        <td>
          <div class="action-group">
            <button class="btn btn-primary btn-sm btn-preview-ds" type="button" data-id="${d.id}">Preview</button>
            ${d.source_type === 'upload' ? `<button class="btn btn-outline btn-sm btn-delete-ds" type="button" data-id="${d.id}">Hapus</button>` : ''}
          </div>
        </td>
      </tr>`
      )
      .join('');

    tbody.querySelectorAll('.btn-preview-ds').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = parseInt(btn.getAttribute('data-id'), 10);
        window.inspectDataset(id, true);
      });
    });

    tbody.querySelectorAll('.btn-delete-ds').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = parseInt(btn.getAttribute('data-id'), 10);
        window.deleteDataset(id);
      });
    });
  }

  async function refreshList() {
    try {
      const data = await JSTApi.get('/api/datasets');
      datasets = data.datasets || [];
      renderListRows();
      if (datasets.length && !selectedId) {
        await window.inspectDataset(datasets[0].id, false);
      }
    } catch (err) {
      document.getElementById('val-warnings').innerHTML = `<div class="alert alert-danger">Gagal memuat daftar dataset: ${escapeHtml(err.message)}</div>`;
    }
  }

  window.inspectDataset = async (id, scrollToCard = true) => {
    selectedId = id;
    renderListRows();
    const previewCard = document.getElementById('preview-card');
    const warnBox = document.getElementById('val-warnings');
    document.getElementById('preview-title').textContent = 'Memuat preview dataset...';
    document.getElementById('preview-meta').textContent = '';

    try {
      const [prev, val] = await Promise.all([
        JSTApi.get(`/api/datasets/${id}/preview?limit=15`),
        JSTApi.get(`/api/datasets/${id}/validate`),
      ]);

      const ds = prev.dataset;
      document.getElementById('preview-title').textContent = `Preview: ${ds.name}`;
      document.getElementById('preview-meta').textContent = `(Menampilkan ${prev.rows.length} dari ${ds.row_count} baris • ${ds.col_count} kolom)`;
      warnBox.innerHTML = val.warnings.length
        ? `<div class="alert alert-warning">${val.warnings.map(escapeHtml).join('<br>')}</div>`
        : `<div class="alert alert-success">Dataset bersih: tidak ada missing value atau duplikat.</div>`;

      const thead = document.getElementById('preview-thead');
      const tbody = document.getElementById('preview-tbody');
      thead.innerHTML = `<tr>${prev.columns.map((c) => `<th>${escapeHtml(c)}</th>`).join('')}</tr>`;
      tbody.innerHTML = prev.rows.length
        ? prev.rows
            .map((r) => `<tr>${prev.columns.map((c) => `<td>${escapeHtml(r[c] ?? '')}</td>`).join('')}</tr>`)
            .join('')
        : `<tr><td colspan="${Math.max(prev.columns.length, 1)}" style="text-align:center;color:#94a3b8;">Tidak ada baris data.</td></tr>`;

      const targetSelect = document.getElementById('target-col-select');
      targetSelect.innerHTML = prev.columns
        .map((c) => `<option value="${escapeHtml(c)}" ${c === ds.target_column ? 'selected' : ''}>${escapeHtml(c)}</option>`)
        .join('');
      document.getElementById('task-type-select').value = ds.task_type || 'classification';

      if (scrollToCard && previewCard) {
        previewCard.classList.remove('flash-highlight');
        void previewCard.offsetWidth;
        previewCard.classList.add('flash-highlight');
        previewCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        setTimeout(() => previewCard.classList.remove('flash-highlight'), 1200);
      }
    } catch (err) {
      document.getElementById('preview-title').textContent = 'Preview Gagal Dimuat';
      warnBox.innerHTML = `<div class="alert alert-danger">Gagal memuat preview: ${escapeHtml(err.message)}</div>`;
    }
  };

  window.deleteDataset = async (id) => {
    try {
      await JSTApi.del(`/api/datasets/${id}`);
      if (Number(selectedId) === Number(id)) selectedId = null;
      await refreshList();
    } catch (err) {
      alert(`Gagal menghapus dataset: ${err.message}`);
    }
  };

  document.getElementById('upload-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const fileInput = document.getElementById('dataset-file');
    const msgBox = document.getElementById('upload-msg');
    const btn = document.getElementById('upload-btn');
    if (!fileInput.files.length) {
      msgBox.innerHTML = '<div class="alert alert-warning">Pilih file CSV / TXT / XLSX terlebih dahulu.</div>';
      return;
    }
    const fd = new FormData();
    fd.append('file', fileInput.files[0]);
    const nameVal = document.getElementById('dataset-name').value.trim();
    if (nameVal) fd.append('name', nameVal);

    btn.disabled = true;
    btn.textContent = 'Mengunggah...';
    msgBox.innerHTML = '';
    try {
      const res = await JSTApi.post('/api/datasets/upload', fd);
      selectedId = res.dataset.id;
      e.target.reset();
      msgBox.innerHTML = `<div class="alert alert-success">Dataset <strong>${escapeHtml(res.dataset.name)}</strong> berhasil diunggah (${res.dataset.row_count} baris).</div>`;
      await refreshList();
      await window.inspectDataset(selectedId, true);
    } catch (err) {
      msgBox.innerHTML = `<div class="alert alert-danger">${escapeHtml(err.message)}</div>`;
    } finally {
      btn.disabled = false;
      btn.textContent = 'Unggah & Analisis Dataset';
    }
  });

  document.getElementById('save-col-btn')?.addEventListener('click', async () => {
    if (!selectedId) return;
    const btn = document.getElementById('save-col-btn');
    const target_column = document.getElementById('target-col-select').value;
    const task_type = document.getElementById('task-type-select').value;
    btn.disabled = true;
    try {
      await JSTApi.patch(`/api/datasets/${selectedId}/columns`, { target_column, task_type });
      await refreshList();
      await window.inspectDataset(selectedId, false);
    } catch (err) {
      document.getElementById('val-warnings').innerHTML = `<div class="alert alert-danger">${escapeHtml(err.message)}</div>`;
    } finally {
      btn.disabled = false;
    }
  });

  function escapeHtml(val) {
    return String(val ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  await refreshList();
});
