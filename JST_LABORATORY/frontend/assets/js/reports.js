/* Reports & Research Checklist Controller */
document.addEventListener('DOMContentLoaded', async () => {
  await JSTApi.initLayout('reports', '<a href="/pages/dashboard.html">Home</a> / <strong>Laporan</strong>');

  const data = await JSTApi.get('/api/experiments?limit=50');
  const exps = data.experiments || [];
  const tbody = document.getElementById('reports-tbody');
  if (!tbody) return;

  tbody.innerHTML = exps
    .map(
      (e) => `
    <tr>
      <td>#${e.id}</td>
      <td><strong>${e.name}</strong></td>
      <td>${e.method_name}</td>
      <td>${e.dataset_name}</td>
      <td>${e.architecture}</td>
      <td>${e.accuracy !== null ? e.accuracy + '%' : '-'}</td>
      <td>
        <div class="action-group">
          <a class="btn btn-primary btn-sm" href="/api/reports/${e.id}/pdf" target="_blank">Unduh PDF</a>
          <a class="btn btn-success btn-sm" href="/api/reports/${e.id}/excel" target="_blank">Unduh Excel</a>
        </div>
      </td>
    </tr>`
    )
    .join('');
});
