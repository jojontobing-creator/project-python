/* API client and shared layout loader for JST Laboratory */
const JSTApi = {
  getToken() {
    return localStorage.getItem('jst_token') || '';
  },

  setAuth(token, user) {
    if (token) localStorage.setItem('jst_token', token);
    if (user) localStorage.setItem('jst_user', JSON.stringify(user));
  },

  clearAuth() {
    localStorage.removeItem('jst_token');
    localStorage.removeItem('jst_user');
  },

  async request(url, options = {}) {
    const headers = new Headers(options.headers || {});
    const token = this.getToken();
    if (token) headers.set('Authorization', `Bearer ${token}`);
    if (!(options.body instanceof FormData) && !headers.has('Content-Type') && options.body) {
      headers.set('Content-Type', 'application/json');
    }
    const resp = await fetch(url, { ...options, headers });
    const rawText = await resp.text();
    let data = {};
    if (rawText) {
      try {
        data = JSON.parse(rawText);
      } catch (e) {
        throw new Error(`Respon server tidak valid: ${e.message}`);
      }
    }
    if (!resp.ok) {
      throw new Error(data.detail || `Permintaan gagal (${resp.status})`);
    }
    return data;
  },

  get(url) {
    return this.request(url, { method: 'GET' });
  },

  post(url, body) {
    return this.request(url, {
      method: 'POST',
      body: body instanceof FormData ? body : JSON.stringify(body),
    });
  },

  patch(url, body) {
    return this.request(url, {
      method: 'PATCH',
      body: JSON.stringify(body),
    });
  },

  del(url) {
    return this.request(url, { method: 'DELETE' });
  },

  async initLayout(activePage, breadcrumbHtml = '<strong>Dashboard</strong>') {
    const sidebarHost = document.getElementById('sidebar-host');
    const navbarHost = document.getElementById('navbar-host');
    if (sidebarHost) {
      const sHtml = await fetch('/components/sidebar.html').then((r) => r.text());
      sidebarHost.innerHTML = sHtml + '<div class="sidebar-backdrop" id="sidebar-backdrop"></div>';
      const activeEl = sidebarHost.querySelector(`.nav-item[data-page="${activePage}"]`);
      if (activeEl) activeEl.classList.add('active');
      if (localStorage.getItem('jst_sidebar_collapsed') === '1' && window.innerWidth > 960) {
        document.body.classList.add('sidebar-collapsed');
      }
      document.getElementById('sidebar-backdrop')?.addEventListener('click', () => {
        document.getElementById('app-sidebar')?.classList.remove('open');
        document.getElementById('sidebar-backdrop')?.classList.remove('open');
      });
    }
    if (navbarHost) {
      const nHtml = await fetch('/components/navbar.html').then((r) => r.text());
      navbarHost.innerHTML = nHtml;
      const bc = document.getElementById('topbar-breadcrumb');
      if (bc) bc.innerHTML = breadcrumbHtml;

      const toggle = document.getElementById('sidebar-toggle');
      if (toggle) {
        toggle.addEventListener('click', () => {
          if (window.innerWidth <= 960) {
            document.getElementById('app-sidebar')?.classList.toggle('open');
            document.getElementById('sidebar-backdrop')?.classList.toggle('open');
          } else {
            document.body.classList.toggle('sidebar-collapsed');
            localStorage.setItem('jst_sidebar_collapsed', document.body.classList.contains('sidebar-collapsed') ? '1' : '0');
          }
        });
      }

      const notifBtn = document.getElementById('notif-btn');
      const notifDd = document.getElementById('notif-dropdown');
      const userPill = document.getElementById('user-pill');
      const userDd = document.getElementById('user-dropdown');

      notifBtn?.addEventListener('click', async (e) => {
        e.stopPropagation();
        userDd?.classList.remove('open');
        notifDd?.classList.toggle('open');
        if (notifDd?.classList.contains('open')) {
          try {
            const sys = await this.get('/api/admin/system');
            const logs = (sys.logs || []).slice(0, 6);
            document.getElementById('notif-list').innerHTML = logs.length
              ? logs.map((l) => `<div style="padding:5px 0;border-bottom:1px dashed #f1f5f9;"><strong>[${l.module}]</strong> ${l.message}</div>`).join('')
              : 'Belum ada aktivitas.';
          } catch (_) {
            document.getElementById('notif-list').textContent = 'Gagal memuat aktivitas.';
          }
        }
      });

      userPill?.addEventListener('click', (e) => {
        e.stopPropagation();
        notifDd?.classList.remove('open');
        userDd?.classList.toggle('open');
      });

      document.addEventListener('click', () => {
        notifDd?.classList.remove('open');
        userDd?.classList.remove('open');
      });

      document.getElementById('logout-btn')?.addEventListener('click', () => {
        this.clearAuth();
        window.location.href = '/pages/login.html';
      });

      try {
        const prof = await this.get('/api/auth/profile');
        if (prof.user) {
          document.getElementById('user-initials').textContent = prof.user.initials || 'AD';
          document.getElementById('user-fullname').textContent = prof.user.full_name || 'Administrator';
          document.getElementById('user-role-label').textContent = `${prof.user.full_name} (${prof.user.role})`;
          if (prof.authenticated) {
            document.getElementById('logout-btn').style.display = 'flex';
          }
        }
      } catch (_) {}
    }
  },

  fmtDate(iso) {
    if (!iso) return '-';
    const d = new Date(iso.replace(' ', 'T') + (iso.includes('Z') ? '' : 'Z'));
    if (isNaN(d.getTime())) return iso.slice(0, 10);
    return d.toLocaleDateString('id-ID', { day: '2-digit', month: '2-digit', year: 'numeric' });
  },

  getQueryParam(key) {
    return new URLSearchParams(window.location.search).get(key);
  },
};

window.JSTApi = JSTApi;
