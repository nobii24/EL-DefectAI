// ── shared.js — included in every app page ──────────────────────────

// Sidebar toggle
function toggleSidebar() {
  const s = document.getElementById('sidebar');
  const m = document.getElementById('mainContent');
  const b = document.getElementById('sidebarOpenBtn');
  if (s.classList.contains('hidden')) {
    s.classList.remove('hidden'); m.classList.remove('full'); b.style.display = 'none';
  } else {
    s.classList.add('hidden'); m.classList.add('full'); b.style.display = 'block';
  }
}

// API Key handler
async function handleApiKey(e) {
  if (e) e.preventDefault();
  try {
    const r = await fetch('/api/generate-key', { method: 'POST' });
    const d = await r.json();
    if (d.success) {
      const modal = document.createElement('div');
      modal.style.cssText = 'position:fixed;inset:0;z-index:9999;background:rgba(0,0,0,.85);display:flex;align-items:center;justify-content:center;backdrop-filter:blur(4px)';
      modal.innerHTML = `
        <div style="background:#0f172a;border:1px solid #334155;border-radius:16px;padding:2rem;max-width:480px;width:90%;box-shadow:0 20px 60px rgba(0,0,0,.5)">
          <div style="font-size:1rem;font-weight:700;color:#e2e8f0;margin-bottom:.5rem">🔑 API Key Generated</div>
          <div style="font-size:.78rem;color:#64748b;margin-bottom:1rem">Copy this key — it will NOT be shown again.</div>
          <div style="background:#1e293b;border:1px solid #334155;border-radius:8px;padding:.8rem;font-family:'JetBrains Mono',monospace;font-size:.78rem;color:#38bdf8;word-break:break-all;margin-bottom:1rem">${d.api_key}</div>
          <div style="display:flex;gap:.7rem">
            <button onclick="navigator.clipboard.writeText('${d.api_key}').then(()=>showToast('Key copied!','success'))" style="flex:1;padding:.6rem;background:linear-gradient(135deg,#0ea5e9,#6366f1);color:#fff;border:none;border-radius:8px;font-weight:600;cursor:pointer">📋 Copy Key</button>
            <button onclick="this.closest('[style*=fixed]').remove()" style="padding:.6rem 1rem;background:rgba(51,65,85,.5);border:1px solid #334155;border-radius:8px;color:#94a3b8;cursor:pointer">Close</button>
          </div>
        </div>`;
      document.body.appendChild(modal);
      modal.addEventListener('click', e => { if (e.target === modal) modal.remove(); });
    }
  } catch (err) { showToast('Failed to generate key', 'error'); }
}

// Toast notification
function showToast(msg, type = 'info', duration = 4000) {
  const colors = { success: '#34d399', error: '#f87171', warning: '#facc15', info: '#38bdf8' };
  const icons  = { success: '✓', error: '✕', warning: '⚠', info: 'ℹ' };
  let container = document.getElementById('toast-container');
  if (!container) {
    container = document.createElement('div');
    container.id = 'toast-container';
    container.style.cssText = 'position:fixed;bottom:1.5rem;right:1.5rem;z-index:9999;display:flex;flex-direction:column;gap:.5rem;pointer-events:none';
    document.body.appendChild(container);
  }
  const toast = document.createElement('div');
  const c = colors[type] || colors.info;
  toast.style.cssText = `background:rgba(10,18,35,.96);border:1px solid ${c}33;border-left:3px solid ${c};border-radius:10px;padding:.65rem 1rem;font-family:'JetBrains Mono',monospace;font-size:.75rem;color:#e2e8f0;box-shadow:0 8px 28px rgba(0,0,0,.4);max-width:320px;pointer-events:auto;animation:toastIn .3s ease both;display:flex;align-items:flex-start;gap:.5rem`;
  toast.innerHTML = `<span style="color:${c};flex-shrink:0;font-weight:700">${icons[type]}</span><span style="flex:1;line-height:1.4">${msg}</span><span style="cursor:pointer;color:#475569;margin-left:.3rem" onclick="this.parentNode.remove()">✕</span>`;
  container.appendChild(toast);
  setTimeout(() => { toast.style.animation = 'toastOut .3s ease both'; setTimeout(() => toast.remove(), 300); }, duration);
  if (!document.getElementById('toast-style')) {
    const s = document.createElement('style');
    s.id = 'toast-style';
    s.textContent = '@keyframes toastIn{from{opacity:0;transform:translateX(20px)}to{opacity:1;transform:none}}@keyframes toastOut{to{opacity:0;transform:translateX(20px)}}';
    document.head.appendChild(s);
  }
}

// ── Real-time notifications (BOTH admin and engineer receive popups) ──
// Admin sees when ENGINEERS analyze
// Engineers see when OTHER users (admin or other engineers) analyze
let _notifIdx = 0;
let _isAdmin = false; // set per-page

function initNotifications(isAdmin) {
  _isAdmin = isAdmin;
  _notifIdx = parseInt(localStorage.getItem('notif_idx') || '-1', 10);
  const cnt = document.getElementById('notifCount');
  const unread = parseInt(localStorage.getItem('notif_unread') || '0', 10);
  if (cnt && unread > 0) {
    cnt.style.display = 'flex';
    cnt.textContent = unread;
  }
  pollNotifications();
  setInterval(pollNotifications, 15000);
}

async function pollNotifications() {
  try {
    const r = await fetch('/api/notifications?since=' + _notifIdx);
    const d = await r.json();
    if (!d.success) return;
    if (d.notifications.length) {
      _notifIdx = d.next_index;
      localStorage.setItem('notif_idx', String(_notifIdx));
      const cnt = document.getElementById('notifCount');
      if (cnt) {
        const nextUnread = parseInt(localStorage.getItem('notif_unread') || '0', 10) + d.notifications.length;
        localStorage.setItem('notif_unread', String(nextUnread));
        cnt.style.display = 'flex';
        cnt.textContent = nextUnread;
      }
      const list = document.getElementById('notifList');
      d.notifications.forEach(n => {
        if (list) {
          const div = document.createElement('div');
          div.style.cssText = 'padding:.3rem 0;border-bottom:1px solid #1e293b;font-size:.76rem';
          div.innerHTML = `<span style="color:#38bdf8">${n.username}</span> → <b>${n.image_name}</b> <span style="color:${n.prediction==='Defect'?'#f87171':'#34d399'}">${n.prediction}</span> <span style="color:#475569;font-size:.68rem">${n.timestamp}</span>`;
          list.prepend(div);
        }
      });
    }
    // Update user badge count (admin only)
    if (_isAdmin) {
      const ub = document.getElementById('userBadge');
      if (ub) {
        fetch('/api/users').then(r => r.json()).then(d => {
          if (d.success && d.users.length > 0) {
            ub.textContent = d.users.length;
            ub.style.cssText = 'display:inline-block;background:rgba(56,189,248,.18);color:#38bdf8;font-family:JetBrains Mono,monospace;font-size:.56rem;padding:.06rem .35rem;border-radius:4px;margin-left:auto;font-weight:700';
          }
        }).catch(() => {});
      }
    }
  } catch (e) { /* silent */ }
}

// Toggle notification panel
function toggleNotifPanel() {
  const p = document.getElementById('notifPanel');
  if (!p) return;
  p.style.display = p.style.display === 'block' ? 'none' : 'block';
  const cnt = document.getElementById('notifCount');
  if (cnt) { cnt.textContent = '0'; cnt.style.display = 'none'; }
  localStorage.setItem('notif_unread', '0');
}
document.addEventListener('click', e => {
  if (!e.target.closest('.notif-wrap')) {
    const p = document.getElementById('notifPanel');
    if (p) p.style.display = 'none';
  }
});
