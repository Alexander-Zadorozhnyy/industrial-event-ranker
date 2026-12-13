// Общие утилиты интерфейса.
const IER = (() => {
  const PRIORITIES = ["P1", "P2", "P3", "P4"];

  async function api(path, options = {}) {
    const response = await fetch(path, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    if (!response.ok) {
      let detail = `${response.status} ${response.statusText}`;
      try {
        const body = await response.json();
        detail = body.detail ? JSON.stringify(body.detail) : JSON.stringify(body);
      } catch (_) { /* ignore */ }
      throw new Error(detail);
    }
    return response.json();
  }

  function escapeHtml(value) {
    if (value === null || value === undefined) return "—";
    return String(value)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#039;");
  }

  function fmt(value, digits = 2) {
    if (value === null || value === undefined || Number.isNaN(value)) return "—";
    if (typeof value === "number") {
      if (Number.isInteger(value)) return value.toLocaleString("ru-RU");
      return value.toLocaleString("ru-RU", { minimumFractionDigits: digits, maximumFractionDigits: digits });
    }
    return String(value);
  }

  function pct(value, digits = 1) {
    if (value === null || value === undefined || Number.isNaN(value)) return "—";
    return `${(Number(value) * 100).toFixed(digits)}%`;
  }

  function priorityBadge(priority) {
    const p = PRIORITIES.includes(priority) ? priority : "P4";
    return `<span class="badge badge-${p.toLowerCase()}">${escapeHtml(p)}</span>`;
  }

  function priorityClass(priority) {
    return PRIORITIES.includes(priority) ? priority.toLowerCase() : "p4";
  }

  function confidenceBar(value) {
    const width = Math.max(2, Math.min(100, Math.round((Number(value) || 0) * 100)));
    return `<div class="conf-bar"><span style="width:${width}%"></span></div>`;
  }

  function fmtDate(value) {
    if (!value) return "—";
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return escapeHtml(value);
    return date.toLocaleString("ru-RU", { dateStyle: "short", timeStyle: "medium" });
  }

  function shortId(value) {
    return value === null || value === undefined ? "—" : String(value);
  }

  let toastTimer = null;
  function toast(message, isError = false) {
    const el = document.getElementById("toast");
    if (!el) return;
    el.textContent = message;
    el.className = `toast${isError ? " error" : ""}`;
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), 4200);
  }

  async function checkStatus() {
    const el = document.getElementById("service-status");
    try {
      const data = await api("/api/health");
      if (el) el.textContent = data.model_loaded ? "сервис готов" : "модель загружается";
    } catch (_) {
      if (el) el.textContent = "сервис недоступен";
    }
  }

  function metricCard(label, value, hint = "", variant = "") {
    return `<div class="metric-card ${variant}">
      <div class="label">${escapeHtml(label)}</div>
      <div class="value">${value}</div>
      ${hint ? `<div class="hint">${hint}</div>` : ""}
    </div>`;
  }

  function table(headers, rows, { bestIndex = -1, rowClasses = [] } = {}) {
    const head = headers.map((h) => `<th>${escapeHtml(h)}</th>`).join("");
    const body = rows
      .map((row, idx) => {
        const cls = [bestIndex === idx ? "best" : "", rowClasses[idx] || ""].filter(Boolean).join(" ");
        const cells = row
          .map((cell) => `<td>${cell}</td>`)
          .join("");
        return `<tr class="${cls}">${cells}</tr>`;
      })
      .join("");
    return `<thead><tr>${head}</tr></thead><tbody>${body}</tbody>`;
  }

  document.addEventListener("DOMContentLoaded", checkStatus);
  setInterval(checkStatus, 30000);

  return { api, escapeHtml, fmt, pct, priorityBadge, priorityClass, confidenceBar, fmtDate, shortId, toast, metricCard, table, PRIORITIES };
})();
