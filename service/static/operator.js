const Operator = (() => {
  const state = {
    queueId: null,
    payload: null,
    items: new Map(),
    lastRequestMs: null,
    modalItem: null,
    modalAction: null,
  };

  const el = (id) => document.getElementById(id);

  function itemKey(item) {
    const incident = item.incident || {};
    return `${incident.incident_id || "?"}|${incident.snapshot_id || "?"}`;
  }

  async function init() {
    await loadQueues();
    const params = new URLSearchParams(window.location.search);
    const target = params.get("queue") || window.DEMO_QUEUE;
    if (target) {
      el("queue-select").value = target;
      await loadQueue(target);
    }
    await loadRecentDecisions();
    bindEvents();
    setInterval(loadRecentDecisions, 15000);
  }

  async function loadQueues() {
    try {
      const data = await IER.api("/api/queues?limit=300");
      const select = el("queue-select");
      select.innerHTML = "";
      data.queues.forEach((queue) => {
        const option = document.createElement("option");
        option.value = queue.queue_group_id;
        const refresh = queue.queue_refresh_time ? String(queue.queue_refresh_time).replace("T", " ").slice(0, 19) : "";
        option.textContent = `${queue.queue_id || "?"} · ${refresh} · ${queue.n_incidents} инц. · P1 ${queue.n_p1}`;
        if (queue.queue_group_id === (window.DEMO_QUEUE || data.demo_queue_group_id)) option.selected = true;
        select.appendChild(option);
      });
    } catch (error) {
      IER.toast(`Не удалось загрузить список очередей: ${error.message}`, true);
    }
  }

  async function loadQueue(queueId) {
    state.queueId = queueId;
    el("ranked-empty").classList.remove("hidden");
    el("ranked-empty").textContent = "Расчёт рекомендаций…";
    el("ranked-table").classList.add("hidden");
    try {
      const data = await IER.api(`/api/queue/${encodeURIComponent(queueId)}?with_explanations=true`);
      state.payload = data;
      state.lastRequestMs = data.timings?.request_total_ms ?? null;
      state.items.clear();
      [...data.ranked, ...data.manual_review].forEach((item) => state.items.set(itemKey(item), item));
      renderSummary(data);
      renderLatency(data.timings);
      renderRanked(data.ranked);
      renderManual(data.manual_review);
      el("ranked-empty").classList.add("hidden");
      el("ranked-table").classList.remove("hidden");
    } catch (error) {
      el("ranked-empty").classList.remove("hidden");
      el("ranked-empty").textContent = `Ошибка загрузки очереди: ${error.message}`;
      IER.toast(`Ошибка загрузки очереди: ${error.message}`, true);
    }
  }

  function renderSummary(data) {
    const strip = el("queue-summary");
    const counts = data.counts || {};
    const summary = data.queue?.summary || {};
    strip.innerHTML = `
      <span class="chip"><b>${IER.escapeHtml(data.queue?.queue_id || "—")}</b> · ${IER.escapeHtml(data.queue?.display_name || "")}</span>
      <span class="chip">инцидентов: <b>${IER.fmt(counts.total)}</b></span>
      <span class="chip">в очереди ML: <b>${IER.fmt(counts.ranked)}</b></span>
      <span class="chip">P1: <b>${IER.fmt(counts.p1)}</b></span>
      <span class="chip">на ручной разбор: <b>${IER.fmt(counts.manual_review)}</b></span>
      <span class="chip">модель: <b>${IER.escapeHtml(data.model_version || "")}</b></span>
      <span class="chip">экспертных меток: <b>${IER.fmt(summary.n_expert_labeled)}</b> / ${IER.fmt(summary.n_incidents)}</span>
    `;
    strip.classList.remove("hidden");
  }

  function renderLatency(timings) {
    if (!timings) return;
    const panel = el("latency-panel");
    const grid = el("latency-grid");
    const total = timings.request_total_ms;
    const cards = [
      IER.metricCard("Батч целиком", `${IER.fmt(total, 1)} мс`, "чтение + признаки + модели", "accent"),
      IER.metricCard("Feature engineering", `${IER.fmt(timings.feature_ms, 1)} мс`, "as-of признаки"),
      IER.metricCard("ML-ансамбль", `${IER.fmt(timings.model_ms, 1)} мс`, "LightGBM + CatBoost", "accent"),
      IER.metricCard("Правила", `${IER.fmt(timings.rules_ms, 1)} мс`, "проектный baseline"),
      IER.metricCard("SHAP-объяснения", `${IER.fmt(timings.explain_ms, 1)} мс`, "top-3 признака"),
      IER.metricCard("На инцидент", `${IER.fmt(timings.per_row_ms, 2)} мс`, "среднее по батчу"),
    ].join("");
    grid.innerHTML = cards;
    const badge = el("sla-badge");
    const ok = Number(total) <= 5000;
    badge.className = `badge ${ok ? "badge-ok" : "badge-bad"}`;
    badge.textContent = ok ? `SLA выполнен · ${IER.fmt(total, 1)} мс ≤ 5000 мс` : `SLA нарушен · ${IER.fmt(total, 1)} мс`;
    panel.classList.remove("hidden");
  }

  function explanationLine(prediction) {
    const first = (prediction.explanations || [])[0];
    if (!first) return "";
    const sign = first.contribution >= 0 ? "+" : "";
    return `${first.display} <span class="score">${sign}${IER.fmt(first.contribution, 3)}</span>`;
  }

  function actionButtons(item, size = "btn-sm") {
    const key = IER.escapeHtml(itemKey(item));
    return `
      <button class="btn ${size} btn-primary" data-action="accept" data-key="${key}">Принять</button>
      <button class="btn ${size}" data-action="override" data-key="${key}">Изменить</button>
      <button class="btn ${size} btn-warn" data-action="manual" data-key="${key}">На разбор</button>
    `;
  }

  function renderRanked(items) {
    const body = el("ranked-body");
    if (!items.length) {
      body.innerHTML = `<tr><td colspan="7"><div class="empty">В этой очереди нет событий с уверенной рекомендацией.</div></td></tr>`;
      return;
    }
    body.innerHTML = items
      .map((item) => {
        const incident = item.incident || {};
        const prediction = item.prediction;
        const key = IER.escapeHtml(itemKey(item));
        const conflict = prediction.rules?.conflict
          ? `<div class="conflict-flag">конфликт с safety-правилом</div>`
          : "";
        return `
          <tr class="main-row" data-row-key="${key}">
            <td><b>${IER.fmt(item.rank)}</b></td>
            <td>
              <div class="incident-id">${IER.escapeHtml(incident.incident_id)}</div>
              <div class="incident-sub">${IER.escapeHtml(incident.snapshot_id)} · ${IER.fmtDate(incident.snapshot_time)}</div>
            </td>
            <td class="cell-event">
              <div>${IER.escapeHtml(incident.event_type)}</div>
              <div class="zone">${IER.escapeHtml(incident.zone_type)} · ${IER.escapeHtml(incident.object_type)} · ${IER.fmt(incident.speed_mps, 1)} м/с</div>
            </td>
            <td>
              ${IER.priorityBadge(prediction.priority)}
              <div class="conf-text">${IER.pct(prediction.confidence)}</div>
              ${IER.confidenceBar(prediction.confidence)}
            </td>
            <td>
              <div>${explanationLine(prediction)}</div>
              <div class="score">P1-score: ${IER.fmt(prediction.p1_score, 3)}</div>
            </td>
            <td class="rules-cell">
              ${IER.priorityBadge(prediction.rules?.priority)}
              <div class="score">score: ${IER.fmt(prediction.rules?.score, 2)}</div>
              ${conflict}
            </td>
            <td><div class="row-actions">${actionButtons(item)}</div></td>
          </tr>
          ${detailRow(item, key)}
        `;
      })
      .join("");
    body.querySelectorAll(".main-row").forEach((row) => {
      row.addEventListener("click", (event) => {
        if (event.target.closest("button")) return;
        const detail = row.nextElementSibling;
        if (detail) detail.classList.toggle("hidden");
      });
    });
  }

  function detailRow(item, key) {
    const prediction = item.prediction;
    const incident = item.incident || {};
    const probabilities = prediction.probabilities || {};
    const probs = IER.PRIORITIES.map((priority) => {
      const value = Number(probabilities[priority] || 0);
      const color = { P1: "#dc2626", P2: "#ea8a0b", P3: "#2563eb", P4: "#94a3b8" }[priority];
      return `<div class="prob-row">
        <b>${priority}</b>
        <div class="prob-track"><span style="width:${Math.round(value * 100)}%;background:${color}"></span></div>
        <span class="num">${IER.pct(value, 1)}</span>
      </div>`;
    }).join("");

    const shapItems = (prediction.explanations || [])
      .map((exp) => {
        const sign = exp.contribution >= 0 ? "+" : "";
        return `<li><span>${IER.escapeHtml(exp.display)}</span><span class="num ${exp.direction === "increase" ? "up" : "down"}">${sign}${IER.fmt(exp.contribution, 3)}</span></li>`;
      })
      .join("") || `<li class="muted">нет данных</li>`;

    const ruleItems = (prediction.rules?.explanations || [])
      .map((rule) => `<li><span>${IER.escapeHtml(rule.rule)}</span><span class="num">+${IER.fmt(rule.contribution, 2)}</span></li>`)
      .join("") || `<li class="muted">правила не сработали</li>`;

    return `
      <tr class="detail-row hidden" data-detail-key="${key}">
        <td colspan="7">
          <div class="detail-grid">
            <div class="detail-block">
              <h4>Вероятности ML</h4>
              ${probs}
              <h4 style="margin-top:14px">Вклад правил</h4>
              <ul class="detail-list">${ruleItems}</ul>
            </div>
            <div class="detail-block">
              <h4>SHAP: top-3 признака</h4>
              <ul class="detail-list">${shapItems}</ul>
              <div class="reference-labels">
                ${incident.expert_priority_norm ? `Экспертная метка: <b>${IER.escapeHtml(incident.expert_priority_norm)}</b> · ` : ""}
                ${incident.historical_priority_norm ? `Историческая метка: <b>${IER.escapeHtml(incident.historical_priority_norm)}</b>` : ""}
              </div>
            </div>
            <div class="detail-block">
              <h4>Контекст снимка</h4>
              <dl class="kv">
                <dt>Объект</dt><dd>${IER.escapeHtml(incident.object_type)}</dd>
                <dt>Зона</dt><dd>${IER.escapeHtml(incident.zone_type)} / ${IER.escapeHtml(incident.zone_hazard_level)}</dd>
                <dt>Доступ</dt><dd>${IER.escapeHtml(incident.access_mode)}</dd>
                <dt>Скорость</dt><dd>${IER.fmt(incident.speed_mps, 2)} м/с</dd>
                <dt>До границы зоны</dt><dd>${IER.fmt(incident.distance_to_zone_border, 2)} м</dd>
                <dt>Ближайший объект</dt><dd>${IER.escapeHtml(incident.nearest_object_type)} · ${IER.fmt(incident.nearest_object_distance, 2)} м</dd>
                <dt>Изменение траектории</dt><dd>${IER.fmt(incident.trajectory_change, 3)}</dd>
                <dt>Координаты</dt><dd>${IER.fmt(incident.x, 2)}, ${IER.fmt(incident.y, 2)}</dd>
              </dl>
            </div>
          </div>
        </td>
      </tr>`;
  }

  function renderManual(items) {
    const list = el("manual-list");
    el("manual-count").textContent = items.length;
    if (!items.length) {
      list.innerHTML = `<div class="empty">Все события получили уверенную рекомендацию.</div>`;
      return;
    }
    list.innerHTML = items
      .map((item) => {
        const incident = item.incident || {};
        const prediction = item.prediction;
        const reasons = (prediction.fallback_reasons || [])
          .map((reason) => `<li>${IER.escapeHtml(reason)}</li>`)
          .join("");
        return `
          <div class="manual-card">
            <div class="manual-head">
              <div>
                <div class="incident-id">${IER.escapeHtml(incident.incident_id)}</div>
                <div class="incident-sub">${IER.escapeHtml(incident.event_type)} · ${IER.escapeHtml(incident.zone_type)}</div>
              </div>
              <div>${IER.priorityBadge(prediction.priority)}</div>
            </div>
            <ul>${reasons || "<li>причина не указана</li>"}</ul>
            <div class="score">confidence: ${IER.pct(prediction.confidence)} · rules: ${IER.escapeHtml(prediction.rules?.priority)} · P1-score: ${IER.fmt(prediction.p1_score, 3)}</div>
            <div class="manual-actions">${actionButtons(item)}</div>
          </div>`;
      })
      .join("");
  }

  async function loadRecentDecisions() {
    try {
      const data = await IER.api("/api/decisions?limit=8");
      const list = el("recent-decisions");
      if (!data.decisions.length) {
        list.innerHTML = `<div class="empty">Решений пока нет.</div>`;
        return;
      }
      list.innerHTML = data.decisions
        .map((decision) => {
          const actionLabel = { accept: "принято", override: "изменено", manual_review: "на разбор" }[decision.action] || decision.action;
          return `<div class="decision-item">
            <div class="decision-head">
              <b>${IER.escapeHtml(decision.incident_id)}</b>
              <span>${IER.priorityBadge(decision.final_priority || decision.model_priority)}</span>
            </div>
            <div class="decision-reason">${IER.escapeHtml(actionLabel)} · ${IER.escapeHtml(decision.reason || "без причины")} · ${IER.fmtDate(decision.logged_at)}</div>
          </div>`;
        })
        .join("");
    } catch (_) {
      /* журнал не должен ломать интерфейс */
    }
  }

  function bindEvents() {
    el("queue-select").addEventListener("change", (event) => loadQueue(event.target.value));
    el("refresh-queue").addEventListener("click", () => loadQueue(el("queue-select").value));
    el("ranked-body").addEventListener("click", (event) => {
      const button = event.target.closest("button[data-action]");
      if (!button) return;
      event.stopPropagation();
      const item = state.items.get(button.dataset.key);
      if (!item) return;
      openDecision(item, button.dataset.action);
    });
    el("manual-list").addEventListener("click", (event) => {
      const button = event.target.closest("button[data-action]");
      if (!button) return;
      const item = state.items.get(button.dataset.key);
      if (!item) return;
      openDecision(item, button.dataset.action);
    });
    el("modal-close").addEventListener("click", closeModal);
    el("modal-cancel").addEventListener("click", closeModal);
    el("decision-modal").addEventListener("click", (event) => {
      if (event.target === el("decision-modal")) closeModal();
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") closeModal();
    });
    el("decision-form").addEventListener("submit", submitDecision);
    el("reason-code").addEventListener("change", updateReasonHint);
  }

  function openDecision(item, action) {
    state.modalItem = item;
    state.modalAction = action;
    const incident = item.incident || {};
    const prediction = item.prediction;
    const form = el("decision-form");
    form.reset();
    form.elements.action.value = action === "manual" ? "manual_review" : action;
    form.elements.incident_id.value = incident.incident_id || "";
    form.elements.snapshot_id.value = incident.snapshot_id || "";
    form.elements.queue_group_id.value = state.queueId || "";
    form.elements.model_priority.value = prediction.priority;
    form.elements.model_confidence.value = prediction.confidence ?? "";
    form.elements.model_p1_score.value = prediction.p1_score ?? "";
    form.elements.rules_priority.value = prediction.rules?.priority || "";
    form.elements.rules_score.value = prediction.rules?.score ?? "";
    form.elements.latency_ms.value = state.lastRequestMs ?? "";
    form.elements.request_id.value = crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}`;
    form.elements.final_priority.value = prediction.priority;

    const priorityRow = el("priority-row");
    const title = el("modal-title");
    if (action === "accept") {
      priorityRow.classList.add("hidden");
      title.textContent = `Принять рекомендацию ${prediction.priority}`;
      form.elements.reason_code.value = "Согласен с рекомендацией модели";
    } else if (action === "manual") {
      priorityRow.classList.add("hidden");
      title.textContent = "Отправить на ручной разбор";
      form.elements.reason_code.value = "Недостаточно данных";
      form.elements.final_priority.value = prediction.priority;
    } else {
      priorityRow.classList.remove("hidden");
      title.textContent = "Изменить приоритет";
      form.elements.reason_code.value = "Неверная оценка срочности";
    }

    const reasons = (prediction.fallback_reasons || []).map((reason) => `• ${reason}`).join("<br>");
    el("modal-context").innerHTML = `
      <b>${IER.escapeHtml(incident.incident_id)}</b> · ${IER.escapeHtml(incident.event_type)} · ${IER.escapeHtml(incident.zone_type)}<br>
      ML: ${prediction.priority} (${IER.pct(prediction.confidence)}) · правила: ${IER.escapeHtml(prediction.rules?.priority)} (score ${IER.fmt(prediction.rules?.score, 2)})
      ${reasons ? `<br><span class="muted">${reasons}</span>` : ""}
    `;
    updateReasonHint();
    el("decision-modal").classList.remove("hidden");
  }

  function updateReasonHint() {
    const value = el("reason-code").value;
    const comment = el("decision-form").elements.comment;
    if (value === "Другое") {
      comment.required = true;
      comment.placeholder = "Опишите причину — обязательное поле";
    } else {
      comment.required = false;
      comment.placeholder = "Свободный комментарий";
    }
  }

  function closeModal() {
    el("decision-modal").classList.add("hidden");
    state.modalItem = null;
    state.modalAction = null;
  }

  async function submitDecision(event) {
    event.preventDefault();
    const form = event.target;
    const reasonCode = form.elements.reason_code.value;
    const comment = form.elements.comment.value.trim();
    if (reasonCode === "Другое" && !comment) {
      IER.toast("Для причины «Другое» нужен комментарий", true);
      return;
    }
    const item = state.modalItem;
    const prediction = item.prediction;
    const action = form.elements.action.value;
    const payload = {
      action,
      incident_id: form.elements.incident_id.value,
      snapshot_id: form.elements.snapshot_id.value || null,
      queue_group_id: form.elements.queue_group_id.value || null,
      model_priority: prediction.priority,
      model_confidence: prediction.confidence,
      model_p1_score: prediction.p1_score,
      rules_priority: prediction.rules?.priority || null,
      rules_score: prediction.rules?.score ?? null,
      latency_ms: state.lastRequestMs,
      request_id: form.elements.request_id.value,
      model_version: state.payload?.model_version || null,
      reason: reasonCode === "Другое" ? comment : reasonCode,
      comment: comment || null,
    };
    if (action === "accept") {
      payload.final_priority = prediction.priority;
    } else if (action === "override") {
      payload.final_priority = form.elements.final_priority.value;
    } else {
      payload.final_priority = null;
    }
    try {
      await IER.api("/api/decisions", { method: "POST", body: JSON.stringify(payload) });
      IER.toast("Решение сохранено в журнал");
      closeModal();
      await loadRecentDecisions();
      markLogged(item);
    } catch (error) {
      IER.toast(`Не удалось сохранить решение: ${error.message}`, true);
    }
  }

  function markLogged(item) {
    const key = IER.escapeHtml(itemKey(item));
    document
      .querySelectorAll(`[data-key="${key}"]`)
      .forEach((button) => {
        if (button.tagName === "BUTTON") {
          button.disabled = true;
          button.textContent = "сохранено";
        }
      });
  }

  document.addEventListener("DOMContentLoaded", init);
  return { loadQueue };
})();
