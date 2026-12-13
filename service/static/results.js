const Results = (() => {
  const el = (id) => document.getElementById(id);

  async function init() {
    el("reload-results").addEventListener("click", load);
    await load();
  }

  async function load() {
    el("results-loading").classList.remove("hidden");
    el("results-content").classList.add("hidden");
    el("results-error").classList.add("hidden");
    try {
      const data = await IER.api("/api/results");
      const decisions = await IER.api("/api/decisions?limit=100").catch(() => ({ decisions: [], summary: {} }));
      if (!data.offline || !data.offline.available) {
        throw new Error(data.offline?.message || "Офлайн-результаты не собраны");
      }
      render(data, decisions);
      el("results-content").classList.remove("hidden");
    } catch (error) {
      el("results-error").classList.remove("hidden");
      el("results-error").textContent = `Не удалось загрузить результаты: ${error.message}. Запустите scripts/build_service_artifacts.py.`;
    } finally {
      el("results-loading").classList.add("hidden");
    }
  }

  function render(data, decisions) {
    const offline = data.offline;
    const evaluation = offline.evaluation || {};
    const snapshot = evaluation.snapshot || {};
    const incident = evaluation.incident_weighted || {};
    const modelMetrics = snapshot.model || {};
    const rulesMetrics = snapshot.rules || {};
    const fallback = offline.fallback || {};
    const dataset = offline.dataset || {};

    const recallOk = (modelMetrics.recall_P1 ?? 0) >= 0.9;
    const badge = el("eval-badge");
    badge.className = `badge ${recallOk ? "badge-ok" : "badge-bad"}`;
    badge.textContent = recallOk
      ? "safety-порог Recall(P1) ≥ 0.90 выполнен"
      : "safety-порог Recall(P1) ≥ 0.90 не выполнен";

    el("headline-metrics").innerHTML = [
      IER.metricCard("Macro F1", IER.fmt(modelMetrics.macro_f1, 3), `правила: ${IER.fmt(rulesMetrics.macro_f1, 3)}`, recallOk ? "accent" : ""),
      IER.metricCard("Recall P1", IER.pct(modelMetrics.recall_P1), `incident-weighted: ${IER.pct(incident.recall_P1)}`, (modelMetrics.recall_P1 ?? 0) >= 0.9 ? "good" : "bad"),
      IER.metricCard("Precision P1", IER.pct(modelMetrics.precision_P1), `правила: ${IER.pct(rulesMetrics.precision_P1)}`),
      IER.metricCard("Accuracy", IER.pct(modelMetrics.accuracy), `правила: ${IER.pct(rulesMetrics.accuracy)}`),
      IER.metricCard("Ручной разбор", IER.pct(fallback.test_manual_review_share), `${IER.fmt(fallback.test_manual_review_count)} из ${IER.fmt(fallback.test_total)} снимков`),
      IER.metricCard("Порог P1", IER.fmt(offline.threshold?.p1_threshold, 3), `fallback confidence: ${IER.fmt(fallback.confidence_threshold, 3)}`),
    ].join("");
    el("eval-note").textContent = offline.note
      || `Оценка на ${IER.fmt(dataset.test_labeled_snapshots)} размеченных снимках / ${IER.fmt(dataset.test_unique_incidents)} независимых инцидентах. Порог выбран на validation; test не использовался для настройки.`;

    renderComparison(offline.comparison || {});
    renderConfusion("confusion-model", evaluation.confusion?.labels, evaluation.confusion?.model, "ML-ансамбль");
    renderConfusion("confusion-rules", evaluation.confusion?.labels, evaluation.confusion?.rules, "Проектные правила");
    renderPerClass(evaluation.per_class?.model || [], evaluation.per_class?.rules || []);
    renderLatency(offline.latency || {});
    renderLoadTest(data.load_test || {});
    renderImportance(offline.feature_importance || {});
    renderProfile(offline, dataset, fallback, data.model);
    renderDecisions(decisions);
  }

  function renderComparison(comparison) {
    const snapshotRows = comparison.snapshot || [];
    const rows = snapshotRows.map((row) => [
      `<b>${IER.escapeHtml(row.model)}</b>`,
      IER.pct(row.accuracy),
      IER.fmt(row.macro_f1, 3),
      IER.pct(row.precision_P1),
      IER.pct(row.recall_P1),
      IER.fmt(row.f1_P1, 3),
    ]);
    const best = roleClass(snapshotRows);
    el("comparison-table").innerHTML = IER.table(
      ["Модель", "Accuracy", "Macro F1", "Precision P1", "Recall P1", "F1 P1"],
      rows,
      best
    );
    const rulesIncident = comparison.incident_weighted?.find((row) => row.model.includes("rules"));
    el("comparison-note").textContent =
      `Incident-weighted Recall(P1): модель ${IER.pct(comparison.incident_weighted?.[0]?.recall_P1)} · правила ${IER.pct(rulesIncident?.recall_P1)}`;
  }

  function roleClass(rows) {
    const bestIndex = rows.reduce((best, row, idx) => ((row.macro_f1 ?? 0) > (rows[best]?.macro_f1 ?? -1) ? idx : best), 0);
    const classes = rows.map((row) => (String(row.model).includes("rules") ? "rules" : ""));
    return { bestIndex, rowClasses: classes };
  }

  function renderConfusion(targetId, labels, matrix, caption) {
    const target = el(targetId);
    if (!labels || !matrix) {
      target.innerHTML = `<div class="empty">Нет данных</div>`;
      return;
    }
    const max = Math.max(1, ...matrix.flat());
    const header = labels.map((label) => `<div class="c-head">${IER.escapeHtml(label)}</div>`).join("");
    let cells = `<div></div>${header}`;
    matrix.forEach((row, i) => {
      cells += `<div class="c-label">${IER.escapeHtml(labels[i])}</div>`;
      row.forEach((value, j) => {
        const ratio = value / max;
        const diagonal = i === j;
        const bg = diagonal
          ? `rgba(21, 128, 61, ${0.10 + 0.35 * ratio})`
          : `rgba(220, 38, 38, ${0.05 + 0.28 * ratio})`;
        cells += `<div class="c-cell ${diagonal ? "c-diag" : ""}" style="background:${bg}" title="${labels[i]} → ${labels[j]}: ${value}">${value}</div>`;
      });
    });
    target.innerHTML = `
      <div class="confusion" style="grid-template-columns: 44px repeat(${labels.length}, minmax(52px, 1fr));">${cells}</div>
      <div class="confusion-caption">${IER.escapeHtml(caption)}. Строки — факт, столбцы — прогноз. Диагональ выделена.</div>`;
  }

  function renderPerClass(modelRows, rulesRows) {
    const rulesByClass = Object.fromEntries(rulesRows.map((row) => [row.priority, row]));
    const rows = modelRows.map((row) => {
      const rulesRow = rulesByClass[row.priority] || {};
      return [
        IER.priorityBadge(row.priority),
        IER.fmt(row.support),
        IER.pct(row.precision),
        IER.pct(row.recall),
        IER.fmt(row.f1, 3),
        IER.pct(rulesRow.precision),
        IER.pct(rulesRow.recall),
      ];
    });
    el("per-class-table").innerHTML = IER.table(
      ["Класс", "Support", "Precision", "Recall", "F1", "Правила P", "Правила R"],
      rows
    );
  }

  function renderLatency(latency) {
    const batch = latency.batch || {};
    const single = latency.single || {};
    const slaMs = latency.sla_target_ms || 5000;
    el("latency-cards").innerHTML = [
      IER.metricCard("Батч (все test-снимки)", `${IER.fmt(batch.total_ms, 1)} мс`, `${IER.fmt(batch.rows)} снимков`, "accent"),
      IER.metricCard("На снимок в батче", `${IER.fmt(batch.per_row_ms, 2)} мс`, "пропускная способность", "accent"),
      IER.metricCard("Single p50", `${IER.fmt(single.p50_ms, 1)} мс`, `n=${IER.fmt(single.samples)}`, "good"),
      IER.metricCard("Single p95", `${IER.fmt(single.p95_ms, 1)} мс`, `max ${IER.fmt(single.max_ms, 1)} мс`, "good"),
      IER.metricCard("SLA", `${IER.fmt(slaMs / 1000, 0)} c`, latency.sla_ok ? "выполнен с большим запасом" : "нарушен", latency.sla_ok ? "good" : "bad"),
    ].join("");
    el("latency-table").innerHTML = IER.table(
      ["Сценарий", "Снимков", "Всего, мс", "На снимок, мс", "Feature, мс", "ML, мс", "Правила, мс", "SHAP, мс"],
      [
        [
          "Batch на test",
          IER.fmt(batch.rows),
          IER.fmt(batch.total_ms, 1),
          IER.fmt(batch.per_row_ms, 2),
          IER.fmt(batch.feature_ms, 1),
          IER.fmt(batch.model_ms, 1),
          IER.fmt(batch.rules_ms, 1),
          IER.fmt(batch.explain_ms, 1),
        ],
        [
          "Single predict",
          IER.fmt(single.samples),
          IER.fmt(single.total_ms, 1),
          IER.fmt(single.mean_ms, 2),
          "—",
          "—",
          "—",
          "—",
        ],
      ]
    );
  }

  function renderLoadTest(loadTest) {
    const target = el("load-test-body");
    const badge = el("load-test-badge");
    if (!loadTest.available) {
      badge.className = "badge";
      badge.textContent = "не запускался";
      target.innerHTML = `<div class="empty">Запустите <code>python scripts/load_test.py</code>, чтобы получить числа и графики.</div>`;
      return;
    }
    const scenarios = loadTest.scenarios || [];
    badge.className = "badge badge-ok";
    badge.textContent = `${scenarios.length} сценария · ${IER.fmtDate(loadTest.generated_at)}`;
    target.innerHTML = scenarios
      .map((scenario) => {
        const results = scenario.results || [];
        const maxRps = results.reduce((max, row) => Math.max(max, row.rps || 0), 0);
        const maxP95 = results.reduce((max, row) => Math.max(max, row.p95_ms || 0), 0);
        const errors = results.reduce((sum, row) => sum + (row.errors || 0), 0);
        const cards = [
          IER.metricCard("Сценарий", IER.escapeHtml(scenario.label), IER.escapeHtml(scenario.endpoint), "accent"),
          IER.metricCard("Пиковая пропускная способность", `${IER.fmt(maxRps, 2)} req/s`, `concurrency до ${IER.fmt(Math.max(...results.map((r) => r.concurrency)))}`),
          IER.metricCard("Худший p95", `${IER.fmt(maxP95, 1)} мс`, `ошибок: ${IER.fmt(errors)}`, maxP95 < 5000 ? "good" : "bad"),
          IER.metricCard("Всего запросов", IER.fmt(results.reduce((sum, row) => sum + (row.requests || 0), 0)), scenario.note || ""),
        ].join("");
        const rows = results.map((row) => [
          IER.fmt(row.concurrency),
          IER.fmt(row.requests),
          IER.fmt(row.rps, 2),
          IER.fmt(row.p50_ms, 1),
          IER.fmt(row.p95_ms, 1),
          IER.fmt(row.p99_ms, 1),
          IER.fmt(row.max_ms, 1),
          IER.fmt(row.model_ms_p50, 1),
          IER.fmt(row.feature_ms_p50, 2),
          IER.fmt(row.errors),
        ]);
        const charts = scenario.chart_urls || {};
        const chartHtml = Object.entries(charts)
          .map(([key, url]) => `<img class="load-chart" src="${IER.escapeHtml(url)}" alt="${IER.escapeHtml(key)}" loading="lazy" />`)
          .join("");
        return `<div class="load-test-scenario">
          <div class="metric-grid" style="margin-top:8px">${cards}</div>
          <div class="table-scroll">
            <table class="data-table">${IER.table(
              ["Concurrency", "Запросов", "RPS", "p50, мс", "p95, мс", "p99, мс", "max, мс", "ML p50, мс", "Feature p50, мс", "Ошибки"],
              rows
            )}</table>
          </div>
          <div class="chart-grid" style="margin-top:12px">${chartHtml}</div>
        </div>`;
      })
      .join("");
  }

  function renderImportance(importance) {
    const cat = (importance.catboost || []).slice(0, 10);
    if (!cat.length) {
      el("importance-table").innerHTML = `<div class="empty">Нет данных</div>`;
      return;
    }
    const lgbm = Object.fromEntries((importance.lightgbm || []).map((row) => [normalizeName(row.feature), row.importance]));
    const rf = Object.fromEntries((importance.random_forest || []).map((row) => [normalizeName(row.feature), row.importance]));
    const rows = cat.map((row) => [
      `<b>${IER.escapeHtml(row.feature)}</b>`,
      IER.fmt(row.importance, 3),
      IER.fmt(lgbm[row.feature] ?? null, 1),
      IER.fmt(rf[row.feature] ?? null, 4),
    ]);
    el("importance-table").innerHTML = IER.table(
      ["Признак", "CatBoost", "LightGBM", "Random Forest"],
      rows
    );
  }

  function normalizeName(name) {
    return String(name).replace(/^num__/, "").replace(/^cat__/, "");
  }

  function renderProfile(offline, dataset, fallback, model) {
    const rows = [
      ["Модель", model.selected_model],
      ["Порог P1 (selected)", IER.fmt(offline.threshold?.p1_threshold, 4)],
      ["Fallback confidence", IER.fmt(fallback.confidence_threshold, 4)],
      ["Validation fallback share", IER.pct(fallback.validation_manual_review_share)],
      ["Test fallback share", IER.pct(fallback.test_manual_review_share)],
      ["Сырых строк", IER.fmt(dataset.raw_rows)],
      ["Валидных снимков", IER.fmt(dataset.valid_snapshots)],
      ["Уникальных инцидентов", IER.fmt(dataset.unique_incidents)],
      ["Размеченных инцидентов", IER.fmt(dataset.labeled_incidents)],
      ["Восстановленных очередей", IER.fmt(dataset.queues)],
      ["Событий в очередях", IER.fmt(dataset.queue_events)],
      ["Test: снимков / инцидентов", `${IER.fmt(dataset.test_labeled_snapshots)} / ${IER.fmt(dataset.test_unique_incidents)}`],
      ["Test: P1", IER.fmt((dataset.class_distribution || []).find((row) => row.priority === "P1")?.snapshots)],
    ];
    el("profile-list").innerHTML = rows
      .map(([key, value]) => `<dt>${IER.escapeHtml(key)}</dt><dd>${IER.escapeHtml(value)}</dd>`)
      .join("");
  }

  function renderDecisions(data) {
    const rows = (data.decisions || []).map((decision) => {
      const action = { accept: "принято", override: "изменено", manual_review: "на разбор" }[decision.action] || decision.action;
      return [
        IER.fmtDate(decision.logged_at),
        IER.escapeHtml(decision.incident_id),
        IER.priorityBadge(decision.model_priority),
        decision.final_priority ? IER.priorityBadge(decision.final_priority) : "—",
        IER.escapeHtml(action),
        IER.escapeHtml(decision.reason || "—"),
        IER.fmt(decision.latency_ms, 1),
      ];
    });
    const summary = data.summary || {};
    const badge = el("decisions-badge");
    badge.className = `badge ${summary.total ? "badge-ok" : ""}`;
    badge.textContent = `${IER.fmt(summary.total)} решений · override rate ${IER.pct(summary.override_rate)}`;
    el("decisions-table").innerHTML = IER.table(
      ["Время", "Инцидент", "Модель", "Итог", "Действие", "Причина", "Latency, мс"],
      rows.length ? rows : [["—", "Решений пока нет", "—", "—", "—", "—", "—"]]
    );
  }

  document.addEventListener("DOMContentLoaded", init);
})();
