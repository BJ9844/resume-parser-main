/* Dashboard: "How AI reads you".
 *
 * Renders the payload embedded by the Django view (json_script). Plain JS
 * plus Chart.js from a CDN for the two plotted charts; everything else is
 * HTML. Every chart has a table twin, so values never depend on colour or
 * hover alone.
 */
(function () {
    'use strict';

    const payload = JSON.parse(document.getElementById('dashboardPayload').textContent || '{}');
    const vizRoot = document.querySelector('.viz-root');
    // Read fresh each time: the values change with the light/dark theme.
    const token = function (name) { return getComputedStyle(vizRoot).getPropertyValue(name).trim(); };

    // Colour follows the MODEL, never its rank: a fixed slot per model key.
    // HTML (legends) uses the CSS variable itself, so it repaints with the
    // theme on its own; Chart.js canvases need resolved hex (see recolour()).
    const MODEL_ORDER = ['nb_scratch', 'complement_nb', 'logreg', 'linear_svc'];
    const MODEL_SLOT = {
        nb_scratch: '--series-1',
        complement_nb: '--series-2',
        logreg: '--series-3',
        linear_svc: '--series-4',
    };
    const cssVar = function (name) { return 'var(' + name + ')'; };
    const modelNames = payload.model_names || {};
    let INK = token('--text-primary');
    let INK_2 = token('--text-secondary');
    let GRID = token('--hairline');
    let BASELINE = token('--baseline');
    let SURFACE = token('--surface-1');
    const charts = [];  // every Chart instance, recoloured on theme change

    // ---------------------------------------------------------------- helpers
    function el(tag, attrs, text) {
        const node = document.createElement(tag);
        Object.entries(attrs || {}).forEach(function (kv) {
            if (kv[0] === 'class') node.className = kv[1];
            else node.setAttribute(kv[0], kv[1]);
        });
        if (text !== undefined && text !== null) node.textContent = String(text);
        return node;
    }
    function pct(v, digits) {
        const n = Number(v);
        if (v === null || v === undefined || !Number.isFinite(n)) return '—';
        return (n * 100).toFixed(digits === undefined ? 0 : digits) + '%';
    }
    function fmtInt(v) {
        const n = Number(v);
        return Number.isFinite(n) ? n.toLocaleString() : '—';
    }
    function fmtDate(iso) {
        if (!iso) return '—';
        const d = new Date(iso);
        return d.toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
    }
    function setText(id, value) {
        const node = document.getElementById(id);
        if (node) node.textContent = value;
    }
    function row(cells) {
        const tr = document.createElement('tr');
        cells.forEach(function (c) {
            const td = el('td', c.cls ? { class: c.cls } : {}, c.text);
            tr.appendChild(td);
        });
        return tr;
    }
    function legend(containerId, items, box) {
        const container = document.getElementById(containerId);
        container.innerHTML = '';
        items.forEach(function (item) {
            const span = el('span', { class: 'legend-item' });
            const sw = el('span', { class: 'legend-swatch' + (box ? ' box' : ''), 'aria-hidden': 'true' });
            sw.style.background = item.color;
            span.appendChild(sw);
            span.appendChild(document.createTextNode(item.label));
            container.appendChild(span);
        });
    }
    function hbars(containerId, items, formatValue) {
        const container = document.getElementById(containerId);
        container.innerHTML = '';
        if (!items.length) {
            container.appendChild(el('p', { class: 'hint' }, 'Nothing to show yet.'));
            return;
        }
        const max = Math.max.apply(null, items.map(function (i) { return i.value; })) || 1;
        items.forEach(function (item) {
            const r = el('div', { class: 'hbar-row', title: item.label + ': ' + formatValue(item.value) });
            r.appendChild(el('span', { class: 'hbar-label' }, item.label));
            const track = el('div', { class: 'hbar-track' });
            const fill = el('div', { class: 'hbar-fill' });
            fill.style.width = Math.max(1, (item.value / max) * 100) + '%';
            track.appendChild(fill);
            r.appendChild(track);
            r.appendChild(el('span', { class: 'hbar-value' }, formatValue(item.value)));
            container.appendChild(r);
        });
    }

    if (window.Chart) {
        Chart.defaults.font.family = "'DM Sans', system-ui, -apple-system, 'Segoe UI', sans-serif";
        Chart.defaults.font.size = 12;
        Chart.defaults.color = INK_2;
        Chart.defaults.plugins.legend.display = false; // HTML legends instead
        Chart.defaults.plugins.tooltip.backgroundColor = token('--tooltip-bg') || '#1a1814';
        Chart.defaults.plugins.tooltip.padding = 10;
        Chart.defaults.plugins.tooltip.titleColor = '#faf9f6';
        Chart.defaults.plugins.tooltip.bodyColor = '#faf9f6';
    }

    // ------------------------------------------------------------- summary
    const user = payload.user || {};
    const latest = payload.latest;
    setText('statResumes', fmtInt(user.resume_count));
    setText('statUploads', fmtInt(user.upload_runs));
    setText('statExperiments', fmtInt(user.experiment_runs));
    if (latest && latest.agreement && latest.agreement.total) {
        setText('statAgreement', latest.agreement.agree + ' of ' + latest.agreement.total);
    }
    if (!payload.trained) document.getElementById('untrainedNote').hidden = false;

    if (latest && latest.label) {
        const what = latest.kind === 'what_if'
            ? 'Your latest what-if experiment (' + (latest.skills || []).length + ' chosen skills) is read as "'
            : 'Your latest resume is read as "';
        setText('heroLine', what + latest.label + '" by ' +
            (latest.model_name || 'the selected model') + '. Resume uploaded ' + fmtDate(latest.uploaded_at) + '.');
        const badge = document.getElementById('heroBadge');
        badge.hidden = false;
        badge.textContent = latest.agreement.agree === latest.agreement.total
            ? 'All models agree'
            : latest.agreement.agree + '/' + latest.agreement.total + ' models agree';
    } else {
        setText('heroLine', 'Upload a resume to see how different AI models read your story.');
    }

    // ------------------------------------------------- 1. story over time
    const runs = payload.runs || [];
    const runsTbody = document.querySelector('#runsTable tbody');
    if (!runs.length) {
        document.getElementById('runsEmpty').hidden = false;
        document.getElementById('runsChart').parentElement.hidden = true;
        document.getElementById('runsTable').hidden = true;
    } else {
        runs.forEach(function (r) {
            const skills = r.selected_skills || [];
            const skillsText = r.kind === 'upload'
                ? 'All extracted (' + skills.length + ')'
                : skills.slice(0, 6).join(', ') + (skills.length > 6 ? ' +' + (skills.length - 6) : '');
            runsTbody.appendChild(row([
                { text: r.index, cls: 'num' },
                { text: fmtDate(r.created_at) },
                { text: r.kind === 'upload' ? 'Upload' : 'What-if' },
                { text: skillsText || '—' },
                { text: r.majority_label || '—' },
                { text: r.agree + ' of ' + r.total },
            ]));
        });

        const presentModels = MODEL_ORDER.filter(function (k) {
            return runs.some(function (r) { return r.by_model && r.by_model[k]; });
        });
        legend('runsLegend', presentModels.map(function (k) {
            return { label: modelNames[k] || k, color: cssVar(MODEL_SLOT[k]) };
        }));

        if (window.Chart) {
            charts.push(new Chart(document.getElementById('runsChart'), {
                type: 'line',
                data: {
                    labels: runs.map(function (r) { return '#' + r.index + (r.kind === 'upload' ? ' upload' : ' what-if'); }),
                    datasets: presentModels.map(function (k) {
                        return {
                            label: modelNames[k] || k,
                            data: runs.map(function (r) { return r.by_model[k] ? r.by_model[k].confidence * 100 : null; }),
                            jobLabels: runs.map(function (r) { return r.by_model[k] ? r.by_model[k].label : ''; }),
                            colorSlot: MODEL_SLOT[k],
                            borderColor: token(MODEL_SLOT[k]),
                            backgroundColor: token(MODEL_SLOT[k]),
                            borderWidth: 2,
                            pointRadius: 4,
                            pointHoverRadius: 6,
                            pointBorderColor: SURFACE,
                            pointBorderWidth: 2,
                            pointHitRadius: 12,
                            tension: 0,
                            spanGaps: true,
                        };
                    }),
                },
                options: {
                    maintainAspectRatio: false,
                    interaction: { mode: 'index', intersect: false },
                    scales: {
                        y: {
                            min: 0, max: 100,
                            ticks: { callback: function (v) { return v + '%'; }, stepSize: 25 },
                            grid: { color: GRID }, border: { color: BASELINE },
                            title: { display: true, text: 'Confidence in top answer' },
                        },
                        x: { grid: { display: false }, border: { color: BASELINE } },
                    },
                    plugins: {
                        tooltip: {
                            callbacks: {
                                label: function (ctx) {
                                    const job = ctx.dataset.jobLabels[ctx.dataIndex];
                                    return ' ' + ctx.dataset.label + ': ' + job + ' (' + Math.round(ctx.parsed.y) + '%)';
                                },
                            },
                        },
                    },
                },
            }));
        }
    }

    // ----------------------------------------------------------- 2. why
    const latestTbody = document.querySelector('#latestTable tbody');
    if (latest && latest.comparison && latest.comparison.length) {
        const chosen = latest.comparison.find(function (c) { return c.model_key === latest.model_key; }) || latest.comparison[0];
        setText('whyIntro', (latest.kind === 'what_if' ? 'Your latest what-if experiment, read by ' : 'Your latest resume, read by ') +
            chosen.model_name + ' as "' + latest.label +
            '". The bars show which words pushed it towards that answer, compared with an average job title.');
        hbars('whyBars', (chosen.explanation || []).map(function (e) {
            return { label: e.token, value: e.weight };
        }), function (v) { return v.toFixed(2); });

        latest.comparison.forEach(function (c) {
            const tp = c.top_predictions || [];
            const cell = function (i) {
                return tp[i] ? tp[i].job_category + ' (' + pct(tp[i].confidence) + ')' : '—';
            };
            const tr = row([{ text: c.model_name }, { text: cell(0) }, { text: cell(1) }, { text: cell(2) }]);
            if (c.model_key === chosen.model_key) tr.className = 'highlight';
            latestTbody.appendChild(tr);
        });

        const a = latest.alignment;
        if (a && a.typical && a.typical.length) {
            setText('alignTitle', 'Your skills compared with typical "' + a.label + '" resumes');
            setText('alignCoverage', 'You mention ' + a.shared.length + ' of the ' + a.typical.length +
                ' most typical skills (' + pct(a.coverage) + ').');
            const shared = document.getElementById('alignShared');
            const missing = document.getElementById('alignMissing');
            (a.shared.length ? a.shared : ['none']).forEach(function (s) {
                shared.appendChild(el('span', { class: 'chip' + (a.shared.length ? ' shared' : '') }, a.shared.length ? '✓ ' + s : s));
            });
            (a.missing.length ? a.missing : ['none']).forEach(function (s) {
                missing.appendChild(el('span', { class: 'chip' }, a.missing.length ? '○ ' + s : s));
            });
        } else {
            setText('alignCoverage', 'No skill profile is available for this job title.');
        }
    } else {
        hbars('whyBars', [], String);
        setText('alignCoverage', 'Upload a resume to compare your skills.');
        latestTbody.appendChild(row([{ text: 'No readings yet' }, { text: '—' }, { text: '—' }, { text: '—' }]));
    }

    // --------------------------------------------------- 3. model metrics
    const models = (payload.models || []).slice().sort(function (a, b) {
        return MODEL_ORDER.indexOf(a.key) - MODEL_ORDER.indexOf(b.key);
    });
    const dataset = payload.dataset || {};
    setText('testSize', fmtInt(dataset.test_size));

    const SERIES = [
        { key: 'raw_accuracy', label: 'Trained with title, tested with title', slot: '--series-1' },
        { key: 'raw_on_masked_accuracy', label: 'Trained with title, tested without', slot: '--series-2' },
        { key: 'accuracy', label: 'Trained without title (used in app)', slot: '--series-3' },
    ];
    legend('modelsLegend', SERIES.map(function (x) { return { label: x.label, color: cssVar(x.slot) }; }), true);

    const modelsTbody = document.querySelector('#modelsTable tbody');
    models.forEach(function (m) {
        const tr = row([
            { text: m.name },
            { text: pct(m.raw_accuracy, 1), cls: 'num' },
            { text: pct(m.raw_on_masked_accuracy, 1), cls: 'num' },
            { text: pct(m.accuracy, 1), cls: 'num' },
            { text: pct(m.top3_accuracy, 1), cls: 'num' },
            { text: pct(m.macro_f1, 1), cls: 'num' },
            { text: m.train_seconds !== undefined && m.train_seconds !== null ? m.train_seconds.toFixed(1) + ' s' : '—', cls: 'num' },
        ]);
        if (m.key === payload.default_model) tr.className = 'highlight';
        modelsTbody.appendChild(tr);
    });

    if (window.Chart && models.length) {
        charts.push(new Chart(document.getElementById('modelsChart'), {
            type: 'bar',
            data: {
                labels: models.map(function (m) { return m.short; }),
                datasets: SERIES.map(function (s) {
                    return {
                        label: s.label,
                        data: models.map(function (m) { return m[s.key] === null || m[s.key] === undefined ? null : m[s.key] * 100; }),
                        colorSlot: s.slot,
                        backgroundColor: token(s.slot),
                        borderColor: SURFACE,
                        borderWidth: { left: 1, right: 1, top: 0, bottom: 0 },
                        borderRadius: { topLeft: 4, topRight: 4 },
                        borderSkipped: 'bottom',
                        maxBarThickness: 24,
                        categoryPercentage: 0.6,
                        barPercentage: 0.9,
                    };
                }),
            },
            options: {
                maintainAspectRatio: false,
                interaction: { mode: 'index', intersect: false },
                scales: {
                    y: {
                        min: 0, max: 100,
                        ticks: { callback: function (v) { return v + '%'; }, stepSize: 25 },
                        grid: { color: GRID }, border: { color: BASELINE },
                        title: { display: true, text: 'Accuracy on held-out test resumes' },
                    },
                    x: { grid: { display: false }, border: { color: BASELINE }, ticks: { color: INK } },
                },
                plugins: {
                    tooltip: {
                        callbacks: {
                            label: function (ctx) { return ' ' + ctx.dataset.label + ': ' + ctx.parsed.y.toFixed(1) + '%'; },
                        },
                    },
                },
            },
        }));
    }

    // ------------------------------------------------- light / dark theme
    function recolour() {
        INK = token('--text-primary');
        INK_2 = token('--text-secondary');
        GRID = token('--hairline');
        BASELINE = token('--baseline');
        SURFACE = token('--surface-1');
        if (!window.Chart) return;
        Chart.defaults.color = INK_2;
        Chart.defaults.plugins.tooltip.backgroundColor = token('--tooltip-bg') || '#1a1814';
        charts.forEach(function (chart) {
            chart.data.datasets.forEach(function (ds) {
                const colour = token(ds.colorSlot);
                ds.backgroundColor = colour;
                if (chart.config.type === 'line') {
                    ds.borderColor = colour;
                    ds.pointBorderColor = SURFACE;
                } else {
                    ds.borderColor = SURFACE;
                }
            });
            const scales = chart.options.scales;
            const paint = function (axis, part, colour) {
                axis[part] = Object.assign(axis[part] || {}, { color: colour });
            };
            paint(scales.y, 'grid', GRID);
            paint(scales.y, 'border', BASELINE);
            paint(scales.y, 'ticks', INK_2);
            paint(scales.y, 'title', INK_2);
            paint(scales.x, 'border', BASELINE);
            paint(scales.x, 'ticks', chart.config.type === 'bar' ? INK : INK_2);
            chart.options.plugins.tooltip.backgroundColor = token('--tooltip-bg') || '#1a1814';
            chart.update('none');
        });
    }
    document.addEventListener('themechange', recolour);

    // ------------------------------------------------------ 4. dataset lens
    const tiles = [
        { label: 'Training resumes used', value: fmtInt(dataset.rows_used), note: fmtInt(dataset.rows_in_file) + ' in file' },
        { label: 'Duplicates removed', value: fmtInt(dataset.duplicates_removed), note: 'before splitting' },
        { label: 'Job titles (categories)', value: fmtInt(dataset.n_categories),
          note: fmtInt(dataset.category_count_min) + '–' + fmtInt(dataset.category_count_max) + ' resumes each' },
        { label: 'Resumes stating their own label', value: pct(dataset.label_in_text_rate, 1), note: 'the shortcut models can exploit' },
    ];
    const tileBox = document.getElementById('datasetTiles');
    tiles.forEach(function (t) {
        const s = el('div', { class: 'stat' });
        s.appendChild(el('div', { class: 'stat-label' }, t.label));
        s.appendChild(el('div', { class: 'stat-value' }, t.value));
        s.appendChild(el('div', { class: 'stat-note' }, t.note));
        tileBox.appendChild(s);
    });

    hbars('skillBars', (dataset.top_skills || []).map(function (pair) {
        return { label: pair[0], value: pair[1] };
    }), fmtInt);

    const defaultModel = models.find(function (m) { return m.key === payload.default_model; });
    const confTbody = document.querySelector('#confusionTable tbody');
    ((defaultModel && defaultModel.top_confusions) || []).forEach(function (c) {
        confTbody.appendChild(row([{ text: c.actual }, { text: c.predicted }, { text: c.count, cls: 'num' }]));
    });

    const best = defaultModel || {};
    const limits = [
        'Different models express confidence differently. Complement NB spreads its probability thinly over 151 titles (a top answer can show about 2%), while our Naive Bayes is extremely over-confident (about 99%). Compare rankings across models, not raw percentages.',
        'The training resumes are synthetic. They were generated from a template, so they are much more uniform than real resumes, and real PDFs will be read less reliably.',
        pct(dataset.label_in_text_rate, 1) + ' of training resumes state their own job title. Models trained on that text score close to 100% by reading the title alone, then collapse when it is hidden (section 3). The app uses models trained with the title removed.',
        'Because of this, the app models are title-blind: the job title you write on your resume does not change their reading. Only skills, experience and education do.',
        'With the title hidden, the best model (' + (best.name || '—') + ') gets the exact title right ' + pct(best.accuracy) +
            ' of the time and has it in its top 3 ' + pct(best.top3_accuracy) + ' of the time. Many of the ' + fmtInt(dataset.n_categories) +
            ' titles overlap (for example intern and junior versions of the same role).',
        'Almost every category is a technology or IT-related job' + (dataset.nepal_mention_rate
            ? ', and ' + pct(dataset.nepal_mention_rate) + ' of the training resumes are set in Nepal'
            : ', and most training resumes are set in one country') +
            '. Careers outside that world have no label to land on, so the model forces them into the nearest tech title.',
        'The PDF reader uses keyword lists and regular expressions. Skills it does not recognise, unusual layouts and scanned PDFs are missed, so the models never see them.',
        'Confidence is not truth. Naive Bayes in particular is over-confident, which is why its percentages are softened on the home page.',
    ];
    const ul = document.getElementById('limitsList');
    limits.forEach(function (text) { ul.appendChild(el('li', {}, text)); });
})();
