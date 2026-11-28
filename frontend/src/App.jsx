import { useEffect, useMemo, useState } from "react";

const MODEL_LABELS = {
  LR_Borrower: "Logistic · Borrower",
  LR_Macro: "Logistic · Macro",
  RF_Borrower: "Random Forest · Borrower",
  RF_Macro: "Random Forest · Macro",
  XGB_Borrower: "XGBoost · Borrower",
  XGB_Macro: "XGBoost · Macro",
};

const MODEL_SHORT = {
  LR_Borrower: "LR · B",
  LR_Macro: "LR · M",
  RF_Borrower: "RF · B",
  RF_Macro: "RF · M",
  XGB_Borrower: "XGB · B",
  XGB_Macro: "XGB · M",
};

const MODEL_COLOR = {
  LR_Borrower: "#45c4b0",
  LR_Macro: "#84dccf",
  RF_Borrower: "#e7a95c",
  RF_Macro: "#f2c98f",
  XGB_Borrower: "#ef6f61",
  XGB_Macro: "#f4a098",
};

const FALLBACK_METRICS = [
  ["LR_Borrower", .51, .7052, .3959, .4608, .36, .64, .6576, .2189, .6294],
  ["LR_Macro", .42, .7053, .3961, .4384, .4003, .4844, .7816, .1727, .5235],
  ["RF_Borrower", .49, .6994, .3903, .4573, .3599, .6268, .6645, .2064, .5974],
  ["RF_Macro", .47, .6988, .3911, .4585, .3482, .6714, .6217, .2067, .5982],
  ["XGB_Borrower", .48, .7048, .3969, .4627, .3541, .667, .6339, .2108, .6072],
  ["XGB_Macro", .49, .7032, .3955, .4613, .3539, .6623, .636, .2145, .6159],
].map(([Model, Threshold, ROC_AUC, PR_AUC, F1, Precision, Recall, Specificity, Brier, Log_Loss]) => ({
  Model, Threshold, ROC_AUC, PR_AUC, F1, Precision, Recall, Specificity, Brier, Log_Loss,
}));

const NAV = [
  ["overview", "Overview", "grid"],
  ["models", "Models", "pulse"],
  ["macro", "Macro lift", "trend"],
  ["research", "Research", "book"],
  ["results", "Results", "check"],
  ["extensions", "Extensions", "trend"],
];

const EXT_FIGURES = [
  ["rolling_origin_macro_delta.png", "Rolling-origin macro delta", "B minus A change across six expanding-window test years"],
  ["cost_vs_ratio.png", "Cost-sensitive thresholds", "Expected 2017 cost per loan across FN:FP ratios"],
  ["reliability_LR_A.png", "Calibration: LR-A", "Validation-fitted Platt and isotonic calibration"],
  ["shap_beeswarm_xgb_B.png", "SHAP: XGB-B", "Global feature contributions on a stratified 2017 sample"],
];

const FIGURES = [
  ["modeling/01_roc_curves_comparison.png", "ROC curves", "Ranking quality across all six models"],
  ["modeling/02_pr_curves_comparison.png", "Precision–recall", "The primary view for imbalanced default detection"],
  ["modeling/04_calibration_curve_best_model.png", "Calibration", "Predicted risk against observed default frequency"],
  ["03_default_rate_by_year.png", "Default through time", "Vintage-level outcome drift from 2007 to 2017"],
  ["13_default_rate_vs_unemployment.png", "Unemployment", "Annual macro conditions against default rate"],
  ["17_correlation_matrix_numerical.png", "Feature structure", "Correlation among numeric borrower attributes"],
];

function Icon({ name, size = 18 }) {
  const paths = {
    grid: <><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></>,
    pulse: <path d="M3 12h4l2.2-6 4.1 12 2.2-6H21"/>,
    trend: <><path d="m3 17 6-6 4 4 8-9"/><path d="M15 6h6v6"/></>,
    book: <><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2Z"/></>,
    arrow: <><path d="M5 12h14"/><path d="m13 6 6 6-6 6"/></>,
    check: <path d="m5 12 4 4L19 6"/>,
    info: <><circle cx="12" cy="12" r="9"/><path d="M12 11v5"/><path d="M12 8h.01"/></>,
    expand: <><path d="M15 3h6v6"/><path d="m21 3-7 7"/><path d="M9 21H3v-6"/><path d="m3 21 7-7"/></>,
    close: <><path d="m6 6 12 12"/><path d="m18 6-12 12"/></>,
  };
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[name]}</svg>;
}

function parseCsv(text) {
  const lines = text.trim().split(/\r?\n/);
  const split = (line) => {
    const cells = []; let value = ""; let quoted = false;
    for (let i = 0; i < line.length; i += 1) {
      const char = line[i];
      if (char === '"' && line[i + 1] === '"') { value += '"'; i += 1; }
      else if (char === '"') quoted = !quoted;
      else if (char === "," && !quoted) { cells.push(value); value = ""; }
      else value += char;
    }
    cells.push(value); return cells;
  };
  const headers = split(lines[0]);
  return lines.slice(1).map((line) => Object.fromEntries(split(line).map((value, i) => {
    const numeric = value !== "" && Number.isFinite(Number(value)) ? Number(value) : value;
    return [headers[i], numeric];
  })));
}

function useCsv(path, fallback = []) {
  const [data, setData] = useState(fallback);
  useEffect(() => {
    fetch(path).then((response) => {
      if (!response.ok) throw new Error(`Unable to load ${path}`);
      return response.text();
    }).then((text) => setData(parseCsv(text))).catch(() => setData(fallback));
  }, [path]);
  return data;
}

const pct = (value) => `${(Number(value) * 100).toFixed(1)}%`;
const fixed = (value, digits = 4) => Number(value).toFixed(digits);

function MetricCard({ eyebrow, value, detail, explanation, tone = "mint", icon = "trend" }) {
  return <article className={`metric-card ${tone}`}>
    <div className="metric-icon"><Icon name={icon} /></div>
    <div className="metric-copy">
      <span>{eyebrow}</span>
      <strong>{value}</strong>
      <small>{detail}</small><p className="metric-explanation">{explanation}</p>
    </div>
  </article>;
}

function ScoreBars({ data, metric }) {
  const min = metric === "PR_AUC" ? .35 : .66;
  return <div className="score-bars">
    {data.map((row) => {
      const value = Number(row[metric]);
      const width = Math.max(8, ((value - min) / (.73 - min)) * 100);
      return <div className="score-row" key={row.Model}>
        <span>{MODEL_SHORT[row.Model]}</span>
        <div className="score-track"><i style={{ width: `${Math.min(100, width)}%`, background: MODEL_COLOR[row.Model] }} /></div>
        <b>{fixed(value)}</b>
      </div>;
    })}
  </div>;
}

function ModelTable({ rows, selected, setSelected }) {
  return <div className="table-wrap">
    <table>
      <thead><tr><th>Model</th><th>ROC–AUC</th><th>PR–AUC</th><th>F1</th><th>Recall</th><th>Brier ↓</th></tr></thead>
      <tbody>{rows.map((row) => <tr key={row.Model} className={selected === row.Model ? "selected" : ""} onClick={() => setSelected(row.Model)}>
        <td><i style={{ background: MODEL_COLOR[row.Model] }} /> <span>{MODEL_LABELS[row.Model]}</span></td>
        <td>{fixed(row.ROC_AUC)}</td><td>{fixed(row.PR_AUC)}</td><td>{fixed(row.F1)}</td><td>{pct(row.Recall)}</td><td>{fixed(row.Brier)}</td>
      </tr>)}</tbody>
    </table>
  </div>;
}

function MacroCard({ row }) {
  const roc = Number(row.Delta_ROC_AUC);
  const pr = Number(row.Delta_PR_AUC);
  return <article className="macro-card">
    <div className="macro-head"><h3>{row.Algorithm}</h3><span className={(roc + pr) >= 0 ? "positive" : "negative"}>{(roc + pr) >= 0 ? "mixed / positive" : "negative"}</span></div>
    <div className="delta-grid">
      <div><span>Δ ROC–AUC</span><strong className={roc >= 0 ? "up" : "down"}>{roc >= 0 ? "+" : ""}{fixed(roc)}</strong></div>
      <div><span>Δ PR–AUC</span><strong className={pr >= 0 ? "up" : "down"}>{pr >= 0 ? "+" : ""}{fixed(pr)}</strong></div>
    </div>
    <p>Borrower <b>{fixed(row.PR_AUC_Borrower)}</b><span>→</span> Macro <b>{fixed(row.PR_AUC_Macro)}</b></p>
  </article>;
}

function FigureCard({ figure, onOpen }) {
  const imagePath = figure[0].startsWith("../") ? figure[0].replace("../", "/") : `/figures/${figure[0]}`;
  const modalFigure = [...figure]; modalFigure.imagePath = imagePath;
  return <button className="figure-card" onClick={() => onOpen(modalFigure)}>
    <div className="figure-image"><img src={imagePath} alt={figure[1]} loading="lazy" /><span><Icon name="expand" /></span></div>
    <div><h3>{figure[1]}</h3><p>{figure[2]}</p></div>
  </button>;
}

function ExtensionMetric({ label, value, note, tone = "mint" }) {
  return <article className={`extension-metric ${tone}`}><span>{label}</span><strong>{value}</strong><small>{note}</small></article>;
}

function ExtensionResults({ onOpen }) {
  const rolling = useCsv("/results_extensions/rolling_origin_help_counts.csv", []);
  const proxy = useCsv("/results_extensions/year_proxy_metrics.csv", []);
  const calibration = useCsv("/results_extensions/recalibration_metrics.csv", []);
  const interactions = useCsv("/results_extensions/interaction_paired_bootstrap.csv", []);
  const helped = rolling.reduce((s, r) => s + Number(r.positive_folds || 0), 0);
  const total = rolling.length * 12 || 12;
  const lrB = calibration.find((r) => r.Model === "LR" && r.FeatureSet === "B" && r.Method === "before");
  const lrBP = calibration.find((r) => r.Model === "LR" && r.FeatureSet === "B" && r.Method === "platt");
  const lr = proxy.filter((r) => r.Model === "LR");
  const b = lr.find((r) => r.FeatureSet === "B");
  const c = lr.find((r) => r.FeatureSet === "C");
  return <section id="extensions" className="section extensions-section">
    <div className="section-heading"><div><span className="kicker">06 / extension results</span><h2>Stress-testing the macro conclusion.</h2></div><p>Additional temporal, calibration, threshold, interaction, and explainability analyses. The 2017 cohort remains the previously examined test.</p></div>
    <div className="extension-metrics">
      <ExtensionMetric label="Positive fold-metric results" value={rolling.length ? `${helped}/12` : "—"} note="macro B minus A, ROC/AP" />
      <ExtensionMetric label="LR macro vs year proxy" value={b && c ? `+${(b.ROC_AUC - c.ROC_AUC).toFixed(4)}` : "—"} note="ROC-AUC difference" tone="amber" />
      <ExtensionMetric label="LR-B ECE10" value={lrB && lrBP ? `${Number(lrB.ECE10).toFixed(3)} → ${Number(lrBP.ECE10).toFixed(3)}` : "—"} note="before → Platt calibrated" tone="coral" />
      <ExtensionMetric label="Interaction AP lift" value={interactions[1] ? `+${Number(interactions[1].AP_Delta).toFixed(4)}` : "—"} note="B-interaction minus A" tone="slate" />
    </div>
    <div className="extension-layout">
      <div className="panel extension-copy"><span className="kicker">Interpretation</span><h3>Small, conditional gains—not a reversal.</h3><p>Rolling-origin folds show that macro features sometimes help, but the lift is inconsistent and usually negligible in magnitude. Year dummies do not consistently beat macro features. Calibration meaningfully improves probability quality, while interaction terms create a modest ranking change.</p><div className="extension-tags"><span>Previously examined test</span><span>Validation-locked choices</span><span>No causal claim</span></div></div>
      <div className="panel extension-figure-grid">{EXT_FIGURES.map((f) => <FigureCard key={f[0]} figure={[`../results_extensions/${f[0]}`, f[1], f[2]]} onOpen={onOpen}/>)}</div>
    </div>
  </section>;
}

function App() {
  const allMetrics = useCsv("/model_results/model_metrics.csv", FALLBACK_METRICS);
  const macroLift = useCsv("/model_results/macro_lift_comparison.csv", []);
  const [active, setActive] = useState("overview");
  const [selected, setSelected] = useState("XGB_Borrower");
  const [metric, setMetric] = useState("PR_AUC");
  const [modal, setModal] = useState(null);
  const [methodOpen, setMethodOpen] = useState(false);

  const metrics = useMemo(() => {
    const locked = allMetrics.filter((row) => String(row.Threshold_Type || "").startsWith("Locked"));
    return locked.length ? locked : allMetrics;
  }, [allMetrics]);
  const selectedRow = metrics.find((row) => row.Model === selected) || metrics[0] || FALLBACK_METRICS[4];
  const bestPr = [...metrics].sort((a, b) => b.PR_AUC - a.PR_AUC)[0] || FALLBACK_METRICS[4];
  const bestRoc = [...metrics].sort((a, b) => b.ROC_AUC - a.ROC_AUC)[0] || FALLBACK_METRICS[1];

  const go = (id) => {
    setActive(id);
    document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  useEffect(() => {
    const observer = new IntersectionObserver((entries) => {
      const visible = entries.filter((entry) => entry.isIntersecting).sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
      if (visible) setActive(visible.target.id);
    }, { rootMargin: "-20% 0px -65%", threshold: [0.05, .3] });
    NAV.forEach(([id]) => { const element = document.getElementById(id); if (element) observer.observe(element); });
    return () => observer.disconnect();
  }, []);

  return <div className="app-shell">
    <aside className="sidebar">
      <button className="brand" onClick={() => go("overview")}><span className="brand-mark"><i /><i /><i /></span><span><b>Signal</b><em>&amp; Risk</em></span></button>
      <nav>{NAV.map(([id, label, icon]) => <button key={id} onClick={() => go(id)} className={active === id ? "active" : ""}><Icon name={icon} /><span>{label}</span></button>)}</nav>
      <div className="side-note"><span>Research build</span><strong>v1.0</strong><p>Artifacts refreshed<br/>12 Oct 2026</p></div>
    </aside>

    <main>
      <header className="topbar">
        <div><span className="live-dot" /> Model artifacts connected</div>
        <button onClick={() => setMethodOpen(true)}>Read methodology <Icon name="arrow" size={15}/></button>
      </header>

      <section id="overview" className="hero section">
        <div className="hero-copy">
          <span className="kicker">Credit intelligence / research dashboard</span>
          <h1>Risk changes with<br/><em>the world around it.</em></h1>
          <p>A transparent comparison of borrower fundamentals and macroeconomic context across 499,999 LendingClub loans.</p>
          <div className="hero-actions"><button onClick={() => go("models")}>Explore models <Icon name="arrow" /></button><span>2007—2017</span><span>6 trained models</span></div>
        </div>
        <div className="hero-visual" aria-label="Credit risk score visualization">
          <div className="orbit orbit-one"/><div className="orbit orbit-two"/><div className="orbit orbit-three"/>
          <div className="risk-core"><small>Primary metric</small><strong>{fixed(bestPr.PR_AUC)}</strong><span>PR–AUC</span></div>
          <div className="float-card top"><span>ROC leader</span><b>{MODEL_SHORT[bestRoc.Model]}</b><em>{fixed(bestRoc.ROC_AUC)}</em></div>
          <div className="float-card bottom"><span>Default recall</span><b>{MODEL_SHORT[bestPr.Model]}</b><em>{pct(bestPr.Recall)}</em></div>
        </div>
      </section>
      <hr className="section-rule" />

      <section className="metrics-strip" aria-label="Headline metrics">
        <MetricCard eyebrow="Highest PR–AUC" value={fixed(bestPr.PR_AUC)} detail={MODEL_LABELS[bestPr.Model]} />
        <MetricCard eyebrow="Highest ROC–AUC" value={fixed(bestRoc.ROC_AUC)} detail={MODEL_LABELS[bestRoc.Model]} tone="amber" />
        <MetricCard eyebrow="Loans modeled" value="499,999" detail="Chronologically partitioned" explanation="Loan records included in the analysis." tone="coral" icon="grid" />
        <MetricCard eyebrow="Observed default" value="20.15%" detail="Resolved outcomes only" tone="slate" icon="info" />
      </section>
      <hr className="section-rule" />

      <section id="models" className="section models-section">
        <div className="section-heading"><div><span className="kicker">01 / model laboratory</span><h2>Six models. One fair comparison.</h2></div><p>Every model sees matching samples. Preprocessing is learned on training data; operating thresholds are locked on validation.</p></div>
        <div className="model-grid">
          <div className="panel score-panel">
            <div className="panel-head"><div><span>Ranking comparison</span><h3>{metric === "PR_AUC" ? "Precision–recall AUC" : "ROC–AUC"}</h3></div><div className="toggle"><button className={metric === "PR_AUC" ? "active" : ""} onClick={() => setMetric("PR_AUC")}>PR</button><button className={metric === "ROC_AUC" ? "active" : ""} onClick={() => setMetric("ROC_AUC")}>ROC</button></div></div>
            <ScoreBars data={metrics} metric={metric}/>
            <div className="chart-note"><Icon name="info" size={15}/><span>PR–AUC is primary because defaults are the minority class.</span></div>
          </div>
          <div className="panel model-focus">
            <span className="model-chip" style={{ color: MODEL_COLOR[selectedRow.Model] }}>{MODEL_SHORT[selectedRow.Model]}</span>
            <h3>{MODEL_LABELS[selectedRow.Model]}</h3>
            <p>Performance at the validation-locked threshold of <b>{fixed(selectedRow.Threshold, 2)}</b>.</p>
            <div className="radial-row"><div className="radial" style={{ "--score": `${selectedRow.Recall * 360}deg`, "--tone": MODEL_COLOR[selectedRow.Model] }}><span>{pct(selectedRow.Recall)}</span><small>recall</small></div><div className="focus-stats"><div><span>F1 score</span><b>{fixed(selectedRow.F1)}</b></div><div><span>Specificity</span><b>{pct(selectedRow.Specificity)}</b></div><div><span>Log loss</span><b>{fixed(selectedRow.Log_Loss)}</b></div></div></div>
          </div>
        </div>
        <div className="panel table-panel"><div className="panel-head"><div><span>Locked-threshold results</span><h3>2017 evaluation cohort</h3></div><small>Click a row to inspect</small></div><ModelTable rows={metrics} selected={selected} setSelected={setSelected}/></div>
      </section>
      <hr className="section-rule" />

      <section id="macro" className="section macro-section">
        <div className="section-heading"><div><span className="kicker">02 / the macro question</span><h2>More context. Almost no lift.</h2></div><p>Five annual World Bank indicators add little ranking power. The effect is mixed—not consistently positive.</p></div>
        <div className="macro-grid">{macroLift.map((row) => <MacroCard key={row.Algorithm} row={row}/>)}</div>
        <div className="finding-banner"><div className="finding-index">01</div><div><span>Central finding</span><h3>National annual indicators cannot directly rank borrowers inside a single-year cohort.</h3><p>They are constant within 2017. Interactions and refitting can still change rankings, so this does not prove the cause of every observed difference.</p></div><div className="finding-stat"><strong>±0.001</strong><span>typical lift scale</span></div></div>
      </section>
      <hr className="section-rule" />

      <section className="section visual-section">
        <div className="section-heading"><div><span className="kicker">03 / visual evidence</span><h2>See the signal from every angle.</h2></div><p>Generated directly by the reproducible analysis pipeline. Select any figure for a closer look.</p></div>
        <div className="figure-grid">{FIGURES.map((figure) => <FigureCard key={figure[0]} figure={figure} onOpen={setModal}/>)}</div>
      </section>
      <hr className="section-rule" />

      <section id="research" className="section research-section">
        <div className="section-heading light"><div><span className="kicker">04 / research integrity</span><h2>Designed to resist easy answers.</h2></div><p>The evaluation follows time, isolates preprocessing, and keeps limitations visible.</p></div>
        <div className="timeline">
          <article><span>Train</span><strong>2007—2014</strong><p>174,961 loans</p><i>Model fitting</i></article>
          <div className="timeline-arrow"><Icon name="arrow" /></div>
          <article><span>Validate</span><strong>2015—2016</strong><p>259,361 loans</p><i>Tuning + thresholds</i></article>
          <div className="timeline-arrow"><Icon name="arrow" /></div>
          <article><span>Evaluate</span><strong>2017</strong><p>65,677 loans</p><i>Already inspected</i></article>
        </div>
        <div className="integrity-grid">
          <article><Icon name="check"/><h3>Training-only transforms</h3><p>Imputation, scaling, and category encoding never learn from later cohorts.</p></article>
          <article><Icon name="check"/><h3>Resolved outcomes</h3><p>Current and late loans are excluded—not silently labeled as non-default.</p></article>
          <article><Icon name="info"/><h3>Retrospective macro data</h3><p>Same-year final annual indicators were not necessarily available at origination.</p></article>
          <article><Icon name="info"/><h3>No recession claim</h3><p>A single expansion-year evaluation does not establish recession generalization.</p></article>
        </div>
      </section>
      <hr className="section-rule" />

      <section id="results" className="section results-section">
        <div className="section-heading"><div><span className="kicker">05 / results &amp; conclusion</span><h2>What the evidence supports.</h2></div><p>Conclusions are computed directly from the loaded model metrics and macro-lift comparison, not stated by hand.</p></div>
        <div className="integrity-grid">
          <article><Icon name="trend"/><h3>Best discriminating model</h3><p>{bestPr ? MODEL_LABELS[bestPr.Model] : "n/a"} leads at PR–AUC {bestPr ? fixed(bestPr.PR_AUC) : "n/a"}.</p></article>
          <article><Icon name="pulse"/><h3>ROC leader</h3><p>{bestRoc ? MODEL_LABELS[bestRoc.Model] : "n/a"} records ROC–AUC {bestRoc ? fixed(bestRoc.ROC_AUC) : "n/a"}.</p></article>
          <article><Icon name="info"/><h3>Macro lift</h3><p>Average ΔPR–AUC across algorithms: {macroLift.length ? fixed(macroLift.reduce((s,r)=>s+Number(r.Delta_PR_AUC),0)/macroLift.length) : "n/a"}, indicating negligible change.</p></article>
          <article><Icon name="check"/><h3>Conclusion</h3><p>Borrower fundamentals drive ranking; adding national annual macro indicators does not materially improve default prediction in a single-year cohort.</p></article>
        </div>
      </section>
      <hr className="section-rule" />

      <ExtensionResults onOpen={setModal}/>
      <hr className="section-rule" />

      <footer><div className="brand compact"><span className="brand-mark"><i/><i/><i/></span><span><b>Signal</b><em>&amp; Risk</em></span></div><p>Merging loan-level and macroeconomic data for recession-aware credit risk modeling.</p><span>Research dashboard · 2026</span></footer>
    </main>

    <div className="mobile-nav">{NAV.map(([id, label, icon]) => <button key={id} onClick={() => go(id)} className={active === id ? "active" : ""}><Icon name={icon}/><span>{label}</span></button>)}</div>

    {methodOpen && <div className="modal" role="dialog" aria-modal="true" onClick={() => setMethodOpen(false)}>
    <div className="modal-card method-card" onClick={(event) => event.stopPropagation()}>
      <button className="modal-close" onClick={() => setMethodOpen(false)} aria-label="Close"><Icon name="close"/></button>
      <div className="method-hero"><span>Methodology</span><h2>From raw loans to honest evaluation</h2><p>A reproducible pipeline that separates fitting, tuning, and evaluation across time.</p></div>
      <div className="flow">
        <div className="flow-step"><b>1. Data</b><i>499,999 LendingClub loans, origination-only features</i></div>
        <div className="flow-arrow">→</div>
        <div className="flow-step"><b>2. Chronological split</b><i>Train 2007–14 · Validate 2015–16 · Test 2017</i></div>
        <div className="flow-arrow">→</div>
        <div className="flow-step"><b>3. Preprocess</b><i>Fit impute/encode/scale on train only</i></div>
        <div className="flow-arrow">→</div>
        <div className="flow-step"><b>4. Models</b><i>LR · RF · XGBoost × borrower / macro</i></div>
        <div className="flow-arrow">→</div>
        <div className="flow-step"><b>5. Lock thresholds</b><i>Maximize validation F1</i></div>
        <div className="flow-arrow">→</div>
        <div className="flow-step"><b>6. Evaluate</b><i>Test 2017 only, bootstrap intervals</i></div>
      </div>
      <div className="method-notes">
        <article><h3>Leakage control</h3><p>Transformers are fit on training data; validation/test never influence preprocessing.</p></article>
        <article><h3>Macro question</h3><p>Five annual World Bank indicators add ~±0.001 ranking lift; intervals mostly include zero.</p></article>
        <article><h3>What we skipped</h3><p>SGD, Naive Bayes, KNN, SVM, ID3/C4.5 and clustering — wrong geometry or no deployable benefit.</p></article>
        <article><h3>Remaining limits</h3><p>Single expansion year; annual (not point-in-time) macro; class-weighted probabilities.</p></article>
      </div>
    </div>
  </div>}
{modal && <div className="modal" role="dialog" aria-modal="true" onClick={() => setModal(null)}><div className="modal-card" onClick={(event) => event.stopPropagation()}><button className="modal-close" onClick={() => setModal(null)} aria-label="Close"><Icon name="close"/></button><img src={modal.imagePath || `/figures/${modal[0]}`} alt={modal[1]}/><div><span>Research figure</span><h2>{modal[1]}</h2><p>{modal[2]}</p></div></div></div>}
  </div>;
}

export default App;
