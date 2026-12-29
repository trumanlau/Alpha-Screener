// =========================================================================
// ALPHA TERMINAL v2 — RIGHT SNIPER TERMINAL TABS, MODALS & BOOTSTRAP
// Loaded after index.html core script; shares global lexical scope cleanly.
// =========================================================================

// =========================================================================
// 9. RIGHT SNIPER TERMINAL: TAB ROUTER & HERO HEADER + TAB 1 (EXECUTION)
// =========================================================================
function switchTerminalTab(tab) {
  state.activeTab = tab;
  document.querySelectorAll('.term-tab').forEach(btn => {
    const active = btn.dataset.tab === tab;
    btn.className = active
      ? 'term-tab tab-btn-active inline-flex items-center justify-center gap-1 px-2 py-1.5 rounded-md border text-[11px] font-semibold transition cursor-pointer'
      : 'term-tab inline-flex items-center justify-center gap-1 px-2 py-1.5 rounded-md border border-slate-800 bg-[#101010] text-[11px] font-semibold text-slate-400 hover:text-slate-200 transition cursor-pointer';
  });

  const panels = {
    execution: 'tabPanelExecution',
    dna: 'tabPanelDna',
    financials: 'tabPanelFinancials',
    valuation: 'tabPanelValuation',
    analyst: 'tabPanelAnalyst',
    options: 'tabPanelOptions'
  };
  Object.entries(panels).forEach(([k, id]) => {
    const el = document.getElementById(id);
    if (el) el.classList.toggle('hidden', k !== tab);
  });

  const ctxObj = resolveTickerContext(state.selectedId);
  if (ctxObj) {
    requestAnimationFrame(() => renderActiveTerminalTab(ctxObj));
  }
}

function renderActiveTerminalTab(ctxObj) {
  if (!ctxObj) return;
  if (state.activeTab === 'execution') renderExecutionTab(ctxObj);
  else if (state.activeTab === 'dna') renderDnaTab(ctxObj);
  else if (state.activeTab === 'financials') renderFinancialsTab(ctxObj);
  else if (state.activeTab === 'valuation') renderValuationTab(ctxObj);
  else if (state.activeTab === 'analyst') renderAnalystTab(ctxObj);
  else if (state.activeTab === 'options') renderOptionsTab(ctxObj);
  safeCreateIcons();
}

// =========================================================================
// FULL DAILY HISTORY (1D view): data/history/<ticker>.json is generated
// daily by history_files.py (since-IPO daily bars). Fetched on demand the
// first time a ticker's 1D view opens and cached per ticker. The full
// series is loaded into the chart once and the range buttons only move
// the visible window over it (continuous zoom/pan); sliceHistBars is kept
// for the canvas fallback path, which has no continuous interaction.
// Load failure keeps the existing chart untouched and only notes it in
// small text next to the range buttons.
// =========================================================================
const histCache = {};   // ticker -> bars[]
const histStatus = {};  // ticker -> 'loading' | 'ok' | 'fail'
const HIST_RANGE_BARS = { '1M': 22, '3M': 66, '6M': 132, '1Y': 252, 'ALL': Infinity };

function sliceHistBars(bars) {
  const n = HIST_RANGE_BARS[state.histRange] || 66;
  return n === Infinity ? bars.slice() : bars.slice(-n);
}

function fetchHistory(ticker, attempt) {
  fetch('./data/history/' + encodeURIComponent(ticker) + '.json?t=' + Date.now(), { cache: 'no-store' })
    .then((r) => { if (!r.ok) throw new Error('http ' + r.status); return r.json(); })
    .then((data) => {
      if (!data || !Array.isArray(data.bars) || data.bars.length < 12) throw new Error('bad history file');
      histCache[ticker] = data.bars;
      histStatus[ticker] = 'ok';
      const ctx = resolveTickerContext(state.selectedId);
      if (ctx && ctx.ticker === ticker && state.timeframe === '1D') renderSelectedDetail();
    })
    .catch(() => {
      if (attempt < 2) {
        setTimeout(() => fetchHistory(ticker, attempt + 1), attempt === 0 ? 2000 : 4000);
      } else {
        histStatus[ticker] = 'fail';
        const ctx = resolveTickerContext(state.selectedId);
        if (ctx && ctx.ticker === ticker) updateHistControls(ctx);
      }
    });
}

function ensureHistory(ticker) {
  if (!ticker || histCache[ticker] || histStatus[ticker] === 'loading') return;
  histStatus[ticker] = 'loading';
  fetchHistory(ticker, 0);
}

// =========================================================================
// INTRADAY HISTORY (5m / 15m / 1H views): data/history_intraday/<ticker>.json
// is refreshed by history_intraday.py on every scan — 60 days of real
// bars with true epoch timestamps (15m + 5m downloads, 1H aggregated).
// Fetched on demand per ticker and cached. Until it lands — or for
// tickers it does not cover (research / factors names) — the chart uses
// the packaged 15m signal bars where it has them, and generated bars
// only as a last resort; generated bars are ALWAYS flagged synthetic so
// the chart shows the 「示意圖（非真實數據）」 banner instead of posing
// as real market data.
// =========================================================================
const intraCache = {};   // ticker -> { '5m': bars[], '15m': bars[], '1H': bars[] }
const intraStatus = {};  // ticker -> 'loading' | 'ok' | 'fail'

function fetchIntraday(ticker, attempt) {
  fetch('./data/history_intraday/' + encodeURIComponent(ticker) + '.json?t=' + Date.now(), { cache: 'no-store' })
    .then((r) => { if (!r.ok) throw new Error('http ' + r.status); return r.json(); })
    .then((data) => {
      const tfs = (data && data.timeframes) || {};
      const out = {};
      for (const tf of ['5m', '15m', '1H']) {
        const entry = tfs[tf];
        const bars = entry && Array.isArray(entry.bars) ? entry.bars : null;
        if (bars && bars.length >= 12) out[tf] = bars;
      }
      if (!Object.keys(out).length) throw new Error('bad intraday file');
      intraCache[ticker] = out;
      intraStatus[ticker] = 'ok';
      const ctx = resolveTickerContext(state.selectedId);
      if (ctx && ctx.ticker === ticker && state.timeframe !== '1D') renderSelectedDetail();
    })
    .catch(() => {
      if (attempt < 2) {
        setTimeout(() => fetchIntraday(ticker, attempt + 1), attempt === 0 ? 2000 : 4000);
      } else {
        intraStatus[ticker] = 'fail';
      }
    });
}

function ensureIntraday(ticker) {
  if (!ticker || intraCache[ticker] || intraStatus[ticker] === 'loading') return;
  intraStatus[ticker] = 'loading';
  fetchIntraday(ticker, 0);
}

function updateHistControls(ctxObj) {
  const wrap = document.getElementById('histControls');
  if (!wrap) return;
  const isHist = state.timeframe === '1D';
  wrap.classList.toggle('hidden', !isHist);
  wrap.classList.toggle('flex', isHist);
  if (!isHist || !ctxObj) return;
  document.querySelectorAll('.hist-btn').forEach((b) => {
    b.className = b.dataset.range === state.histRange
      ? 'hist-btn px-2 py-0.5 rounded bg-slate-700 text-white font-semibold cursor-pointer'
      : 'hist-btn px-2 py-0.5 rounded text-slate-400 hover:text-white cursor-pointer';
  });
  const note = document.getElementById('histNote');
  if (!note) return;
  const bars = histCache[ctxObj.ticker];
  if (bars && bars.length) {
    note.textContent = `全歷史 ${bars.length.toLocaleString()} 支 · 截至 ${bars[bars.length - 1].date}`;
  } else if (histStatus[ctxObj.ticker] === 'fail') {
    note.textContent = '完整歷史載入失敗，顯示近 50 日';
  } else {
    note.textContent = '載入完整歷史中…';
  }
}

function renderSelectedDetail() {
  const ctxObj = resolveTickerContext(state.selectedId);
  if (!ctxObj) return;
  const isZh = state.lang === 'zh';

  // 1. Hero Header
  const regBadge = document.getElementById('chartRegionBadge');
  if (regBadge) {
    regBadge.textContent = ctxObj.region === 'HK' ? 'HKEX' : 'US';
    regBadge.className = ctxObj.region === 'HK'
      ? 'text-[10px] font-bold font-mono px-1.5 py-0.5 rounded bg-rose-500/20 text-rose-300 border border-rose-500/30'
      : 'text-[10px] font-bold font-mono px-1.5 py-0.5 rounded bg-sky-500/20 text-sky-300 border border-sky-500/30';
  }
  const dispName = isZh ? (ctxObj.name_zh || sigField(ctxObj, 'name') || ctxObj.name) : ctxObj.name;
  document.getElementById('chartTitle').textContent = `${ctxObj.ticker} • ${dispName}`;

  const stratBadge = document.getElementById('chartStrategyBadge');
  stratBadge.textContent = (t('strategies')[ctxObj.strategy] || ctxObj.strategy);
  stratBadge.className = `text-[10px] font-semibold px-2 py-0.5 rounded border ${strategyBadgeClass(ctxObj.strategy)}`;

  const extras = [];
  if (ctxObj.sector && ctxObj.sector !== '--') {
    extras.push(`<span class="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-800/80 text-slate-300 border border-slate-700/80">${escHtml(ctxObj.sector)}</span>`);
  }
  if (ctxObj.factorRec && ctxObj.factorRec.quality_grade) {
    extras.push(`<span class="text-[10px] font-mono font-bold px-1.5 py-0.5 rounded border ${qualityBadgeClass(ctxObj.factorRec.quality_grade)}">Q:${escHtml(ctxObj.factorRec.quality_grade)}</span>`);
  }
  if (ctxObj.optIdeas && ctxObj.optIdeas.length > 0) {
    extras.push(`<span class="text-[10px] font-mono font-bold px-1.5 py-0.5 rounded bg-indigo-500/15 text-indigo-300 border border-indigo-500/35">GEX/OPT</span>`);
  }
  document.getElementById('chartExtraBadges').innerHTML = extras.join('');

  document.getElementById('chartPrice').textContent = fmtCurrency(ctxObj.price, ctxObj.currency);
  const chg = Number(ctxObj.changePct) || 0;
  const chgEl = document.getElementById('chartChange');
  chgEl.textContent = `${chg >= 0 ? '+' : ''}${chg.toFixed(2)}%`;
  chgEl.className = `font-semibold ${chg >= 0 ? 'text-pos' : 'text-neg'}`;

  const rvolEl = document.getElementById('chartRvol');
  const rvolVal = Number(ctxObj.rvol) || 1.0;
  rvolEl.textContent = `${rvolVal.toFixed(1)}x`;
  rvolEl.className = `font-mono ${rvolVal >= 2.0 ? 'text-emerald-300' : 'text-slate-300'}`;

  document.getElementById('chartPatternName').textContent = sigField(ctxObj, 'patternName') || ctxObj.patternName || '--';
  document.getElementById('rsiReadout').textContent = `RSI(14): ${Number(ctxObj.rsi || 50).toFixed(1)}`;

  // 2. Hero Chart Bars — prefer REAL data at every timeframe, in order:
  // full daily history (1D) / intraday history file (60d, true
  // timestamps) / packaged 15m signal bars. Generated bars are the last
  // resort only, and are flagged synthetic so the chart labels them
  // 示意圖（非真實數據） instead of letting them pose as real candles.
  const tfNow = state.timeframe;
  const intra = intraCache[ctxObj.ticker];
  if (tfNow === '1D' && histCache[ctxObj.ticker]) {
    // Full series: the LW chart windows over it; the canvas fallback
    // branch of renderHeroChart slices its own copy for drawing.
    currentBars = histCache[ctxObj.ticker].slice();
    currentBarsSynthetic = false;
  } else if (tfNow !== '1D' && intra && intra[tfNow]) {
    currentBars = intra[tfNow].slice();
    currentBarsSynthetic = false;
  } else if (tfNow === '15m' && Array.isArray(ctxObj.bars) && ctxObj.bars.length >= 12) {
    currentBars = ctxObj.bars;
    currentBarsSynthetic = false;
  } else {
    currentBars = generateBars(ctxObj, tfNow);
    currentBarsSynthetic = true;
    if (tfNow === '1D') ensureHistory(ctxObj.ticker);
  }
  if (tfNow !== '1D') ensureIntraday(ctxObj.ticker);
  // A pattern name read off generated bars must not pose as a real
  // signal pattern either: mark it illustrative wherever bars are fake.
  if (currentBarsSynthetic) {
    const pn = document.getElementById('chartPatternName');
    if (pn && !pn.textContent.includes('示意')) pn.textContent += '（示意 · 非真實數據）';
  }
  hoveredBarIdx = -1;
  renderHeroChart(ctxObj);
  updateHistControls(ctxObj);

  // 3. Render Active Terminal Tab
  renderActiveTerminalTab(ctxObj);
}

function renderExecutionTab(sig) {
  const isZh = state.lang === 'zh';
  const researchBanner = document.getElementById('researchModeBanner');
  if (researchBanner) {
    researchBanner.classList.toggle('hidden', Boolean(sig.isLiveSignal));
    document.getElementById('researchModeText').textContent = sig.isLedgerSetup
      ? (isZh ? '跟進中訊號 — 呢個 setup 喺訊號日期入場，跌出即日名單唔代表失效：入場區、止蝕與目標仍然生效（數據來自訊號台賬）。' : 'Tracked setup — entered on its signal date; leaving the daily list does not void it: entry zone, stop and targets remain in force (ledger data).')
      : t('researchModeText');
  }

  document.getElementById('signalThesis').textContent = sigField(sig, 'thesis') || sig.thesis || '';

  const conv = convictionStyle(sig.conviction);
  const convBox = document.getElementById('convictionBox');
  convBox.className = `flex items-center gap-3 px-3 py-2 rounded-lg border shrink-0 ${sig.isLiveSignal ? conv.bg : 'bg-cyan-500/10 border-cyan-500/35'}`;
  const scoreEl = document.getElementById('convictionScore');
  scoreEl.textContent = Number(sig.conviction || 5).toFixed(1);
  scoreEl.className = `text-2xl font-extrabold leading-none ${sig.isLiveSignal ? conv.text : 'text-cyan-300'}`;
  document.getElementById('convictionVerdict').textContent = sig.isLiveSignal ? conv.label : (sig.isLedgerSetup ? (isZh ? '跟進中 · 入場分數' : 'TRACKED · ENTRY SCORE') : t('convResearch'));

  const mlEl = document.getElementById('convictionMlProb');
  if (sig.mlWinProb != null) {
    mlEl.classList.remove('hidden');
    const expStr = sig.expectedRetPct != null ? ` • E[r] ${sig.expectedRetPct >= 0 ? '+' : ''}${Number(sig.expectedRetPct).toFixed(2)}%` : '';
    mlEl.textContent = `ML Win ${Number(sig.mlWinProb).toFixed(1)}%${expStr}`;
  } else {
    mlEl.classList.add('hidden');
  }

  // Context Intel Strip: Earnings Shield + Reddit Buzz + Quality Grade + News
  const intelParts = [];
  if (sig.earnings && sig.earnings.date) {
    const isRisk = Boolean(sig.earnings.is_risk);
    const cls = isRisk ? 'border-rose-500/40 bg-rose-950/25 text-rose-200' : 'border-emerald-500/30 bg-emerald-950/15 text-emerald-200';
    intelParts.push(`<div class="px-2.5 py-1.5 rounded-md border text-[11px] flex items-center justify-between gap-2 ${cls}">
      <span class="inline-flex items-center gap-1.5 font-semibold"><i data-lucide="${isRisk ? 'shield-alert' : 'calendar-check'}" class="w-3.5 h-3.5"></i>${isZh ? '財報防雷盾' : 'Earnings Shield'}: ${escHtml(sig.earnings.date)} (${sig.earnings.days}${t('daySuffix')})</span>
      <span class="font-mono text-[10px] font-bold">${isRisk ? (isZh ? '高風險 — 減半倉' : 'RISK WINDOW') : (isZh ? '安全窗口' : 'CLEAR')}</span>
    </div>`);
  }
  if (sig.reddit_buzz && sig.reddit_buzz.rank) {
    intelParts.push(`<div class="px-2.5 py-1.5 rounded-md border border-amber-500/35 bg-amber-950/15 text-amber-200 text-[11px] flex items-center justify-between gap-2">
      <span class="inline-flex items-center gap-1.5 font-semibold"><i data-lucide="flame" class="w-3.5 h-3.5 text-amber-400"></i>Reddit WSB #${sig.reddit_buzz.rank} (${sig.reddit_buzz.mentions || 0} ${isZh ? '次提及' : 'mentions'})</span>
      <span class="font-mono text-[10px]">${sig.reddit_buzz.upvotes ? `${sig.reddit_buzz.upvotes} upvotes` : 'HOT'}</span>
    </div>`);
  }
  if (Array.isArray(sig.news) && sig.news.length > 0) {
    const newsHtml = sig.news.slice(0, 2).map(n => `
      <a href="${escHtml(n.link || '#')}" target="_blank" rel="noopener noreferrer" class="flex items-start justify-between gap-2 text-[11px] text-slate-300 hover:text-cyan-300 transition">
        <span class="truncate">&bull; ${escHtml(n.title)}</span>
        <span class="text-[10px] font-mono text-slate-500 shrink-0">${escHtml(n.source || 'News')}</span>
      </a>`).join('');
    intelParts.push(`<div class="px-2.5 py-1.5 rounded-md border border-slate-800 bg-[#000000] space-y-1">
      <div class="text-[10px] uppercase tracking-wider font-semibold text-slate-400 flex items-center gap-1"><i data-lucide="newspaper" class="w-3 h-3 text-cyan-400"></i>${isZh ? '最新相關新聞' : 'Latest Catalyst Headlines'}</div>
      ${newsHtml}
    </div>`);
  }
  const intelStrip = document.getElementById('contextIntelStrip');
  if (intelParts.length > 0) {
    intelStrip.innerHTML = intelParts.join('');
    intelStrip.classList.remove('hidden');
  } else {
    intelStrip.innerHTML = '';
    intelStrip.classList.add('hidden');
  }

  // Factor Breakdown Grid
  const factorList = Array.isArray(sig.factors) ? sig.factors : [];
  document.getElementById('factorGrid').innerHTML = factorList.map(f => {
    const sc = Number(f.score) || 0;
    const pct = Math.max(5, Math.min(100, sc * 10));
    const barCol = sc >= 8 ? 'bg-emerald-400' : (sc >= 6 ? 'bg-cyan-400' : 'bg-amber-400');
    const lbl = (t('factors')[f.label] || f.label);
    return `<div class="subcard rounded-md p-2">
      <div class="flex items-center justify-between text-[10px] mb-1">
        <span class="text-slate-400 truncate">${escHtml(lbl)}</span>
        <span class="font-mono font-bold text-slate-200">${sc.toFixed(1)}</span>
      </div>
      <div class="w-full h-1.5 rounded-full bg-slate-800 overflow-hidden">
        <div class="h-full rounded-full ${barCol}" style="width:${pct}%"></div>
      </div>
    </div>`;
  }).join('');

  // Entry / Stop / Targets
  document.getElementById('planEntry').textContent = `${fmtCurrency(sig.entryLow, sig.currency)} – ${fmtCurrency(sig.entryHigh, sig.currency)}`;
  document.getElementById('planEntryNote').textContent = sigField(sig, 'entryNote') || sig.entryNote || '';

  const stopPct = calcStopPct(sig);
  document.getElementById('planStop').textContent = fmtCurrency(sig.stopLoss, sig.currency);
  document.getElementById('planStopPct').textContent = `${stopPct.toFixed(2)}%`;
  document.getElementById('planStopRule').textContent = sigField(sig, 'stopRule') || sig.stopRule || '';

  const rr = calcRR(sig);
  document.getElementById('planTarget1').textContent = `${fmtCurrency(sig.target1, sig.currency)} / ${fmtCurrency(sig.target2, sig.currency)}`;
  document.getElementById('planRR').textContent = `${rr.toFixed(1)}R`;
  document.getElementById('planExitRule').textContent = sigField(sig, 'exitRule') || sig.exitRule || '';

  // Rule 3.1 Compliance & 20% Cap Share Sizing
  const comp = evaluateCompliance(sig);
  const { executableMax } = getMaxBuyHKD();
  const fx = sig.currency === 'USD' ? USD_HKD : 1;
  const priceHKD = Math.max(0.01, (Number(sig.price) || 1) * fx);
  const maxShares = Math.max(0, Math.floor(executableMax / priceHKD));
  const actualCostHKD = maxShares * priceHKD;
  const riskHKD = actualCostHKD * (Math.abs(stopPct) / 100);
  const riskNavPct = state.portfolio.nav > 0 ? (riskHKD / state.portfolio.nav) * 100 : 0;

  const toneCls = {
    emerald: 'bg-emerald-500/10 border-emerald-500/30',
    amber: 'bg-amber-500/10 border-amber-500/35',
    rose: 'bg-rose-500/10 border-rose-500/40'
  }[comp.tone] || 'bg-slate-800/40 border-slate-700';
  const badgeTextCls = {
    emerald: 'text-emerald-300',
    amber: 'text-amber-300',
    rose: 'text-rose-300'
  }[comp.tone] || 'text-slate-200';
  const badgeIcon = comp.tone === 'emerald' ? 'check-circle-2' : (comp.tone === 'amber' ? 'alert-triangle' : 'shield-x');

  document.getElementById('complianceCard').className = `rounded-md p-3 border flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 ${toneCls}`;
  const cbEl = document.getElementById('complianceBadge');
  cbEl.className = `inline-flex items-center gap-1 text-xs font-bold ${badgeTextCls}`;
  cbEl.innerHTML = `<i data-lucide="${badgeIcon}" class="w-4 h-4"></i>${escHtml(comp.label)}`;
  document.getElementById('complianceReason').textContent = comp.reason;
  document.getElementById('sizingDetail').textContent = t('sizing')(
    fmtHKDInt(actualCostHKD),
    maxShares.toLocaleString('en-US'),
    fmtHKDInt(riskHKD),
    riskNavPct.toFixed(2)
  );
}

// =========================================================================
// TAB 2: FUNDAMENTAL DNA (4-PETAL FROSTED RADIAL WHEEL + INSIGHT + SNAPSHOTS)
// =========================================================================
function resolveDnaScores(ctxObj) {
  const fin = ctxObj.finRec;
  if (fin && fin.dna) {
    return {
      isDeep: true,
      growth: Number(fin.dna.growth) || 50,
      moat: Number(fin.dna.moat) || 50,
      value: Number(fin.dna.value) || 50,
      health: Number(fin.dna.health) || 50
    };
  }
  const f = ctxObj.factorRec && ctxObj.factorRec.factors;
  if (f) {
    return {
      isDeep: false,
      growth: Math.round(((Number(f.momentum) || 50) * 0.4 + (Number(f.quality) || 50) * 0.6)),
      moat: Math.round(Number(f.quality) || 50),
      value: Math.round(Number(f.value) || 50),
      health: Math.round(((Number(f.low_vol) || 50) * 0.55 + (Number(f.quality) || 50) * 0.45))
    };
  }
  return { isDeep: false, growth: 55, moat: 60, value: 50, health: 58 };
}

function drawDnaPetalWheel(ctxObj) {
  const canvas = document.getElementById('dnaPetalCanvas');
  if (!canvas || !canvas.parentElement) return;
  const w = canvas.parentElement.clientWidth || 260;
  const h = canvas.parentElement.clientHeight || 230;
  if (w < 10 || h < 10) return;

  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.floor(w * dpr);
  canvas.height = Math.floor(h * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const dna = resolveDnaScores(ctxObj);
  const isZh = state.lang === 'zh';
  const cx = w / 2;
  const cy = h / 2;
  const maxR = Math.min(w, h) * 0.36;

  // Frosted concentric backdrop rings
  [0.25, 0.5, 0.75, 1.0].forEach(frac => {
    ctx.beginPath();
    ctx.arc(cx, cy, maxR * frac, 0, Math.PI * 2);
    ctx.strokeStyle = frac === 1 ? 'rgba(154,154,154,0.22)' : 'rgba(154,154,154,0.10)';
    ctx.lineWidth = 1;
    ctx.stroke();
  });

  // Diagonal frosted quadrant axes
  const petals = [
    { key: 'growth', val: dna.growth, angle: -Math.PI * 0.75, color: '#2fbf71', glow: 'rgba(47,191,113,0.45)', lbl: isZh ? '成長 Growth' : 'Growth' },
    { key: 'moat',   val: dna.moat,   angle: -Math.PI * 0.25, color: '#00b7eb', glow: 'rgba(0,183,235,0.45)',  lbl: isZh ? '護城河 Moat' : 'Moat' },
    { key: 'value',  val: dna.value,  angle:  Math.PI * 0.25, color: '#f7a600', glow: 'rgba(247,166,0,0.45)', lbl: isZh ? '估值 Value' : 'Value' },
    { key: 'health', val: dna.health, angle:  Math.PI * 0.75, color: '#d873c9', glow: 'rgba(216,115,201,0.45)', lbl: isZh ? '健康 Health' : 'Health' }
  ];

  petals.forEach(p => {
    const score = Math.max(12, Math.min(100, p.val));
    const r = (score / 100) * maxR;
    const spread = Math.PI * 0.21;
    const a1 = p.angle - spread;
    const a2 = p.angle + spread;

    const grad = ctx.createRadialGradient(cx, cy, 8, cx, cy, r);
    grad.addColorStop(0, 'rgba(27, 27, 27, 0.25)');
    grad.addColorStop(0.65, p.glow);
    grad.addColorStop(1, p.color);

    ctx.save();
    ctx.shadowColor = p.color;
    ctx.shadowBlur = 14;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, r, a1, a2);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.globalAlpha = 0.72;
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.strokeStyle = p.color;
    ctx.lineWidth = 1.6;
    ctx.stroke();
    ctx.restore();

    // Outer label + score
    const lx = cx + Math.cos(p.angle) * (maxR + 19);
    const ly = cy + Math.sin(p.angle) * (maxR + 16);
    ctx.font = 'bold 10px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = '#ededed';
    ctx.textAlign = Math.cos(p.angle) < 0 ? 'right' : 'left';
    ctx.fillText(`${p.lbl}`, lx, ly - 2);
    ctx.fillStyle = p.color;
    ctx.font = 'bold 11px ui-monospace, monospace';
    ctx.fillText(`${Math.round(p.val)}/100`, lx, ly + 11);
  });

  // Frosted center medallion with overall DNA average
  const avg = Math.round((dna.growth + dna.moat + dna.value + dna.health) / 4);
  ctx.beginPath();
  ctx.arc(cx, cy, 24, 0, Math.PI * 2);
  ctx.fillStyle = 'rgba(0, 0, 0, 0.92)';
  ctx.fill();
  ctx.strokeStyle = 'rgba(154, 154, 154, 0.35)';
  ctx.lineWidth = 1.4;
  ctx.stroke();

  ctx.textAlign = 'center';
  ctx.fillStyle = '#9a9a9a';
  ctx.font = 'bold 8px ui-monospace, monospace';
  ctx.fillText('DNA', cx, cy - 5);
  ctx.fillStyle = avg >= 70 ? '#2fbf71' : (avg >= 50 ? '#6fd3f7' : '#ffcf3f');
  ctx.font = 'bold 14px ui-monospace, monospace';
  ctx.fillText(String(avg), cx, cy + 10);
}

function renderDnaTab(ctxObj) {
  const isZh = state.lang === 'zh';
  const fin = ctxObj.finRec;
  const dna = resolveDnaScores(ctxObj);

  document.getElementById('dnaCurrencyPill').textContent = (fin && fin.currency) || ctxObj.currency || 'USD';
  document.getElementById('dnaDataStatus').textContent = dna.isDeep
    ? (isZh ? `深度財報引擎更新: ${state.financialsUpdatedAt || 'LIVE'}` : `Deep Financials: ${state.financialsUpdatedAt || 'LIVE'}`)
    : (isZh ? '多因子預估模式（待 financials_deep.json 更新）' : 'Factor Proxy Mode (run financials_engine.py for full 5Y data)');

  drawDnaPetalWheel(ctxObj);

  const pillars = [
    { key: 'growth', val: dna.growth, title: isZh ? '成長動力 Growth' : 'Growth', cls: 'text-emerald-300 border-emerald-500/30 bg-emerald-950/15' },
    { key: 'moat',   val: dna.moat,   title: isZh ? '盈利護城河 Moat' : 'Moat',   cls: 'text-cyan-300 border-cyan-500/30 bg-cyan-950/15' },
    { key: 'value',  val: dna.value,  title: isZh ? '估值安全邊際 Value' : 'Value', cls: 'text-amber-300 border-amber-500/30 bg-amber-950/15' },
    { key: 'health', val: dna.health, title: isZh ? '財務健康 Health' : 'Health', cls: 'text-indigo-300 border-indigo-500/30 bg-indigo-950/15' }
  ];
  document.getElementById('dnaKpiGrid').innerHTML = pillars.map(p => `
    <div class="rounded-md p-2 border ${p.cls}">
      <div class="text-[10px] opacity-80 truncate">${escHtml(p.title)}</div>
      <div class="mt-0.5 flex items-baseline justify-between font-mono tabular-nums">
        <span class="text-lg font-extrabold">${Math.round(p.val)}</span>
        <span class="text-[10px] opacity-70">/100</span>
      </div>
    </div>`).join('');

  const insight = (fin && (isZh ? fin.insight_zh : fin.insight_en))
    || (isZh
      ? `${ctxObj.name_zh || ctxObj.name} 目前顯示成長 ${dna.growth}、護城河 ${dna.moat}、估值 ${dna.value}、財務健康 ${dna.health}。運行 financials_engine.py 後將載入完整 5 年財報與 AI 深度點評。`
      : `${ctxObj.name} profiles at Growth ${dna.growth}, Moat ${dna.moat}, Value ${dna.value}, Health ${dna.health}. Full 5Y financial audit and commentary auto-populate from data/financials_deep.json.`);
  document.getElementById('dnaInsightText').textContent = insight;

  // Consensus Snapshot Card
  const an = fin && fin.analyst;
  const consEl = document.getElementById('dnaConsensusSummary');
  if (an && (an.target_mean != null || an.opinions > 0)) {
    const up = an.upside_pct;
    const upStr = up != null ? `${up >= 0 ? '+' : ''}${Number(up).toFixed(1)}%` : '--';
    const upCls = up != null && up >= 0 ? 'text-emerald-400' : 'text-rose-400';
    consEl.innerHTML = `
      <div class="flex items-center justify-between text-[10px] uppercase tracking-wider text-slate-400">
        <span class="font-semibold">${isZh ? '華爾街目標價共識' : 'Wall St. Consensus'}</span>
        <button type="button" onclick="switchTerminalTab('analyst')" class="text-cyan-400 hover:text-cyan-300 cursor-pointer font-mono">${isZh ? '展開 →' : 'Full →'}</button>
      </div>
      <div class="flex items-baseline justify-between font-mono tabular-nums">
        <span class="text-sm font-bold text-white">${an.target_mean != null ? fmtCurrency(an.target_mean, fin.currency || ctxObj.currency) : '--'}</span>
        <span class="text-xs font-bold ${upCls}">${upStr} ${isZh ? '潛在空間' : 'upside'}</span>
      </div>
      <div class="text-[11px] text-slate-400 font-mono">
        ${escHtml((an.key || 'hold').replace('_', ' ').toUpperCase())} &bull; ${an.opinions || 0} ${isZh ? '位分析師' : 'analysts'} &bull; Low ${an.target_low != null ? fmtNum(an.target_low, 1) : '--'} / High ${an.target_high != null ? fmtNum(an.target_high, 1) : '--'}
      </div>`;
  } else {
    consEl.innerHTML = `<div class="text-[10px] uppercase tracking-wider text-slate-400 font-semibold">${isZh ? '華爾街目標價共識' : 'Wall St. Consensus'}</div>
      <div class="text-xs text-slate-500 py-1">${isZh ? '暫無分析師目標價數據' : 'Analyst consensus pending deep financials feed'}</div>`;
  }

  // Last 4Q Surprises Snapshot Card
  const surp = (fin && Array.isArray(fin.surprises)) ? fin.surprises : [];
  const surpEl = document.getElementById('dnaSurprisesSummary');
  if (surp.length > 0) {
    const beats = surp.filter(s => (Number(s.surprise_pct) || 0) >= 0).length;
    surpEl.innerHTML = `
      <div class="flex items-center justify-between text-[10px] uppercase tracking-wider text-slate-400">
        <span class="font-semibold">${isZh ? '近 4 季業績驚喜' : 'Last 4Q EPS Surprises'}</span>
        <span class="font-mono text-emerald-300 font-bold">${beats}/${surp.length} BEAT</span>
      </div>
      <div class="grid grid-cols-4 gap-1 font-mono text-[10px] tabular-nums">
        ${surp.slice(-4).map(q => {
          const sp = Number(q.surprise_pct);
          const ok = !Number.isNaN(sp) && sp >= 0;
          return `<div class="p-1 rounded bg-[#000000] border border-slate-800 text-center">
            <div class="text-[9px] text-slate-500">${escHtml(q.period)}</div>
            <div class="font-bold ${ok ? 'text-emerald-400' : 'text-rose-400'}">${Number.isNaN(sp) ? '--' : (sp >= 0 ? '+' : '') + sp.toFixed(1) + '%'}</div>
          </div>`;
        }).join('')}
      </div>`;
  } else {
    surpEl.innerHTML = `<div class="text-[10px] uppercase tracking-wider text-slate-400 font-semibold">${isZh ? '近 4 季業績驚喜' : 'Last 4Q EPS Surprises'}</div>
      <div class="text-xs text-slate-500 py-1">${isZh ? '暫無歷史 EPS 預期驚喜記錄' : 'EPS surprise history unavailable for this ticker'}</div>`;
  }

  // News & Reddit Buzz Summary inside DNA tab
  const newsEl = document.getElementById('dnaNewsSummary');
  const newsArr = Array.isArray(ctxObj.news) ? ctxObj.news : [];
  const hasBuzz = ctxObj.reddit_buzz && ctxObj.reddit_buzz.rank;
  if (newsArr.length > 0 || hasBuzz) {
    newsEl.classList.remove('hidden');
    newsEl.innerHTML = `
      <div class="flex items-center justify-between text-[10px] uppercase tracking-wider font-semibold text-slate-400 mb-1.5">
        <span>${isZh ? '催化新聞與社群熱度' : 'Catalyst News & Social Buzz'}</span>
        ${hasBuzz ? `<span class="font-mono text-amber-300">Reddit #${ctxObj.reddit_buzz.rank} (${ctxObj.reddit_buzz.mentions}m)</span>` : ''}
      </div>
      <div class="space-y-1">
        ${newsArr.slice(0, 3).map(n => `
          <a href="${escHtml(n.link || '#')}" target="_blank" rel="noopener noreferrer" class="flex items-center justify-between gap-2 text-xs text-slate-300 hover:text-cyan-300 transition">
            <span class="truncate">&bull; ${escHtml(n.title)}</span>
            <span class="text-[10px] font-mono text-slate-500 shrink-0">${escHtml(n.source || '')}</span>
          </a>`).join('') || `<div class="text-xs text-slate-400">${isZh ? '社群討論升溫中' : 'Active Reddit sentiment detected'}</div>`}
      </div>`;
  } else {
    newsEl.classList.add('hidden');
  }
}

// =========================================================================
// TAB 3: FINANCIAL STATEMENTS (5Y ANNUAL / 5Q QUARTERLY + ECHARTS 5)
// =========================================================================
function renderFinancialsTab(ctxObj) {
  const isZh = state.lang === 'zh';
  const fin = ctxObj.finRec;
  const stmt = state.finStmt;     // income | balance | cashflow
  const period = state.finPeriod; // annual | quarterly
  const ccy = (fin && fin.currency) || ctxObj.currency || 'USD';

  document.getElementById('finCurrencyBadge').textContent = `${isZh ? '財報貨幣' : 'Currency'}: ${ccy}`;

  const rows = (fin && fin[stmt] && Array.isArray(fin[stmt][period])) ? fin[stmt][period] : [];
  const chartEl = document.getElementById('finChart');
  const emptyEl = document.getElementById('finEmptyState');
  const hlEl = document.getElementById('finHighlightStrip');
  const thead = document.getElementById('finTableHead');
  const tbody = document.getElementById('finTableBody');

  if (!rows.length) {
    chartEl.classList.add('hidden');
    emptyEl.classList.remove('hidden');
    emptyEl.innerHTML = isZh
      ? `<div class="font-semibold text-slate-300 mb-1">暫無 ${escHtml(ctxObj.ticker)} 的${period === 'annual' ? '年報' : '季報'}數據</div><div class="text-slate-500">請執行 <code class="text-cyan-300">python financials_engine.py</code> 生成 <code>data/financials_deep.json</code>，或切換另一期數。</div>`
      : `<div class="font-semibold text-slate-300 mb-1">No ${period} ${stmt} data available for ${escHtml(ctxObj.ticker)}</div><div class="text-slate-500">Run <code class="text-cyan-300">python financials_engine.py</code> to populate <code>data/financials_deep.json</code>, or toggle Annual / Quarterly.</div>`;
    hlEl.innerHTML = '';
    thead.innerHTML = '';
    tbody.innerHTML = '';
    return;
  }

  chartEl.classList.remove('hidden');
  emptyEl.classList.add('hidden');
  const latest = rows[rows.length - 1];
  const periods = rows.map(r => r.period);

  // Highlight strip & chart config by statement type
  let hlCards = [];
  let tableRows = [];
  let series = [];
  let yAxisRightName = '%';

  if (stmt === 'income') {
    hlCards = [
      { lbl: isZh ? '最新營收' : 'Revenue', val: fmtCompact(latest.revenue, ccy), tone: 'text-white' },
      { lbl: isZh ? '營收同比' : 'Rev YoY', val: latest.rev_yoy_pct != null ? `${latest.rev_yoy_pct >= 0 ? '+' : ''}${latest.rev_yoy_pct}%` : '--', tone: (latest.rev_yoy_pct || 0) >= 0 ? 'text-emerald-400' : 'text-rose-400' },
      { lbl: isZh ? '毛利率' : 'Gross Margin', val: fmtNum(latest.gross_margin_pct, 1, '%'), tone: 'text-cyan-300' },
      { lbl: isZh ? '淨利率' : 'Net Margin', val: fmtNum(latest.net_margin_pct, 1, '%'), tone: (latest.net_margin_pct || 0) >= 0 ? 'text-emerald-300' : 'text-rose-300' }
    ];
    series = [
      { name: isZh ? '營收' : 'Revenue', type: 'bar', data: rows.map(r => r.revenue), itemStyle: { color: '#00b7eb', borderRadius: [3, 3, 0, 0] } },
      { name: isZh ? '毛利' : 'Gross Profit', type: 'bar', data: rows.map(r => r.gross_profit), itemStyle: { color: '#00b7eb', borderRadius: [3, 3, 0, 0] } },
      { name: isZh ? '淨利潤' : 'Net Income', type: 'bar', data: rows.map(r => r.net_income), itemStyle: { color: '#2fbf71', borderRadius: [3, 3, 0, 0] } },
      { name: isZh ? '營收 YoY%' : 'Rev YoY %', type: 'line', yAxisIndex: 1, smooth: true, data: rows.map(r => r.rev_yoy_pct), lineStyle: { color: '#f7a600', width: 2 }, itemStyle: { color: '#f7a600' } }
    ];
    tableRows = [
      { lbl: isZh ? '營業收入' : 'Revenue', fn: r => fmtCompact(r.revenue, ccy) },
      { lbl: isZh ? '毛利' : 'Gross Profit', fn: r => fmtCompact(r.gross_profit, ccy) },
      { lbl: isZh ? '營業利潤' : 'Operating Inc', fn: r => fmtCompact(r.op_income, ccy) },
      { lbl: isZh ? '淨利潤' : 'Net Income', fn: r => fmtCompact(r.net_income, ccy) },
      { lbl: isZh ? '稀釋 EPS' : 'Diluted EPS', fn: r => fmtNum(r.eps, 2) },
      { lbl: isZh ? '毛利率 %' : 'Gross Margin', fn: r => fmtNum(r.gross_margin_pct, 1, '%') },
      { lbl: isZh ? '淨利率 %' : 'Net Margin', fn: r => fmtNum(r.net_margin_pct, 1, '%') },
      { lbl: isZh ? '營收 YoY%' : 'Rev YoY %', fn: r => r.rev_yoy_pct != null ? `${r.rev_yoy_pct >= 0 ? '+' : ''}${r.rev_yoy_pct}%` : '--' }
    ];
  } else if (stmt === 'balance') {
    hlCards = [
      { lbl: isZh ? '總資產' : 'Total Assets', val: fmtCompact(latest.total_assets, ccy), tone: 'text-white' },
      { lbl: isZh ? '現金及短投' : 'Cash & ST Inv', val: fmtCompact(latest.cash, ccy), tone: 'text-emerald-300' },
      { lbl: isZh ? '總負債' : 'Total Debt', val: fmtCompact(latest.total_debt, ccy), tone: 'text-rose-300' },
      { lbl: isZh ? '資產負債率' : 'Debt / Assets', val: fmtNum(latest.debt_to_asset_pct, 1, '%'), tone: (latest.debt_to_asset_pct || 50) <= 60 ? 'text-cyan-300' : 'text-amber-300' }
    ];
    series = [
      { name: isZh ? '總資產' : 'Assets', type: 'bar', data: rows.map(r => r.total_assets), itemStyle: { color: '#00b7eb', borderRadius: [3, 3, 0, 0] } },
      { name: isZh ? '總負債' : 'Liabilities', type: 'bar', data: rows.map(r => r.total_liab), itemStyle: { color: '#ff4d42', borderRadius: [3, 3, 0, 0] } },
      { name: isZh ? '股東權益' : 'Equity', type: 'bar', data: rows.map(r => r.equity), itemStyle: { color: '#2fbf71', borderRadius: [3, 3, 0, 0] } },
      { name: isZh ? '負債率 %' : 'Liab/Assets %', type: 'line', yAxisIndex: 1, smooth: true, data: rows.map(r => r.debt_to_asset_pct), lineStyle: { color: '#f7a600', width: 2 }, itemStyle: { color: '#f7a600' } }
    ];
    tableRows = [
      { lbl: isZh ? '總資產' : 'Total Assets', fn: r => fmtCompact(r.total_assets, ccy) },
      { lbl: isZh ? '流動資產' : 'Current Assets', fn: r => fmtCompact(r.current_assets, ccy) },
      { lbl: isZh ? '現金儲備' : 'Cash & Equiv', fn: r => fmtCompact(r.cash, ccy) },
      { lbl: isZh ? '總負債' : 'Total Liab', fn: r => fmtCompact(r.total_liab, ccy) },
      { lbl: isZh ? '有息總債務' : 'Total Debt', fn: r => fmtCompact(r.total_debt, ccy) },
      { lbl: isZh ? '股東權益' : 'Equity', fn: r => fmtCompact(r.equity, ccy) },
      { lbl: isZh ? '流動比率' : 'Current Ratio', fn: r => fmtNum(r.current_ratio, 2, 'x') },
      { lbl: isZh ? '負債率 %' : 'Liab/Asset %', fn: r => fmtNum(r.debt_to_asset_pct, 1, '%') }
    ];
  } else {
    hlCards = [
      { lbl: isZh ? '經營現金流' : 'Operating CF', val: fmtCompact(latest.op_cf, ccy), tone: (latest.op_cf || 0) >= 0 ? 'text-emerald-300' : 'text-rose-300' },
      { lbl: isZh ? '資本開支' : 'CapEx', val: fmtCompact(latest.capex, ccy), tone: 'text-amber-300' },
      { lbl: isZh ? '自由現金流' : 'Free Cash Flow', val: fmtCompact(latest.fcf, ccy), tone: (latest.fcf || 0) >= 0 ? 'text-cyan-300' : 'text-rose-300' },
      { lbl: isZh ? 'FCF 利潤率' : 'FCF Margin', val: fmtNum(latest.fcf_margin_pct, 1, '%'), tone: (latest.fcf_margin_pct || 0) >= 10 ? 'text-emerald-400' : 'text-slate-300' }
    ];
    series = [
      { name: isZh ? '經營現金流' : 'Operating CF', type: 'bar', data: rows.map(r => r.op_cf), itemStyle: { color: '#2fbf71', borderRadius: [3, 3, 0, 0] } },
      { name: isZh ? '投資現金流' : 'Investing CF', type: 'bar', data: rows.map(r => r.inv_cf), itemStyle: { color: '#f7a600', borderRadius: [3, 3, 0, 0] } },
      { name: isZh ? '籌資現金流' : 'Financing CF', type: 'bar', data: rows.map(r => r.fin_cf), itemStyle: { color: '#d873c9', borderRadius: [3, 3, 0, 0] } },
      { name: 'FCF', type: 'line', smooth: true, data: rows.map(r => r.fcf), lineStyle: { color: '#00b7eb', width: 2.5 }, itemStyle: { color: '#00b7eb' } }
    ];
    yAxisRightName = '';
    tableRows = [
      { lbl: isZh ? '經營現金流' : 'Operating CF', fn: r => fmtCompact(r.op_cf, ccy) },
      { lbl: isZh ? '投資現金流' : 'Investing CF', fn: r => fmtCompact(r.inv_cf, ccy) },
      { lbl: isZh ? '籌資現金流' : 'Financing CF', fn: r => fmtCompact(r.fin_cf, ccy) },
      { lbl: isZh ? '資本開支 CapEx' : 'CapEx', fn: r => fmtCompact(r.capex, ccy) },
      { lbl: isZh ? '自由現金流 FCF' : 'Free Cash Flow', fn: r => fmtCompact(r.fcf, ccy) },
      { lbl: isZh ? 'FCF 利潤率 %' : 'FCF Margin', fn: r => fmtNum(r.fcf_margin_pct, 1, '%') }
    ];
  }

  hlEl.innerHTML = hlCards.map(c => `
    <div class="subcard rounded-md p-2">
      <div class="text-[10px] text-slate-400 truncate">${escHtml(c.lbl)}</div>
      <div class="text-xs sm:text-sm font-bold font-mono tabular-nums mt-0.5 ${c.tone}">${escHtml(c.val)}</div>
    </div>`).join('');

  const chart = getOrInitEchart('finChart');
  if (chart) {
    chart.setOption({
      backgroundColor: '#000000',
      tooltip: {
        trigger: 'axis',
        backgroundColor: 'rgba(16,16,16,0.96)',
        borderColor: 'rgba(0,183,235,0.45)',
        textStyle: { color: '#ededed', fontSize: 11, fontFamily: 'ui-monospace, monospace' },
        valueFormatter: (v) => v == null ? '--' : (Math.abs(v) > 5000 ? fmtCompact(v, ccy) : `${Number(v).toFixed(1)}%`)
      },
      legend: { top: 4, textStyle: { color: '#9a9a9a', fontSize: 10 }, itemWidth: 10, itemHeight: 8 },
      grid: { left: 54, right: yAxisRightName ? 42 : 16, top: 34, bottom: 26 },
      xAxis: { type: 'category', data: periods, axisLine: { lineStyle: { color: '#3a3a3a' } }, axisLabel: { color: '#9a9a9a', fontSize: 10, fontFamily: 'ui-monospace, monospace' } },
      yAxis: [
        { type: 'value', axisLabel: { color: '#6f6f6f', fontSize: 10, formatter: v => fmtCompact(v) }, splitLine: { lineStyle: { color: 'rgba(31,31,31,0.5)' } } },
        ...(yAxisRightName ? [{ type: 'value', axisLabel: { color: '#f7a600', fontSize: 10, formatter: '{value}%' }, splitLine: { show: false } }] : [])
      ],
      series
    }, true);
    chart.resize();
  }

  thead.innerHTML = `<tr><th class="py-1.5 px-2.5">${isZh ? '財務項目' : 'Line Item'}</th>${periods.map(p => `<th class="py-1.5 px-2 text-right">${escHtml(p)}</th>`).join('')}</tr>`;
  tbody.innerHTML = tableRows.map(tr => `
    <tr class="hover:bg-slate-800/35">
      <td class="py-1.5 px-2.5 text-slate-300 font-sans font-medium whitespace-nowrap">${escHtml(tr.lbl)}</td>
      ${rows.map(r => `<td class="py-1.5 px-2 text-right whitespace-nowrap">${escHtml(tr.fn(r))}</td>`).join('')}
    </tr>`).join('');
}

// =========================================================================
// TAB 4: KEY RATIOS (17 METRICS WITH (i) TOOLTIPS + PEER MEDIAN + 6-FACTOR)
// =========================================================================
function formatRatioVal(key, val, ccy) {
  if (val == null || Number.isNaN(Number(val))) return '--';
  const meta = RATIO_META[key];
  if (!meta) return String(val);
  if (meta.unit === 'cap') return fmtCompact(val, ccy);
  if (meta.unit === '%') return `${Number(val).toFixed(1)}%`;
  return `${Number(val).toFixed(2)}x`;
}

function showRatioInfo(key) {
  const meta = RATIO_META[key];
  if (!meta) return;
  const isZh = state.lang === 'zh';
  document.getElementById('ratioInfoTitle').textContent = isZh ? meta.label_zh : meta.label_en;
  document.getElementById('ratioInfoDesc').textContent = isZh ? meta.desc_zh : meta.desc_en;
  document.getElementById('ratioInfoBanner').classList.remove('hidden');
}

function computeRegionPeerMedians(region) {
  const keys = ['forward_pe', 'pb', 'roe_pct', 'gross_margin_pct'];
  const buckets = { forward_pe: [], pb: [], roe_pct: [], gross_margin_pct: [] };

  const allTickers = Object.keys(state.financialsMap);
  if (allTickers.length > 0) {
    for (const tk of allTickers) {
      const reg = tk.endsWith('.HK') ? 'HK' : 'US';
      if (reg !== region) continue;
      const r = state.financialsMap[tk]?.ratios || {};
      for (const k of keys) {
        if (r[k] != null && Number.isFinite(Number(r[k]))) buckets[k].push(Number(r[k]));
      }
    }
  } else {
    for (const s of state.factorsList) {
      if (s.region !== region || !s.fundamentals) continue;
      for (const k of ['forward_pe', 'roe_pct', 'gross_margin_pct']) {
        if (s.fundamentals[k] != null) buckets[k].push(Number(s.fundamentals[k]));
      }
    }
  }

  const out = {};
  for (const k of keys) {
    const arr = buckets[k].sort((a, b) => a - b);
    if (!arr.length) { out[k] = null; continue; }
    const mid = Math.floor(arr.length / 2);
    out[k] = arr.length % 2 ? arr[mid] : (arr[mid - 1] + arr[mid]) / 2;
  }
  return out;
}

function renderValuationTab(ctxObj) {
  const isZh = state.lang === 'zh';
  const fin = ctxObj.finRec;
  const ccy = (fin && fin.currency) || ctxObj.currency || 'USD';
  const ratios = { ...(fin && fin.ratios ? fin.ratios : {}) };

  // Overlay factors.json fundamentals if deep financials not yet generated
  if (ctxObj.factorRec && ctxObj.factorRec.fundamentals) {
    const fu = ctxObj.factorRec.fundamentals;
    for (const k of ['rev_growth_pct', 'gross_margin_pct', 'roe_pct', 'forward_pe']) {
      if (ratios[k] == null && fu[k] != null) ratios[k] = fu[k];
    }
  }

  const groups = [
    { id: 'val',    title: isZh ? '估值倍數 Valuation Multiples' : 'Valuation Multiples', keys: ['trailing_pe', 'forward_pe', 'pb', 'ps', 'ev_ebitda', 'peg', 'div_yield_pct', 'market_cap'] },
    { id: 'profit', title: isZh ? '盈利能力 Profitability & Moat' : 'Profitability & Moat', keys: ['roe_pct', 'roa_pct', 'gross_margin_pct', 'op_margin_pct', 'net_margin_pct'] },
    { id: 'growth', title: isZh ? '成長動能 Growth & Solvency' : 'Growth & Balance Health', keys: ['rev_growth_pct', 'earn_growth_pct', 'current_ratio', 'debt_to_equity'] }
  ];

  const gridEl = document.getElementById('ratioGroupsGrid');
  gridEl.innerHTML = groups.map(g => `
    <div class="space-y-1.5">
      <div class="text-[10px] font-bold uppercase tracking-wider text-slate-400">${escHtml(g.title)}</div>
      <div class="grid grid-cols-2 sm:grid-cols-4 gap-2">
        ${g.keys.map(k => {
          const m = RATIO_META[k];
          const v = ratios[k];
          const disp = formatRatioVal(k, v, ccy);
          return `<div class="subcard rounded-md p-2 flex flex-col justify-between">
            <div class="flex items-center justify-between gap-1">
              <span class="text-[10px] text-slate-400 truncate">${escHtml(isZh ? m.label_zh : m.label_en)}</span>
              <button type="button" data-ratio-info="${k}" class="ratio-info-btn w-4 h-4 rounded-full bg-slate-800/90 hover:bg-cyan-500/25 text-slate-400 hover:text-cyan-300 text-[9px] font-mono font-bold flex items-center justify-center shrink-0 cursor-pointer" title="Click for formula">i</button>
            </div>
            <div class="text-xs sm:text-sm font-bold font-mono tabular-nums text-white mt-1">${escHtml(disp)}</div>
          </div>`;
        }).join('')}
      </div>
    </div>`).join('');

  gridEl.querySelectorAll('.ratio-info-btn').forEach(btn => {
    btn.addEventListener('click', () => showRatioInfo(btn.dataset.ratioInfo));
  });

  // Regional Peer Median Comparison
  const peers = computeRegionPeerMedians(ctxObj.region || 'US');
  const peerSpecs = [
    { key: 'forward_pe', lowerBetter: true },
    { key: 'pb', lowerBetter: true },
    { key: 'roe_pct', lowerBetter: false },
    { key: 'gross_margin_pct', lowerBetter: false }
  ];
  document.getElementById('peerComparisonGrid').innerHTML = peerSpecs.map(sp => {
    const m = RATIO_META[sp.key];
    const sv = ratios[sp.key];
    const mv = peers[sp.key];
    let diffTag = `<span class="text-slate-500">--</span>`;
    if (sv != null && mv != null) {
      const better = sp.lowerBetter ? sv <= mv : sv >= mv;
      diffTag = `<span class="${better ? 'text-emerald-400' : 'text-amber-400'} font-bold">${better ? (isZh ? '優於中位' : 'BEATS MED') : (isZh ? '高於/弱於中位' : 'LAGS MED')}</span>`;
    }
    return `<div class="subcard rounded-md p-2 text-[11px] font-mono tabular-nums">
      <div class="text-[10px] font-sans text-slate-400 truncate">${escHtml(isZh ? m.label_zh : m.label_en)}</div>
      <div class="flex items-baseline justify-between mt-1">
        <span class="font-bold text-white">${escHtml(formatRatioVal(sp.key, sv, ccy))}</span>
        <span class="text-[10px] text-slate-400">${isZh ? '中位' : 'Med'} ${escHtml(formatRatioVal(sp.key, mv, ccy))}</span>
      </div>
      <div class="text-[9px] mt-0.5">${diffTag}</div>
    </div>`;
  }).join('');

  // 6-Factor Percentile Matrix (ECharts Horizontal Bar vs 50 Median)
  const fRec = ctxObj.factorRec;
  const autoBadge = document.getElementById('factorAutoScoreBadge');
  autoBadge.textContent = fRec
    ? `Autopilot: ${Number(fRec.autopilot_score).toFixed(1)} (${fRec.quality_grade})`
    : `Autopilot: --`;

  const chart = getOrInitEchart('factorMatrixChart');
  if (chart) {
    const fObj = (fRec && fRec.factors) ? fRec.factors : { momentum: 50, trend: 50, low_vol: 50, volume: 50, quality: 50, value: 50 };
    const fKeys = ['quality', 'value', 'momentum', 'trend', 'low_vol', 'volume'];
    const labels = fKeys.map(k => t('factors')[k] || k);
    const vals = fKeys.map(k => Number(fObj[k]) || 50);

    chart.setOption({
      backgroundColor: '#000000',
      tooltip: {
        trigger: 'axis', axisPointer: { type: 'shadow' },
        backgroundColor: 'rgba(16,16,16,0.96)', borderColor: 'rgba(0,183,235,0.45)',
        textStyle: { color: '#ededed', fontSize: 11, fontFamily: 'ui-monospace, monospace' }
      },
      grid: { left: 82, right: 26, top: 14, bottom: 24 },
      xAxis: { type: 'value', min: 0, max: 100, axisLabel: { color: '#6f6f6f', fontSize: 10 }, splitLine: { lineStyle: { color: 'rgba(31,31,31,0.5)' } } },
      yAxis: { type: 'category', inverse: true, data: labels, axisLine: { lineStyle: { color: '#3a3a3a' } }, axisLabel: { color: '#c9c9c9', fontSize: 10 } },
      series: [{
        type: 'bar',
        barWidth: 14,
        data: vals.map(v => ({
          value: v,
          itemStyle: { color: v >= 70 ? '#2fbf71' : (v >= 45 ? '#00b7eb' : '#ff4d42'), borderRadius: [0, 3, 3, 0] }
        })),
        label: { show: true, position: 'right', color: '#ededed', fontSize: 10, fontFamily: 'ui-monospace, monospace', formatter: '{c}' },
        markLine: { silent: true, symbol: 'none', lineStyle: { type: 'dashed', color: '#f7a600' }, data: [{ xAxis: 50 }] }
      }]
    }, true);
    chart.resize();
  }
}

// =========================================================================
// TAB 5: WALL ST. ANALYST CONSENSUS & 4Q EARNINGS SURPRISES
// =========================================================================
function renderAnalystTab(ctxObj) {
  const isZh = state.lang === 'zh';
  const fin = ctxObj.finRec;
  const an = (fin && fin.analyst) || {};
  const ccy = (fin && fin.currency) || ctxObj.currency || 'USD';
  const spot = Number(ctxObj.price) || 0;

  const keyRaw = (an.key || 'N/A').replace(/_/g, ' ').toUpperCase();
  const badge = document.getElementById('analystConsensusBadge');
  badge.textContent = keyRaw;
  const isBuy = keyRaw.includes('BUY');
  const isSell = keyRaw.includes('SELL') || keyRaw.includes('UNDERPERFORM');
  badge.className = `px-2.5 py-1 rounded-md text-xs font-bold uppercase tracking-wider border ${isBuy ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40' : (isSell ? 'bg-rose-500/15 text-rose-300 border-rose-500/40' : 'bg-amber-500/15 text-amber-300 border-amber-500/40')}`;

  document.getElementById('analystOpinionsText').textContent = isZh
    ? `${an.opinions || 0} 位華爾街分析師覆蓋`
    : `${an.opinions || 0} Wall Street analyst opinions`;

  const upBadge = document.getElementById('analystUpsideBadge');
  if (an.upside_pct != null) {
    const up = Number(an.upside_pct);
    upBadge.textContent = `${up >= 0 ? '+' : ''}${up.toFixed(1)}% ${isZh ? '目標空間' : 'Upside'}`;
    upBadge.className = `px-2.5 py-1 rounded-md text-xs font-mono font-bold border ${up >= 0 ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/35' : 'bg-rose-500/15 text-rose-300 border-rose-500/35'}`;
  } else {
    upBadge.textContent = '--';
    upBadge.className = 'px-2.5 py-1 rounded-md text-xs font-mono font-bold bg-slate-800 text-slate-400 border border-slate-700';
  }

  // Target Low -> Spot -> Target Mean -> Target High Gauge
  const gaugeEl = document.getElementById('analystTargetGauge');
  if (an.target_low != null && an.target_high != null && an.target_high > an.target_low) {
    const lo = Math.min(an.target_low, spot || an.target_low);
    const hi = Math.max(an.target_high, spot || an.target_high);
    const span = Math.max(0.01, hi - lo);
    const pct = (v) => Math.max(2, Math.min(98, ((v - lo) / span) * 100));
    const spotPct = pct(spot);
    const meanPct = an.target_mean != null ? pct(an.target_mean) : 50;
    gaugeEl.innerHTML = `
      <div class="flex items-center justify-between text-[11px] font-mono tabular-nums">
        <span class="text-rose-300">${isZh ? '最低目標' : 'Low'}: ${fmtCurrency(an.target_low, ccy)}</span>
        <span class="text-cyan-300 font-bold">${isZh ? '平均目標' : 'Mean'}: ${fmtCurrency(an.target_mean, ccy)}</span>
        <span class="text-emerald-300">${isZh ? '最高目標' : 'High'}: ${fmtCurrency(an.target_high, ccy)}</span>
      </div>
      <div class="relative h-3 rounded-full bg-slate-800 overflow-visible my-2">
        <div class="absolute inset-y-0 rounded-full bg-gradient-to-r from-rose-500/50 via-cyan-500/60 to-emerald-500/60" style="left:${pct(an.target_low)}%;right:${100 - pct(an.target_high)}%"></div>
        <div class="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3 h-3 rounded-full bg-cyan-300 border-2 border-[#101010] shadow" style="left:${meanPct}%" title="Target Mean"></div>
        <div class="absolute -top-1 -translate-x-1/2 w-2 h-5 rounded-sm bg-white shadow" style="left:${spotPct}%" title="Current Spot"></div>
      </div>
      <div class="flex items-center justify-between text-[10px] text-slate-400 font-mono">
        <span>&#9646; ${isZh ? '白條 = 現價' : 'White Bar = Spot'} (${fmtCurrency(spot, ccy)})</span>
        <span>&#9679; ${isZh ? '青點 = 目標均價' : 'Cyan Dot = Consensus Mean'}</span>
      </div>`;
  } else {
    gaugeEl.innerHTML = `<div class="text-xs text-slate-500 text-center py-2">${isZh ? '暫無目標價區間（待 financials_deep.json 同步）' : 'Target price range unavailable for this ticker'}</div>`;
  }

  // Stacked Rating Distribution Bar (ECharts)
  const rChart = getOrInitEchart('analystRatingsChart');
  if (rChart) {
    const sb = Number(an.strong_buy) || 0, b = Number(an.buy) || 0, h = Number(an.hold) || 0, s = Number(an.sell) || 0, ss = Number(an.strong_sell) || 0;
    const total = sb + b + h + s + ss;
    rChart.setOption({
      backgroundColor: 'transparent',
      tooltip: { trigger: 'axis', axisPointer: { type: 'none' }, backgroundColor: 'rgba(16,16,16,0.96)', borderColor: 'rgba(0,183,235,0.45)', textStyle: { color: '#ededed', fontSize: 11 } },
      legend: { bottom: 0, textStyle: { color: '#9a9a9a', fontSize: 10 }, itemWidth: 10, itemHeight: 8 },
      grid: { left: 6, right: 6, top: 8, bottom: 32 },
      xAxis: { type: 'value', max: Math.max(1, total), show: false },
      yAxis: { type: 'category', data: ['Ratings'], show: false },
      series: [
        { name: isZh ? '強力買入' : 'Strong Buy', type: 'bar', stack: 'tot', barWidth: 22, data: [sb], itemStyle: { color: '#2fbf71' }, label: { show: sb > 0, color: '#000000', fontWeight: 'bold', fontSize: 10 } },
        { name: isZh ? '買入' : 'Buy', type: 'bar', stack: 'tot', data: [b], itemStyle: { color: '#2fbf71' }, label: { show: b > 0, color: '#000000', fontWeight: 'bold', fontSize: 10 } },
        { name: isZh ? '持有' : 'Hold', type: 'bar', stack: 'tot', data: [h], itemStyle: { color: '#f7a600' }, label: { show: h > 0, color: '#000000', fontWeight: 'bold', fontSize: 10 } },
        { name: isZh ? '賣出' : 'Sell', type: 'bar', stack: 'tot', data: [s], itemStyle: { color: '#ff4d42' }, label: { show: s > 0, color: '#000000', fontWeight: 'bold', fontSize: 10 } },
        { name: isZh ? '強力賣出' : 'Strong Sell', type: 'bar', stack: 'tot', data: [ss], itemStyle: { color: '#e53224' }, label: { show: ss > 0, color: '#ffffff', fontWeight: 'bold', fontSize: 10 } }
      ]
    }, true);
    rChart.resize();
  }

  // Last 4Q EPS Surprises Chart + Table
  const surp = (fin && Array.isArray(fin.surprises)) ? fin.surprises : [];
  const sChart = getOrInitEchart('analystSurprisesChart');
  const tbody = document.getElementById('analystSurprisesBody');

  if (!surp.length) {
    if (sChart) sChart.clear();
    tbody.innerHTML = `<tr><td colspan="5" class="py-6 text-center text-slate-500 font-sans">${isZh ? '暫無近 4 季 EPS 驚喜數據' : 'No reported EPS surprise history available'}</td></tr>`;
    return;
  }

  if (sChart) {
    sChart.setOption({
      backgroundColor: '#000000',
      tooltip: { trigger: 'axis', backgroundColor: 'rgba(16,16,16,0.96)', borderColor: 'rgba(0,183,235,0.45)', textStyle: { color: '#ededed', fontSize: 11, fontFamily: 'ui-monospace, monospace' } },
      legend: { top: 4, textStyle: { color: '#9a9a9a', fontSize: 10 }, itemWidth: 10, itemHeight: 8 },
      grid: { left: 40, right: 16, top: 32, bottom: 24 },
      xAxis: { type: 'category', data: surp.map(q => q.period), axisLine: { lineStyle: { color: '#3a3a3a' } }, axisLabel: { color: '#9a9a9a', fontSize: 10 } },
      yAxis: { type: 'value', axisLabel: { color: '#6f6f6f', fontSize: 10 }, splitLine: { lineStyle: { color: 'rgba(31,31,31,0.5)' } } },
      series: [
        { name: isZh ? '市場預期 Est' : 'Estimate', type: 'bar', barGap: '15%', data: surp.map(q => q.estimate), itemStyle: { color: '#4d4d4d', borderRadius: [3, 3, 0, 0] } },
        {
          name: isZh ? '實際 Actual' : 'Actual', type: 'bar',
          data: surp.map(q => ({ value: q.actual, itemStyle: { color: (q.surprise_pct == null || q.surprise_pct >= 0) ? '#2fbf71' : '#ff4d42', borderRadius: [3, 3, 0, 0] } }))
        }
      ]
    }, true);
    sChart.resize();
  }

  tbody.innerHTML = surp.map(q => {
    const sp = q.surprise_pct;
    const beat = sp != null && sp >= 0;
    const cls = sp == null ? 'text-slate-400' : (beat ? 'text-emerald-400' : 'text-rose-400');
    return `<tr>
      <td class="py-1.5 px-2 text-slate-200 font-semibold">${escHtml(q.period)}</td>
      <td class="py-1.5 px-2 text-right text-white font-bold">${fmtNum(q.actual, 2)}</td>
      <td class="py-1.5 px-2 text-right text-slate-400">${fmtNum(q.estimate, 2)}</td>
      <td class="py-1.5 px-2 text-right ${cls}">${q.diff != null ? (q.diff >= 0 ? '+' : '') + Number(q.diff).toFixed(2) : '--'}</td>
      <td class="py-1.5 px-2 text-right font-bold ${cls}">${sp != null ? `${sp >= 0 ? '+' : ''}${Number(sp).toFixed(1)}% ${beat ? 'BEAT' : 'MISS'}` : '--'}</td>
    </tr>`;
  }).join('');
}

// =========================================================================
// TAB 6: OPTIONS FLOW, GEX CALL/PUT WALL & RULE 3.1 CONTRACT SIZING
// =========================================================================
function renderGexProfileChart(gexProfile) {
  const profile = Array.isArray(gexProfile) ? gexProfile : [];
  const gChart = getOrInitEchart('gexProfileChart');
  if (gChart && profile.length) {
    const strikes = profile.map(g => `$${g.k}`);
    gChart.setOption({
      backgroundColor: '#000000',
      tooltip: {
        trigger: 'axis', backgroundColor: 'rgba(16,16,16,0.96)', borderColor: 'rgba(0,183,235,0.45)',
        textStyle: { color: '#ededed', fontSize: 10, fontFamily: 'ui-monospace, monospace' },
        valueFormatter: v => fmtCompact(v, 'USD')
      },
      legend: { top: 4, textStyle: { color: '#9a9a9a', fontSize: 10 }, itemWidth: 10, itemHeight: 8 },
      grid: { left: 52, right: 16, top: 32, bottom: 26 },
      xAxis: { type: 'category', data: strikes, axisLabel: { color: '#9a9a9a', fontSize: 9, fontFamily: 'ui-monospace, monospace' }, axisLine: { lineStyle: { color: '#3a3a3a' } } },
      yAxis: { type: 'value', axisLabel: { color: '#6f6f6f', fontSize: 9, formatter: v => fmtCompact(v) }, splitLine: { lineStyle: { color: 'rgba(31,31,31,0.5)' } } },
      series: [
        { name: 'Call GEX', type: 'bar', stack: 'gex', data: profile.map(g => g.call_gex), itemStyle: { color: '#2fbf71' } },
        { name: 'Put GEX', type: 'bar', stack: 'gex', data: profile.map(g => g.put_gex), itemStyle: { color: '#ff4d42' } }
      ]
    }, true);
    gChart.resize();
  }
}

function renderOptionsTab(ctxObj) {
  const isZh = state.lang === 'zh';
  const wrap = document.getElementById('optionsContent');
  const ideas = ctxObj.optIdeas || [];

  if (!ideas.length) {
    const isHK = ctxObj.region === 'HK' || String(ctxObj.ticker || '').endsWith('.HK');
    const lv = ctxObj.gexLevel || null;

    // HK names: no HK options positioning data exists in this system, so no
    // gamma wall can be computed — say so plainly instead of vague copy.
    if (isHK) {
      wrap.innerHTML = `
      <div class="subcard rounded-md p-4 text-center space-y-2.5">
        <div class="inline-flex items-center justify-center w-9 h-9 rounded-full bg-amber-500/15 border border-amber-500/35 text-amber-300">
          <i data-lucide="layers" class="w-4 h-4"></i>
        </div>
        <div class="text-xs font-bold text-white">${isZh ? `${escHtml(ctxObj.ticker)} 港股暫無期權倉位數據，未能計算 gamma wall` : `${escHtml(ctxObj.ticker)}: no HK options positioning data — gamma wall unavailable`}</div>
        <p class="text-[11px] text-slate-400 max-w-md mx-auto">${isZh ? '本系統的 GEX 由美股期權鏈的持倉量與 Gamma 分佈計算，港股期權數據不在覆蓋範圍內。牛熊證街貨分佈並非期權 Gamma，本頁不會以其他數據冒充 gamma wall。' : 'GEX in this system is computed from US options-chain open interest and gamma distribution; HK options data is outside its coverage. CBBC street-flow distribution is not options gamma and is never presented here as a gamma wall.'}</p>
        <div class="pt-1">
          <a href="./options.html" class="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold bg-amber-500/15 text-amber-300 border border-amber-500/40 hover:bg-amber-500/25 transition">
            <i data-lucide="external-link" class="w-3.5 h-3.5"></i>${isZh ? '前往美股期權策略實驗室 (options.html)' : 'Open US Options Lab (options.html)'}
          </a>
        </div>
      </div>`;
      safeCreateIcons();
      return;
    }

    // US name in the GEX queue but with no strategy idea today: show the
    // dealer hedging levels that were computed for it anyway.
    if (lv) {
      const netGex = lv.net_gex != null ? Number(lv.net_gex) : null;
      const netGexTxt = netGex == null ? '--' : `${netGex >= 0 ? '+' : '−'}$${fmtCompact(Math.abs(netGex))}`;
      wrap.innerHTML = `
    <div class="flex flex-wrap items-center justify-between gap-2">
      <div>
        <div class="flex items-center gap-2 flex-wrap">
          <span class="px-2 py-0.5 rounded text-[10px] font-bold font-mono border bg-cyan-500/15 text-cyan-300 border-cyan-500/40">${isZh ? '莊家對沖位' : 'DEALER LEVELS'}</span>
          <span class="text-xs font-bold text-white">${escHtml(ctxObj.ticker)} ${isZh ? '期權莊家位（今日無策略）' : 'options dealer levels (no strategy today)'}</span>
          <span class="text-[10px] font-mono text-slate-400">Exp ${escHtml(lv.expiry || '--')} (${lv.dte} DTE)</span>
        </div>
        <div class="text-[11px] text-slate-400 mt-0.5">${isZh ? 'Call Wall 為最大阻力、Put Wall 為最大支持、Zero Gamma 為莊家對沖方向切換位：股價在其上方，莊家對沖傾向壓抑波幅；跌穿則傾向放大波幅。此為莊家對沖位，並非 CTA 趨勢模型訊號。' : 'Call Wall = largest resistance, Put Wall = largest support, Zero Gamma = the dealer-hedging flip: above it, dealer hedging tends to dampen volatility; below it, to amplify it. These are dealer hedging levels, not a CTA trend-model signal.'}</div>
      </div>
      <a href="./options.html" class="inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-[11px] font-semibold bg-amber-500/15 text-amber-300 border border-amber-500/40 hover:bg-amber-500/25 transition shrink-0">
        <i data-lucide="external-link" class="w-3 h-3"></i>${isZh ? '期權實驗室' : 'Options Lab'}
      </a>
    </div>
    <div class="grid grid-cols-2 sm:grid-cols-4 gap-2 font-mono tabular-nums">
      <div class="subcard rounded-md p-2"><div class="text-[10px] font-sans text-slate-400">Call Wall</div><div class="text-xs font-bold text-emerald-300 mt-0.5">${lv.call_wall != null ? '$' + Number(lv.call_wall).toFixed(1) : '--'}</div></div>
      <div class="subcard rounded-md p-2"><div class="text-[10px] font-sans text-slate-400">Put Wall</div><div class="text-xs font-bold text-rose-300 mt-0.5">${lv.put_wall != null ? '$' + Number(lv.put_wall).toFixed(1) : '--'}</div></div>
      <div class="subcard rounded-md p-2"><div class="text-[10px] font-sans text-slate-400">Zero Gamma</div><div class="text-xs font-bold text-amber-300 mt-0.5">${lv.zero_gamma != null ? '$' + Number(lv.zero_gamma).toFixed(1) : '--'}</div></div>
      <div class="subcard rounded-md p-2"><div class="text-[10px] font-sans text-slate-400">Net GEX</div><div class="text-xs font-bold ${lv.gex_positive ? 'text-emerald-300' : 'text-rose-300'} mt-0.5">${netGexTxt}</div></div>
      <div class="subcard rounded-md p-2"><div class="text-[10px] font-sans text-slate-400">${isZh ? '現價' : 'Spot'}</div><div class="text-xs font-bold text-white mt-0.5">${lv.spot != null ? '$' + Number(lv.spot).toFixed(2) : '--'}</div></div>
      <div class="subcard rounded-md p-2"><div class="text-[10px] font-sans text-slate-400">Max Pain</div><div class="text-xs font-bold text-cyan-300 mt-0.5">${lv.max_pain != null ? '$' + Number(lv.max_pain).toFixed(1) : '--'}</div></div>
      <div class="subcard rounded-md p-2"><div class="text-[10px] font-sans text-slate-400">IV</div><div class="text-xs font-bold text-white mt-0.5">${lv.iv_pct != null ? Number(lv.iv_pct).toFixed(1) + '%' : '--'}</div></div>
      <div class="subcard rounded-md p-2"><div class="text-[10px] font-sans text-slate-400">${isZh ? '數據更新' : 'Updated'}</div><div class="text-xs font-bold text-slate-300 mt-0.5">${escHtml(state.gexUpdatedAt || '--')}</div></div>
    </div>
    <div id="gexProfileChart" class="w-full h-[210px] rounded-md bg-[#000000] hairline-all overflow-hidden"></div>`;
      renderGexProfileChart(lv.gex_profile);
      safeCreateIcons();
      return;
    }

    // US name not in the GEX scan queue at all.
    const topOpts = state.optionsList.slice(0, 6);
    wrap.innerHTML = `
      <div class="subcard rounded-md p-4 text-center space-y-2.5">
        <div class="inline-flex items-center justify-center w-9 h-9 rounded-full bg-amber-500/15 border border-amber-500/35 text-amber-300">
          <i data-lucide="layers" class="w-4 h-4"></i>
        </div>
        <div class="text-xs font-bold text-white">${isZh ? `${escHtml(ctxObj.ticker)} 目前無期權 GEX 數據` : `No options GEX data for ${escHtml(ctxObj.ticker)}`}</div>
        <p class="text-[11px] text-slate-400 max-w-md mx-auto">${isZh ? '此標的暫未納入 GEX 掃描隊列（基準 ETF、即時美股訊號及高流動性名單），暫無莊家對沖位數據。下列為今日有期權策略的美股。' : 'This ticker is not in the GEX scan queue (benchmark ETFs, live US signals and liquid bellwethers), so no dealer levels are available. Below are today\u2019s live US options setups.'}</p>
        ${topOpts.length ? `<div class="flex flex-wrap items-center justify-center gap-1.5 pt-1">${topOpts.map(o => `
          <button type="button" onclick="selectTicker('${escHtml(o.ticker)}', 'options')" class="px-2 py-1 rounded border border-cyan-500/35 bg-cyan-500/10 hover:bg-cyan-500/20 text-[11px] font-mono text-cyan-200 cursor-pointer">
            ${escHtml(o.ticker)} &bull; ${escHtml(isZh ? o.strategy_zh : o.strategy)}
          </button>`).join('')}</div>` : ''}
        <div class="pt-1">
          <a href="./options.html" class="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold bg-amber-500/15 text-amber-300 border border-amber-500/40 hover:bg-amber-500/25 transition">
            <i data-lucide="external-link" class="w-3.5 h-3.5"></i>${isZh ? '前往完整期權策略實驗室 (options.html)' : 'Open Full US Options Lab (options.html)'}
          </a>
        </div>
      </div>`;
    return;
  }

  const idx = Math.min(state.selectedOptIdx || 0, ideas.length - 1);
  const idea = ideas[idx];
  const an = idea.analytics || {};
  const { executableMax } = getMaxBuyHKD();
  const maxLossPerCtUSD = Math.max(10, Number(idea.max_loss || 1) * 100);
  const maxLossPerCtHKD = maxLossPerCtUSD * USD_HKD;
  const maxContracts = Math.max(0, Math.floor(executableMax / maxLossPerCtHKD));

  const selectorHtml = ideas.length > 1 ? `
    <div class="flex flex-wrap items-center gap-1.5">
      ${ideas.map((it, i) => `<button type="button" data-opt-idx="${i}" class="opt-idea-btn px-2.5 py-1 rounded text-[11px] font-semibold border cursor-pointer ${i === idx ? 'bg-amber-500/20 text-amber-200 border-amber-500/45' : 'bg-[#000000] text-slate-400 border-slate-800 hover:text-white'}">${escHtml(isZh ? it.strategy_zh : it.strategy)} (${escHtml(it.rr)})</button>`).join('')}
    </div>` : '';

  wrap.innerHTML = `
    <div class="flex flex-wrap items-center justify-between gap-2">
      <div>
        <div class="flex items-center gap-2 flex-wrap">
          <span class="px-2 py-0.5 rounded text-[10px] font-bold font-mono border ${idea.cat === 'BEAR' ? 'bg-rose-500/15 text-rose-300 border-rose-500/40' : 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40'}">${escHtml(idea.cat)}</span>
          <span class="text-xs font-bold text-white">${escHtml(isZh ? idea.strategy_zh : idea.strategy)}</span>
          <span class="text-[10px] font-mono text-slate-400">Exp ${escHtml(idea.expiry)} (${idea.dte} DTE)</span>
        </div>
        <div class="text-[11px] text-slate-400 mt-0.5">${escHtml(isZh ? idea.signal_badge_zh : idea.signal_badge_en)}</div>
      </div>
      <a href="./options.html" class="inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-[11px] font-semibold bg-amber-500/15 text-amber-300 border border-amber-500/40 hover:bg-amber-500/25 transition shrink-0">
        <i data-lucide="external-link" class="w-3 h-3"></i>${isZh ? '期權實驗室' : 'Options Lab'}
      </a>
    </div>
    ${selectorHtml}
    <div class="grid grid-cols-2 sm:grid-cols-4 gap-2 font-mono tabular-nums">
      <div class="subcard rounded-md p-2"><div class="text-[10px] font-sans text-slate-400">Call Wall</div><div class="text-xs font-bold text-emerald-300 mt-0.5">${an.call_wall != null ? '$' + Number(an.call_wall).toFixed(1) : '--'}</div></div>
      <div class="subcard rounded-md p-2"><div class="text-[10px] font-sans text-slate-400">Put Wall</div><div class="text-xs font-bold text-rose-300 mt-0.5">${an.put_wall != null ? '$' + Number(an.put_wall).toFixed(1) : '--'}</div></div>
      <div class="subcard rounded-md p-2"><div class="text-[10px] font-sans text-slate-400">Zero Gamma</div><div class="text-xs font-bold text-amber-300 mt-0.5">${an.zero_gamma != null ? '$' + Number(an.zero_gamma).toFixed(1) : '--'}</div></div>
      <div class="subcard rounded-md p-2"><div class="text-[10px] font-sans text-slate-400">POP / R:R</div><div class="text-xs font-bold text-cyan-300 mt-0.5">${idea.pop}% &bull; ${escHtml(idea.rr)}</div></div>
    </div>
    <div id="gexProfileChart" class="w-full h-[210px] rounded-md bg-[#000000] hairline-all overflow-hidden"></div>
    <div class="subcard rounded-md p-2.5 space-y-2">
      <div class="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono">
        <span class="text-emerald-300">${isZh ? '最大盈利' : 'Max Profit'}: $${Number(idea.max_profit * 100).toFixed(0)}/ct</span>
        <span class="text-rose-300">${isZh ? '最大虧損' : 'Max Loss'}: $${maxLossPerCtUSD.toFixed(0)}/ct</span>
        <span class="text-cyan-300">${isZh ? '20% 上限可買' : '20% Cap Max'}: <strong>${maxContracts} ${isZh ? '口' : 'cts'}</strong></span>
      </div>
      <div class="grid grid-cols-1 sm:grid-cols-2 gap-1.5 text-[11px] font-mono">
        ${(idea.legs || []).map(l => `<div class="px-2 py-1 rounded bg-[#000000] border border-slate-800 flex items-center justify-between">
          <span class="${l.side > 0 ? 'text-emerald-300' : 'text-rose-300'} font-bold">${l.side > 0 ? 'BUY' : 'SELL'} ${String(l.type || '').toUpperCase()} $${l.strike}</span>
          <span class="text-slate-400">Prem $${Number(l.prem || 0).toFixed(2)} | &Delta; ${l.delta}</span>
        </div>`).join('')}
      </div>
      <p class="text-[11px] text-slate-300 leading-relaxed">${escHtml(isZh ? idea.reason_zh : idea.reason_en)}</p>
    </div>`;

  wrap.querySelectorAll('.opt-idea-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      state.selectedOptIdx = Number(btn.dataset.optIdx) || 0;
      renderOptionsTab(ctxObj);
      safeCreateIcons();
    });
  });

  // Render ECharts GEX Call/Put Wall Profile
  renderGexProfileChart(an.gex_profile);
}

// =========================================================================
// 10. TELEMETRY STRIP, MACRO RISK BANNER, OPS HEALTH & HKT LIVE CLOCK
// =========================================================================
function renderMacroWarningBanner() {
  const banner = document.getElementById('macroWarningBanner');
  if (!banner || !state.marketRisk) return;
  const isZh = state.lang === 'zh';
  const us = state.marketRisk.US || {};
  const hk = state.marketRisk.HK || {};
  const levels = [us.level, hk.level];
  const isRed = levels.includes('RED');
  const isAmber = !isRed && levels.includes('AMBER');

  if (!isRed && !isAmber) {
    banner.classList.add('hidden');
    return;
  }

  banner.classList.remove('hidden');
  banner.className = isRed
    ? 'border-b border-rose-500/40 bg-rose-950/40 text-rose-200'
    : 'border-b border-amber-500/40 bg-amber-950/35 text-amber-200';

  document.getElementById('macroWarningTitle').textContent = isRed
    ? (isZh ? '大市調整高危預警 (RED)' : 'MARKET CORRECTION WARNING (RED)')
    : (isZh ? '市場波動警戒 (AMBER)' : 'ELEVATED MARKET CAUTION (AMBER)');

  const metrics = [];
  if (us.level) metrics.push(`US ${us.level} (${us.score}/100, Breadth ${us.breadth50 ?? '--'}%)`);
  if (hk.level) metrics.push(`HK ${hk.level} (${hk.score}/100, Breadth ${hk.breadth50 ?? '--'}%)`);
  document.getElementById('macroWarningMetrics').textContent = metrics.join(' • ');

  const act = isZh ? (us.action_zh || hk.action_zh || '') : (us.action_en || hk.action_en || '');
  document.getElementById('macroWarningAction').textContent = act;
}

function renderRule16Badge() {
  const el = document.getElementById('rule16Badge');
  if (!el || !state.ruleOf16) return;
  const r = state.ruleOf16;
  const isZh = state.lang === 'zh';
  const isShock = r.state && r.state !== 'NOISE';
  el.classList.remove('hidden');
  el.className = `inline-flex items-center gap-1 px-2 py-0.5 rounded border text-[10px] font-mono tabular-nums cursor-help ${isShock ? 'bg-rose-500/15 text-rose-300 border-rose-500/40' : 'bg-slate-900/90 text-slate-300 border-slate-700/80'}`;
  el.textContent = `VIX/16 ±${Number(r.exp_move_pct || 0).toFixed(2)}% (${r.state || 'NOISE'} ${Number(r.z_sigma || 0).toFixed(1)}σ)`;
  el.title = isZh ? (r.hint_zh || '') : (r.hint_en || '');
}

function renderLeadingBadge() {
  const el = document.getElementById('leadingBadge');
  if (!el || !state.leadingIndicators) return;
  const li = state.leadingIndicators;
  const isZh = state.lang === 'zh';
  const cls = li.level === 'RED'
    ? 'bg-rose-500/15 text-rose-300 border-rose-500/40'
    : (li.level === 'AMBER' ? 'bg-amber-500/15 text-amber-300 border-amber-500/40' : 'bg-emerald-500/12 text-emerald-300 border-emerald-500/35');
  el.classList.remove('hidden');
  el.className = `inline-flex items-center gap-1 px-2 py-0.5 rounded border text-[10px] font-mono tabular-nums cursor-help ${cls}`;
  const trig = (isZh ? li.triggers_zh : li.triggers_en) || [];
  el.textContent = `${isZh ? '領先指標' : 'Leading'}: ${li.level}${trig.length ? ' · ' + trig[0] : ''}`;
  el.title = isZh ? (li.hint_zh || '') : (li.hint_en || '');
}

function renderOpsHealthBadge() {
  const el = document.getElementById('opsHealthBadge');
  if (!el || !state.opsHealth) return;
  const oh = state.opsHealth;
  const ok = oh.status === 'OK' && (oh.ticket_count || 0) === 0;
  el.classList.remove('hidden');
  if (oh.issues_url) el.href = oh.issues_url;
  el.className = `inline-flex items-center gap-1 px-2 py-0.5 rounded border text-[10px] font-mono tabular-nums transition ${ok ? 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30 hover:bg-emerald-500/20' : 'bg-rose-500/20 text-rose-200 border-rose-500/50 hover:bg-rose-500/30'}`;
  el.textContent = ok ? 'OPS: OK' : `OPS ALERT (${oh.ticket_count || 1})`;
}

function maybeShowOpsAlertModal() {
  const oh = state.opsHealth;
  const overlay = document.getElementById('opsAlertModalOverlay');
  if (!overlay || !oh || (oh.status === 'OK' && (oh.ticket_count || 0) === 0)) return;
  try {
    const key = `ops_dismissed_${oh.checked_at_hkt || oh.ticket_count}`;
    if (sessionStorage.getItem(key)) return;
  } catch (e) {}

  const isZh = state.lang === 'zh';
  document.getElementById('opsModalTitle').textContent = isZh ? '系統監控異常：偵測到掃描器告警' : 'System Alert: Scanner Outage Detected';
  document.getElementById('opsModalSub').textContent = isZh ? `自動 Quant Ops 看門狗 • ${oh.checked_at_hkt || ''}` : `Automated Quant Ops Watchdog • ${oh.checked_at_hkt || ''}`;
  const tickets = Array.isArray(oh.active_tickets) ? oh.active_tickets : [];
  document.getElementById('opsModalSummary').textContent = isZh
    ? `目前有 ${oh.ticket_count || tickets.length || 1} 個未關閉運維告警工單。${tickets[0]?.title || '請檢查 GitHub Actions 排程執行狀態。'}`
    : `${oh.ticket_count || tickets.length || 1} open ops incident(s) detected. ${tickets[0]?.title || 'Check GitHub Actions workflow runs immediately.'}`;
  document.getElementById('opsModalChecklistTitle').textContent = isZh ? '建議立即排查項目：' : 'What to check right now:';
  document.getElementById('opsModalChecklist').innerHTML = (isZh
    ? ['檢查 GitHub Actions 最近一次掃描日誌與失敗步驟', '確認 Yahoo Finance 數據源或排程觸發是否限流', '修復後關閉對應的 ops-ticket Issue']
    : ['Inspect latest GitHub Actions scan logs for errors', 'Verify yfinance feed / rate-limit recovery', 'Close the ops-ticket issue once data freshness resumes']
  ).map(s => `<li>${escHtml(s)}</li>`).join('');
  if (oh.issues_url) document.getElementById('opsModalTicketsBtn').href = oh.issues_url;
  overlay.classList.remove('hidden');
}

function updateLiveClockAndCountdown() {
  const now = new Date();
  const hktFmt = new Intl.DateTimeFormat('en-GB', {
    timeZone: 'Asia/Hong_Kong', hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false
  });
  const hktTime = hktFmt.format(now);
  const feedEl = document.getElementById('feedBadgeText');
  if (feedEl) {
    feedEl.textContent = state.liveUpdatedAt
      ? `${t('liveCloudPrefix')} • ${hktTime} HKT`
      : `${t('feedBadge')} • ${hktTime} HKT`;
  }
  const lastEl = document.getElementById('lastScanText');
  if (lastEl) lastEl.textContent = state.liveUpdatedAt || '--';

  // Next 15m boundary countdown
  const intervalMins = parseInt(state.scanInterval, 10) || 15;
  const totalSec = now.getMinutes() * 60 + now.getSeconds();
  const periodSec = intervalMins * 60;
  const remSec = periodSec - (totalSec % periodSec);
  const mm = String(Math.floor(remSec / 60)).padStart(2, '0');
  const ss = String(remSec % 60).padStart(2, '0');
  const nextEl = document.getElementById('nextScanCountdown');
  if (nextEl) nextEl.textContent = `${mm}:${ss}`;
}

// =========================================================================
// 11. TOASTS, ALERTS DRAWER, TRADE ACTIONS, COMMAND-K & PORTFOLIO MODAL
// =========================================================================
function showToast(title, body, tone = 'emerald') {
  const container = document.getElementById('toastContainer');
  if (!container) return;
  const styles = {
    emerald: 'border-emerald-500/45 bg-[#1c1608]/95 text-emerald-100',
    cyan: 'border-cyan-500/45 bg-[#081720]/95 text-cyan-100',
    amber: 'border-amber-500/45 bg-[#1c1608]/95 text-amber-100',
    rose: 'border-rose-500/45 bg-[#1f0b12]/95 text-rose-100'
  }[tone] || 'border-slate-700 bg-[#101010]/95 text-slate-100';

  const node = document.createElement('div');
  node.className = `pointer-events-auto toast-enter rounded-lg border px-3.5 py-2.5 shadow-2xl ${styles}`;
  node.innerHTML = `<div class="text-xs font-bold">${escHtml(title)}</div><div class="text-[11px] opacity-85 mt-0.5 leading-snug">${escHtml(body)}</div>`;
  container.appendChild(node);
  setTimeout(() => {
    node.style.opacity = '0';
    node.style.transition = 'opacity 250ms ease';
    setTimeout(() => node.remove(), 260);
  }, 4200);
}

function renderAlertFeed() {
  const listEl = document.getElementById('alertFeedList');
  const badgeEl = document.getElementById('alertBadgeCount');
  if (!listEl || !badgeEl) return;
  const unread = state.alerts.filter(a => a.unread).length;
  badgeEl.textContent = String(unread || state.alerts.length);

  if (!state.alerts.length) {
    listEl.innerHTML = `<div class="py-10 text-center text-xs text-slate-500">${escHtml(t('noAlerts'))}</div>`;
    return;
  }

  listEl.innerHTML = state.alerts.map(a => `
    <div class="subcard rounded-md p-2.5 space-y-1.5">
      <div class="flex items-center justify-between gap-2">
        <div class="flex items-center gap-1.5">
          ${(a.test || /TEST|\(Sim\)/.test(a.channel || '')) ? '<span class="px-1 py-0.5 rounded bg-rose-500/20 text-rose-300 border border-rose-500/40 text-[9px] font-bold">TEST</span>' : ''}
          <span class="font-bold font-mono text-xs text-white">${escHtml(a.ticker)}</span>
          <span class="px-1.5 py-0.5 rounded border text-[10px] font-semibold ${strategyBadgeClass(a.strategy)}">${escHtml(t('strategies')[a.strategy] || a.strategy)}</span>
        </div>
        <span class="text-[10px] font-mono text-slate-400">${escHtml(a.time || '')}</span>
      </div>
      <div class="text-[11px] font-mono text-slate-300">
        Px ${escHtml(a.price)} &bull; SL ${escHtml(a.stop)} &bull; T1 ${escHtml(a.target)} &bull; <strong class="text-emerald-400">${a.conviction}/10</strong>
      </div>
      <div class="flex items-center justify-between text-[10px] pt-0.5">
        <span class="text-slate-500">${escHtml(t('routed'))} ${escHtml(a.channel || 'Dashboard')}</span>
        <button type="button" data-alert-tk="${escHtml(a.ticker)}" class="alert-inspect-btn text-cyan-400 hover:text-cyan-300 font-semibold cursor-pointer">${escHtml(t('inspect'))}</button>
      </div>
    </div>`).join('');

  listEl.querySelectorAll('.alert-inspect-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      selectTicker(btn.dataset.alertTk, 'execution');
      document.getElementById('alertsDrawerOverlay').classList.add('hidden');
    });
  });
}

function triggerSimulatedAlert() {
  const item = LIVE_ALERT_POOL[state.simIndex % LIVE_ALERT_POOL.length];
  state.simIndex += 1;
  // TEST alerts must look like tests and quote today's live price when the
  // ticker has a live signal — never the pool's stale sample price.
  const live = (state.signals || []).find(x => x.ticker === item.ticker);
  const px = live ? live.price : item.price;
  const sl = live ? live.stopLoss : item.stopLoss;
  const t1 = live ? live.target1 : item.target1;
  const nowStr = new Intl.DateTimeFormat('en-GB', { timeZone: 'Asia/Hong_Kong', hour: '2-digit', minute: '2-digit', hour12: false }).format(new Date()) + ' HKT';
  const alertObj = {
    id: `sim-${Date.now()}`,
    time: nowStr,
    ticker: item.ticker,
    strategy: item.strategy,
    conviction: item.conviction,
    price: fmtCurrency(px, item.currency),
    stop: fmtCurrency(sl, item.currency),
    target: fmtCurrency(t1, item.currency),
    channel: 'TEST · Dashboard (Sim)',
    test: true,
    unread: true
  };
  state.alerts.unshift(alertObj);
  renderAlertFeed();
  showToast(
    `TEST ${item.ticker} • ${t('strategies')[item.strategy] || item.strategy} (${item.conviction}/10)`,
    `${alertObj.price} | SL ${alertObj.stop} | T1 ${alertObj.target}`,
    'amber'
  );
}

function copySelectedTradePlan() {
  const sig = resolveTickerContext(state.selectedId);
  if (!sig) return;
  const text = `[YT Alpha Terminal 量化終端] ${sig.ticker} (${sig.strategy}) | Spot ${fmtCurrency(sig.price, sig.currency)} | Entry ${fmtCurrency(sig.entryLow, sig.currency)}-${fmtCurrency(sig.entryHigh, sig.currency)} | SL ${fmtCurrency(sig.stopLoss, sig.currency)} | T1 ${fmtCurrency(sig.target1, sig.currency)} | T2 ${fmtCurrency(sig.target2, sig.currency)} | R:R ${calcRR(sig).toFixed(1)}R`;
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).catch(() => {});
  }
  showToast(state.lang === 'zh' ? '已複製交易計劃' : 'Trade Plan Copied', text, 'cyan');
}

function copyPositionJsonSnippet() {
  const sig = resolveTickerContext(state.selectedId);
  if (!sig) return;
  const snippet = JSON.stringify({
    ticker: sig.ticker,
    entry_price: Number(sig.price),
    stop_loss: Number(sig.stopLoss),
    target1: Number(sig.target1),
    target2: Number(sig.target2),
    strategy: sig.strategy
  }, null, 2);
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(snippet).catch(() => {});
  }
  showToast('positions.json Snippet Copied', `${sig.ticker} @ ${fmtCurrency(sig.price, sig.currency)}`, 'amber');
}

function trackSelectedPosition() {
  const sig = resolveTickerContext(state.selectedId);
  if (!sig) return;
  state.portfolio.stockCount = Math.min(50, (Number(state.portfolio.stockCount) || 0) + 1);
  state.portfolio.cashPct = Math.max(0, (Number(state.portfolio.cashPct) || 0) - 10);
  savePortfolio();
  renderGuardrails();
  renderSelectedDetail();
  showToast(
    state.lang === 'zh' ? `已記錄模擬持倉: ${sig.ticker}` : `Position Tracked: ${sig.ticker}`,
    state.lang === 'zh' ? `個股數更新為 ${state.portfolio.stockCount} 隻 • 現金比例 ${state.portfolio.cashPct}%` : `Stocks held: ${state.portfolio.stockCount} • Cash ratio: ${state.portfolio.cashPct}%`,
    'emerald'
  );
}

// Universal Command-K Spotlight Search across 149+ universe + Lenses + Tabs
function buildCmdkPool() {
  const isZh = state.lang === 'zh';
  const items = [];
  const seen = new Set();

  for (const s of state.signals) {
    seen.add(s.ticker);
    items.push({
      kind: 'ticker', id: s.id, ticker: s.ticker,
      title: `${s.ticker} • ${isZh ? (s.name_zh || SIGNAL_ZH[s.ticker]?.name || s.name) : s.name}`,
      sub: `${s.region} • ${s.strategy} • ${Number(s.conviction).toFixed(1)}/10`,
      badge: 'LIVE', tone: 'emerald'
    });
  }
  for (const f of state.factorsList) {
    if (seen.has(f.ticker)) continue;
    seen.add(f.ticker);
    items.push({
      kind: 'ticker', id: f.ticker, ticker: f.ticker,
      title: `${f.ticker} • ${isZh ? (f.name_zh || f.name) : f.name}`,
      sub: `${f.region} • ${f.sector} • Grade ${f.quality_grade} • Auto ${f.autopilot_score}`,
      badge: f.quality_grade, tone: 'cyan'
    });
  }
  const jumps = [
    { kind: 'lens', target: 'table', title: `Lens: ${t('lensTable')}`, sub: 'Left Scanner View', badge: 'LENS', tone: 'amber' },
    { kind: 'lens', target: 'treemap', title: `Lens: ${t('lensTreemap')}`, sub: '149-Stock Sector Heat', badge: 'LENS', tone: 'amber' },
    { kind: 'lens', target: 'radar', title: `Lens: ${t('lensRadar')}`, sub: 'Spatial Sonar Radar', badge: 'LENS', tone: 'amber' },
    { kind: 'lens', target: 'gravity', title: `Lens: ${t('lensGravity')}`, sub: 'Fundamental x Momentum Scatter', badge: 'LENS', tone: 'amber' },
    { kind: 'tab', target: 'dna', title: `Tab: ${t('tabDna')}`, sub: '4-Petal Fundamental DNA Wheel', badge: 'TAB', tone: 'cyan' },
    { kind: 'tab', target: 'financials', title: `Tab: ${t('tabFinancials')}`, sub: '5Y Annual / 5Q Quarterly Statements', badge: 'TAB', tone: 'cyan' },
    { kind: 'tab', target: 'valuation', title: `Tab: ${t('tabValuation')}`, sub: '17 Key Ratios & Peer Medians', badge: 'TAB', tone: 'cyan' },
    { kind: 'tab', target: 'analyst', title: `Tab: ${t('tabAnalyst')}`, sub: 'Wall St. Consensus & EPS Surprises', badge: 'TAB', tone: 'cyan' },
    { kind: 'tab', target: 'options', title: `Tab: ${t('tabOptions')}`, sub: 'Options GEX Call/Put Wall', badge: 'TAB', tone: 'cyan' }
  ];
  return [...items, ...jumps];
}

function openCmdk() {
  const ov = document.getElementById('cmdkOverlay');
  const inp = document.getElementById('cmdkInput');
  ov.classList.remove('hidden');
  inp.value = '';
  cmdkActiveIdx = 0;
  renderCmdkResults('');
  setTimeout(() => inp.focus(), 20);
}

function closeCmdk() {
  document.getElementById('cmdkOverlay').classList.add('hidden');
}

function execCmdkItem(item) {
  if (!item) return;
  closeCmdk();
  if (item.kind === 'ticker') selectTicker(item.id);
  else if (item.kind === 'lens') switchLens(item.target);
  else if (item.kind === 'tab') switchTerminalTab(item.target);
}

function renderCmdkResults(query) {
  const pool = buildCmdkPool();
  const q = String(query || '').trim().toLowerCase();
  const filtered = q
    ? pool.filter(it => `${it.title} ${it.sub} ${it.ticker || ''}`.toLowerCase().includes(q)).slice(0, 20)
    : pool.slice(0, 16);

  cmdkItemsCache = filtered;
  if (cmdkActiveIdx >= filtered.length) cmdkActiveIdx = 0;

  document.getElementById('cmdkCountLabel').textContent = `${Math.max(state.factorsList.length, state.signals.length)} universe indexed`;
  const box = document.getElementById('cmdkResults');
  if (!filtered.length) {
    box.innerHTML = `<div class="py-8 text-center text-xs text-slate-500">No matching ticker, lens, or tab.</div>`;
    return;
  }

  box.innerHTML = filtered.map((it, idx) => `
    <button type="button" data-cmdk-idx="${idx}" class="cmdk-row w-full text-left px-3 py-2 rounded-md border flex items-center justify-between gap-2 transition cursor-pointer ${idx === cmdkActiveIdx ? 'cmdk-item-active' : 'border-transparent hover:bg-slate-800/50'}">
      <div class="min-w-0">
        <div class="text-xs font-semibold text-white truncate">${escHtml(it.title)}</div>
        <div class="text-[10px] font-mono text-slate-400 truncate">${escHtml(it.sub)}</div>
      </div>
      <span class="px-1.5 py-0.5 rounded text-[9px] font-mono font-bold bg-slate-800 text-cyan-300 border border-slate-700 shrink-0">${escHtml(it.badge)}</span>
    </button>`).join('');

  box.querySelectorAll('.cmdk-row').forEach(btn => {
    btn.addEventListener('click', () => execCmdkItem(cmdkItemsCache[Number(btn.dataset.cmdkIdx)]));
  });
}

function openPortfolioModal() {
  const p = state.portfolio;
  document.getElementById('inputNav').value = p.nav;
  document.getElementById('inputCashPct').value = p.cashPct;
  document.getElementById('inputStockCount').value = p.stockCount;
  document.getElementById('inputWeek').value = p.week;
  document.getElementById('inputViolations').value = String(p.violations);
  document.getElementById('inputSession').value = p.session;
  document.getElementById('portfolioModalOverlay').classList.remove('hidden');
}

function closePortfolioModal() {
  document.getElementById('portfolioModalOverlay').classList.add('hidden');
}

// =========================================================================
// 12. BILINGUAL I18N SYNC, EVENTS WIRING & DOMCONTENTLOADED BOOTSTRAP
// =========================================================================
function setText(id, text) {
  const el = document.getElementById(id);
  if (el && text != null) el.textContent = text;
}

function applyLanguage() {
  const isZh = state.lang === 'zh';
  document.documentElement.lang = isZh ? 'zh-Hant' : 'en';

  const enBtn = document.getElementById('btnLangEn');
  const zhBtn = document.getElementById('btnLangZh');
  if (enBtn && zhBtn) {
    enBtn.className = !isZh ? 'px-2 py-1 rounded bg-slate-700 text-white cursor-pointer transition' : 'px-2 py-1 rounded text-slate-400 hover:text-white cursor-pointer transition';
    zhBtn.className = isZh ? 'px-2 py-1 rounded bg-slate-700 text-white cursor-pointer transition' : 'px-2 py-1 rounded text-slate-400 hover:text-white cursor-pointer transition';
  }

  setText('appTitle', t('appTitle'));
  setText('appSubtitle', t('appSubtitle'));
  setText('lblCmdK', t('cmdK'));
  setText('scanLabel', state.autoAlertsOn ? t('autoOn') : t('autoOff'));
  setText('lblRefreshBtn', t('refreshBtn'));
  setText('lblTestAlert', t('testAlert'));
  setText('lblAlertsBtn', t('alertsBtn'));
  setText('lblPortfolioBtn', t('portfolioBtn'));
  setText('lblFactorBtn', t('factorBtn'));
  setText('lblOptionsBtn', t('optionsBtn'));
  setText('lblGuideBtn', t('guideBtn'));
  setText('lblHkSession', t('hkSession'));
  setText('lblUsSession', t('usSession'));
  setText('lblUsSessionHours', t('usSessionHours'));
  setText('lblLastScan', t('lastScan'));
  setText('lblNextScan', t('nextScan'));
  setText('lblAlertThresh', t('alertThresh'));
  setText('lblInterval', t('interval'));
  setText('lblScannerTitle', t('scannerTitle'));
  setText('lblScannerSub', t('scannerSub'));
  setText('lblLensTable', t('lensTable'));
  setText('lblLensTreemap', t('lensTreemap'));
  setText('lblLensRadar', t('lensRadar'));
  setText('lblLensGravity', t('lensGravity'));
  setText('lblTreemapColor', t('treemapColor'));
  setText('lblTreemapSize', t('treemapSize'));
  setText('lblGravityX', t('gravityX'));
  setText('lblGravityY', t('gravityY'));
  setText('lblMinConv', t('minConv'));
  setText('thTicker', t('thTicker'));
  setText('thStrategy', t('thStrategy'));
  setText('thPrice', t('thPrice'));
  setText('thRvol', t('thRvol'));
  setText('thConv', t('thConv'));
  setText('thRR', t('thRR'));
  setText('thMaxBuy', t('thMaxBuy'));
  setText('lblChartRvol', t('chartRvol'));
  setText('lblChartPattern', t('chartPattern'));
  setText('togglePattern', t('togglePattern'));
  setText('toggleLevels', t('toggleLevels'));
  setText('legPattern', t('legPattern'));
  setText('legStop', t('legStop'));
  setText('legTargets', t('legTargets'));
  setText('lblTabExecution', t('tabExecution'));
  setText('lblTabDna', t('tabDna'));
  setText('lblTabFinancials', t('tabFinancials'));
  setText('lblTabValuation', t('tabValuation'));
  setText('lblTabAnalyst', t('tabAnalyst'));
  setText('lblTabOptions', t('tabOptions'));
  setText('lblSignalIntelTitle', t('signalIntelTitle'));
  setText('lblConvictionTitle', t('convictionTitle'));
  setText('lblEntryZone', t('entryZone'));
  setText('lblStopLoss', t('stopLoss'));
  setText('lblExitTargets', t('exitTargets'));
  setText('lblCopyPlan', t('copyPlan'));
  setText('lblCopyPosJson', t('copyPosJson'));
  setText('lblTrackPos', t('trackPos'));
  setText('btnJumpDna', t('btnJumpDna'));
  setText('lblDnaTitle', t('dnaTitle'));
  setText('lblDnaInsightTitle', t('dnaInsightTitle'));
  setText('finPeriodAnnual', t('periodAnnual'));
  setText('finPeriodQuarterly', t('periodQuarterly'));
  setText('lblPeerTitle', t('peerTitle'));
  setText('lblPeerSub', t('peerSub'));
  setText('lblFactorMatrixTitle', t('factorMatrixTitle'));
  setText('lblAnalystConsensus', t('analystConsensus'));
  setText('lblRatingDist', t('ratingDist'));
  setText('lblEpsSurprises', t('epsSurprises'));
  setText('lblDrawerTitle', t('drawerTitle'));
  setText('lblDrawerSub', t('drawerSub'));
  setText('lblDrawerMinConv', t('drawerMinConv'));
  setText('lblDrawerCadence', t('drawerCadence'));
  setText('lblDrawerChannel', t('drawerChannel'));
  setText('btnClearAlerts', t('clearHistory'));
  setText('btnDrawerTestAlert', t('fireTestAlert'));
  setText('lblModalTitle', t('modalTitle'));
  setText('lblModalSub', t('modalSub'));
  setText('lblInputNav', t('inputNav'));
  setText('lblInputCash', t('inputCash'));
  setText('lblInputStocks', t('inputStocks'));
  setText('lblInputWeek', t('inputWeek'));
  setText('lblInputViol', t('inputViol'));
  setText('lblInputSession', t('inputSession'));
  setText('btnResetPortfolio', t('resetDefaults'));
  setText('btnSavePortfolio', t('saveRecalc'));

  const footEl = document.getElementById('lblFooterCap');
  if (footEl) footEl.innerHTML = t('footerCapHtml');

  const searchEl = document.getElementById('searchInput');
  if (searchEl) searchEl.placeholder = t('searchPh');

  const regSel = document.getElementById('filterRegion');
  if (regSel && regSel.options.length >= 3) {
    regSel.options[0].textContent = t('regionAll');
    regSel.options[1].textContent = t('regionHK');
    regSel.options[2].textContent = t('regionUS');
  }
  const sortSel = document.getElementById('sortBy');
  if (sortSel && sortSel.options.length >= 4) {
    sortSel.options[0].textContent = t('sortConv');
    sortSel.options[1].textContent = t('sortRvol');
    sortSel.options[2].textContent = t('sortRR');
    sortSel.options[3].textContent = t('sortTime');
  }
  const minSel = document.getElementById('filterMinConv');
  if (minSel && minSel.options.length >= 1) minSel.options[0].textContent = t('minAny');

  document.querySelectorAll('.strat-pill').forEach(btn => {
    const k = btn.dataset.strategy;
    if (k && t('strategies')[k]) btn.textContent = t('strategies')[k];
  });
  document.querySelectorAll('.fin-stmt-btn').forEach(btn => {
    const map = { income: 'stmtIncome', balance: 'stmtBalance', cashflow: 'stmtCashflow' };
    if (map[btn.dataset.stmt]) btn.textContent = t(map[btn.dataset.stmt]);
  });

  renderGuardrails();
  renderMacroWarningBanner();
  renderRule16Badge();
  renderLeadingBadge();
  updateLiveClockAndCountdown();
  renderQuickFocusStrip();
  renderActiveLens();
  renderSelectedDetail();
  renderAlertFeed();
}

function loadAllData(manual = false) {
  return loadLiveSignals(manual);
}

function updateToggleGroup(activeId, inactiveId, activeCls, inactiveCls) {
  const a = document.getElementById(activeId);
  const b = document.getElementById(inactiveId);
  if (a) a.className = activeCls;
  if (b) b.className = inactiveCls;
}

function initEvents() {
  // Language toggles
  document.getElementById('btnLangEn')?.addEventListener('click', () => { state.lang = 'en'; saveLang('en'); applyLanguage(); });
  document.getElementById('btnLangZh')?.addEventListener('click', () => { state.lang = 'zh'; saveLang('zh'); applyLanguage(); });

  // Header controls
  document.getElementById('btnCmdK')?.addEventListener('click', openCmdk);
  document.getElementById('btnRefreshLive')?.addEventListener('click', () => loadAllData(true));
  document.getElementById('btnSimAlert')?.addEventListener('click', triggerSimulatedAlert);
  document.getElementById('btnAutoScan')?.addEventListener('click', () => {
    state.autoAlertsOn = !state.autoAlertsOn;
    const btn = document.getElementById('btnAutoScan');
    const dot = document.getElementById('scanDot');
    btn.className = state.autoAlertsOn
      ? 'inline-flex items-center gap-1.5 px-2 py-1.5 rounded-md text-xs font-semibold border transition duration-150 cursor-pointer bg-emerald-500/15 text-emerald-300 border-emerald-500/40 hover:bg-emerald-500/25'
      : 'inline-flex items-center gap-1.5 px-2 py-1.5 rounded-md text-xs font-semibold border transition duration-150 cursor-pointer bg-slate-800/80 text-slate-400 border-slate-700 hover:text-white';
    dot.className = state.autoAlertsOn ? 'w-1.5 h-1.5 rounded-full bg-emerald-400 live-dot' : 'w-1.5 h-1.5 rounded-full bg-slate-500';
    setText('scanLabel', state.autoAlertsOn ? t('autoOn') : t('autoOff'));
  });

  // Left 4 Lenses
  document.querySelectorAll('.lens-btn').forEach(btn => {
    btn.addEventListener('click', () => switchLens(btn.dataset.lens));
  });
  document.getElementById('filterRegion')?.addEventListener('change', (e) => { state.filterRegion = e.target.value; renderActiveLens(); });
  document.getElementById('sortBy')?.addEventListener('change', (e) => { state.sortBy = e.target.value; renderTable(); });
  document.getElementById('filterMinConv')?.addEventListener('change', (e) => { state.filterMinConv = Number(e.target.value) || 0; renderTable(); });
  document.getElementById('searchInput')?.addEventListener('input', (e) => { state.searchQuery = e.target.value; renderTable(); });

  document.querySelectorAll('.strat-pill').forEach(btn => {
    btn.addEventListener('click', () => {
      state.filterStrategy = btn.dataset.strategy || 'ALL';
      document.querySelectorAll('.strat-pill').forEach(p => {
        const active = p.dataset.strategy === state.filterStrategy;
        p.className = active
          ? 'strat-pill px-2 py-1 rounded text-[11px] font-semibold bg-emerald-500/20 text-emerald-300 border border-emerald-500/40 cursor-pointer'
          : 'strat-pill px-2 py-1 rounded text-[11px] font-medium bg-[#000000] text-slate-400 border border-slate-800 hover:text-slate-200 cursor-pointer';
      });
      renderTable();
    });
  });

  // Treemap & Gravity toggles
  const pillOn = 'px-2 py-0.5 rounded bg-cyan-500/20 text-cyan-300 font-semibold cursor-pointer';
  const pillOff = 'px-2 py-0.5 rounded text-slate-400 hover:text-white cursor-pointer';
  document.getElementById('treemapMetric1d')?.addEventListener('click', () => { state.treemapMetric = '1d'; updateToggleGroup('treemapMetric1d', 'treemapMetric20d', pillOn, pillOff); renderTreemapLens(); });
  document.getElementById('treemapMetric20d')?.addEventListener('click', () => { state.treemapMetric = '20d'; updateToggleGroup('treemapMetric20d', 'treemapMetric1d', pillOn, pillOff); renderTreemapLens(); });
  document.getElementById('treemapSizeMcap')?.addEventListener('click', () => { state.treemapSize = 'mcap'; updateToggleGroup('treemapSizeMcap', 'treemapSizeAuto', pillOn, pillOff); renderTreemapLens(); });
  document.getElementById('treemapSizeAuto')?.addEventListener('click', () => { state.treemapSize = 'auto'; updateToggleGroup('treemapSizeAuto', 'treemapSizeMcap', pillOn, pillOff); renderTreemapLens(); });
  document.getElementById('gravityXQuality')?.addEventListener('click', () => { state.gravityX = 'quality'; updateToggleGroup('gravityXQuality', 'gravityXValue', pillOn, pillOff); renderGravityLens(); });
  document.getElementById('gravityXValue')?.addEventListener('click', () => { state.gravityX = 'value'; updateToggleGroup('gravityXValue', 'gravityXQuality', pillOn, pillOff); renderGravityLens(); });
  document.getElementById('gravityYRet20')?.addEventListener('click', () => { state.gravityY = 'ret20'; updateToggleGroup('gravityYRet20', 'gravityYMom', pillOn, pillOff); renderGravityLens(); });
  document.getElementById('gravityYMom')?.addEventListener('click', () => { state.gravityY = 'momentum'; updateToggleGroup('gravityYMom', 'gravityYRet20', pillOn, pillOff); renderGravityLens(); });

  // Spatial Radar hover & click
  const radarCanvas = document.getElementById('spatialRadarCanvas');
  const radarTip = document.getElementById('spatialRadarTooltip');
  if (radarCanvas && radarTip) {
    const findBlip = (ev) => {
      const rect = radarCanvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
      return radarBlipsCache.find(b => Math.hypot(b.x - mx, b.y - my) <= b.r + 7) || null;
    };
    radarCanvas.addEventListener('mousemove', (ev) => {
      const hit = findBlip(ev);
      if (!hit) { radarTip.classList.add('hidden'); return; }
      const rect = radarCanvas.getBoundingClientRect();
      radarTip.classList.remove('hidden');
      radarTip.style.left = `${Math.min(rect.width - 170, Math.max(8, ev.clientX - rect.left + 12))}px`;
      radarTip.style.top = `${Math.max(8, ev.clientY - rect.top - 36)}px`;
      radarTip.innerHTML = `<div class="font-bold text-white">${escHtml(hit.ticker)}</div><div class="text-cyan-300 text-[10px]">${escHtml(hit.sub)}</div>`;
    });
    radarCanvas.addEventListener('mouseleave', () => radarTip.classList.add('hidden'));
    radarCanvas.addEventListener('click', (ev) => {
      const hit = findBlip(ev);
      if (hit) selectTicker(hit.id, hit.type === 'options' ? 'options' : null);
    });
  }

  // Hero Chart Timeframe & Overlay Toggles
  document.querySelectorAll('.tf-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      state.timeframe = btn.dataset.tf;
      document.querySelectorAll('.tf-btn').forEach(b => {
        b.className = b.dataset.tf === state.timeframe
          ? 'tf-btn px-2 py-0.5 rounded bg-slate-700 text-white font-semibold cursor-pointer'
          : 'tf-btn px-2 py-0.5 rounded text-slate-400 hover:text-white cursor-pointer';
      });
      renderSelectedDetail();
    });
  });
  // Daily-history range buttons: jump the visible window over the full
  // loaded series — no re-slice, no chart rebuild, zoom state preserved.
  // Only the canvas fallback (no LW chart) re-renders with a fresh slice.
  document.querySelectorAll('.hist-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      state.histRange = btn.dataset.range;
      const lwWrap = document.getElementById('lwChartContainer');
      if (lwWrap && !lwWrap.classList.contains('hidden') && typeof applyChartWindow === 'function') {
        const ctxObj = resolveTickerContext(state.selectedId);
        if (ctxObj) updateHistControls(ctxObj);
        applyChartWindow(state.histRange, true); // smooth glide to the window
      } else {
        renderSelectedDetail();
      }
    });
  });
  document.getElementById('togglePattern')?.addEventListener('click', (e) => {
    state.showPattern = !state.showPattern;
    e.currentTarget.className = state.showPattern
      ? 'px-2 py-1 rounded-md text-[11px] font-medium border bg-amber-500/15 text-amber-300 border-amber-500/40 cursor-pointer transition'
      : 'px-2 py-1 rounded-md text-[11px] font-medium border bg-[#000000] text-slate-400 border-slate-800 cursor-pointer transition';
    const ctxObj = resolveTickerContext(state.selectedId);
    if (ctxObj) renderHeroChart(ctxObj);
  });
  document.getElementById('toggleLevels')?.addEventListener('click', (e) => {
    state.showLevels = !state.showLevels;
    e.currentTarget.className = state.showLevels
      ? 'px-2 py-1 rounded-md text-[11px] font-medium border bg-emerald-500/15 text-emerald-300 border-emerald-500/40 cursor-pointer transition'
      : 'px-2 py-1 rounded-md text-[11px] font-medium border bg-[#000000] text-slate-400 border-slate-800 cursor-pointer transition';
    const ctxObj = resolveTickerContext(state.selectedId);
    if (ctxObj) renderHeroChart(ctxObj);
  });

  // Fallback canvas crosshair
  const priceCanvas = document.getElementById('priceCanvas');
  if (priceCanvas) {
    priceCanvas.addEventListener('mousemove', (ev) => {
      if (!currentBars.length) return;
      const rect = priceCanvas.getBoundingClientRect();
      const plotW = Math.max(1, rect.width - 76);
      const idx = Math.floor(((ev.clientX - rect.left - 12) / plotW) * currentBars.length);
      if (idx >= 0 && idx < currentBars.length) {
        hoveredBarIdx = idx;
        const b = currentBars[idx];
        const tip = document.getElementById('chartTooltip');
        tip.classList.remove('hidden');
        tip.innerHTML = `O ${b.open.toFixed(2)} &nbsp;H ${b.high.toFixed(2)} &nbsp;L ${b.low.toFixed(2)} &nbsp;C <strong class="${b.close >= b.open ? 'text-emerald-400' : 'text-rose-400'}">${b.close.toFixed(2)}</strong>`;
        const ctxObj = resolveTickerContext(state.selectedId);
        if (ctxObj) drawFallbackCanvasChart(ctxObj);
      }
    });
    priceCanvas.addEventListener('mouseleave', () => {
      hoveredBarIdx = -1;
      document.getElementById('chartTooltip')?.classList.add('hidden');
      const ctxObj = resolveTickerContext(state.selectedId);
      if (ctxObj && !priceCanvas.classList.contains('hidden')) drawFallbackCanvasChart(ctxObj);
    });
  }

  // Right 6 Terminal Tabs & Actions
  document.querySelectorAll('.term-tab').forEach(btn => {
    btn.addEventListener('click', () => switchTerminalTab(btn.dataset.tab));
  });
  document.getElementById('btnJumpDna')?.addEventListener('click', () => switchTerminalTab('dna'));
  document.getElementById('btnCopyPlan')?.addEventListener('click', copySelectedTradePlan);
  document.getElementById('btnCopyPosJson')?.addEventListener('click', copyPositionJsonSnippet);
  document.getElementById('btnLogTrade')?.addEventListener('click', trackSelectedPosition);
  document.getElementById('btnCloseRatioInfo')?.addEventListener('click', () => document.getElementById('ratioInfoBanner').classList.add('hidden'));

  // Statements Tab (Income/Balance/Cashflow & Annual/Quarterly)
  document.querySelectorAll('.fin-stmt-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      state.finStmt = btn.dataset.stmt;
      document.querySelectorAll('.fin-stmt-btn').forEach(b => {
        b.className = b.dataset.stmt === state.finStmt
          ? 'fin-stmt-btn px-2.5 py-1 rounded bg-cyan-500/20 text-cyan-300 cursor-pointer'
          : 'fin-stmt-btn px-2.5 py-1 rounded text-slate-400 hover:text-white cursor-pointer';
      });
      const ctxObj = resolveTickerContext(state.selectedId);
      if (ctxObj) renderFinancialsTab(ctxObj);
    });
  });
  const perOn = 'px-2.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 cursor-pointer';
  const perOff = 'px-2.5 py-0.5 rounded text-slate-400 hover:text-white cursor-pointer';
  document.getElementById('finPeriodAnnual')?.addEventListener('click', () => {
    state.finPeriod = 'annual';
    updateToggleGroup('finPeriodAnnual', 'finPeriodQuarterly', perOn, perOff);
    const ctxObj = resolveTickerContext(state.selectedId);
    if (ctxObj) renderFinancialsTab(ctxObj);
  });
  document.getElementById('finPeriodQuarterly')?.addEventListener('click', () => {
    state.finPeriod = 'quarterly';
    updateToggleGroup('finPeriodQuarterly', 'finPeriodAnnual', perOn, perOff);
    const ctxObj = resolveTickerContext(state.selectedId);
    if (ctxObj) renderFinancialsTab(ctxObj);
  });

  // Alerts Drawer
  const alertsOv = document.getElementById('alertsDrawerOverlay');
  document.getElementById('btnAlertsDrawer')?.addEventListener('click', () => {
    state.alerts.forEach(a => { a.unread = false; });
    renderAlertFeed();
    alertsOv.classList.remove('hidden');
  });
  document.getElementById('btnCloseAlerts')?.addEventListener('click', () => alertsOv.classList.add('hidden'));
  alertsOv?.addEventListener('click', (e) => { if (e.target === alertsOv) alertsOv.classList.add('hidden'); });
  document.getElementById('btnClearAlerts')?.addEventListener('click', () => { state.alerts = []; renderAlertFeed(); });
  document.getElementById('btnDrawerTestAlert')?.addEventListener('click', triggerSimulatedAlert);
  document.getElementById('alertThresholdSelect')?.addEventListener('change', (e) => {
    state.alertThreshold = Number(e.target.value) || 8.0;
    setText('headerThresholdLabel', `≥ ${state.alertThreshold.toFixed(1)} / 10`);
  });
  document.getElementById('scanIntervalSelect')?.addEventListener('change', (e) => {
    state.scanInterval = e.target.value;
    setText('headerIntervalLabel', state.scanInterval);
    updateLiveClockAndCountdown();
  });

  // Portfolio Modal
  const portOv = document.getElementById('portfolioModalOverlay');
  document.getElementById('btnPortfolioModal')?.addEventListener('click', openPortfolioModal);
  document.getElementById('btnClosePortfolio')?.addEventListener('click', closePortfolioModal);
  portOv?.addEventListener('click', (e) => { if (e.target === portOv) closePortfolioModal(); });
  document.getElementById('btnResetPortfolio')?.addEventListener('click', () => {
    state.portfolio = { ...DEFAULT_PORTFOLIO };
    savePortfolio();
    openPortfolioModal();
    renderGuardrails();
    renderTable();
    renderSelectedDetail();
  });
  document.getElementById('portfolioForm')?.addEventListener('submit', (e) => {
    e.preventDefault();
    state.portfolio = {
      nav: Math.max(100000, Number(document.getElementById('inputNav').value) || 1000000),
      cashPct: Math.max(0, Math.min(100, Number(document.getElementById('inputCashPct').value) || 0)),
      stockCount: Math.max(0, Number(document.getElementById('inputStockCount').value) || 0),
      week: Math.max(1, Math.min(8, Number(document.getElementById('inputWeek').value) || 1)),
      violations: Math.max(0, Math.min(3, Number(document.getElementById('inputViolations').value) || 0)),
      session: document.getElementById('inputSession').value || 'HK_OPEN'
    };
    savePortfolio();
    closePortfolioModal();
    renderGuardrails();
    renderTable();
    renderSelectedDetail();
    showToast(state.lang === 'zh' ? '已更新大賽組合與合規試算' : 'Portfolio & Rule Limits Updated', `NAV ${fmtHKDInt(state.portfolio.nav)} • 20% Cap ${fmtHKDInt(state.portfolio.nav * 0.2)}`, 'emerald');
  });

  // Ops Alert Outage Popup Modal
  const dismissOps = () => {
    document.getElementById('opsAlertModalOverlay')?.classList.add('hidden');
    try {
      if (state.opsHealth) sessionStorage.setItem(`ops_dismissed_${state.opsHealth.checked_at_hkt || state.opsHealth.ticket_count}`, '1');
    } catch (e) {}
  };
  document.getElementById('btnCloseOpsModal')?.addEventListener('click', dismissOps);
  document.getElementById('btnDismissOpsModal')?.addEventListener('click', dismissOps);

  // Command-K Spotlight Modal & Global Shortcuts
  const cmdkOv = document.getElementById('cmdkOverlay');
  const cmdkInp = document.getElementById('cmdkInput');
  document.getElementById('btnCloseCmdk')?.addEventListener('click', closeCmdk);
  cmdkOv?.addEventListener('click', (e) => { if (e.target === cmdkOv) closeCmdk(); });
  cmdkInp?.addEventListener('input', (e) => { cmdkActiveIdx = 0; renderCmdkResults(e.target.value); });
  cmdkInp?.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown') { e.preventDefault(); cmdkActiveIdx = Math.min(cmdkItemsCache.length - 1, cmdkActiveIdx + 1); renderCmdkResults(cmdkInp.value); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); cmdkActiveIdx = Math.max(0, cmdkActiveIdx - 1); renderCmdkResults(cmdkInp.value); }
    else if (e.key === 'Enter') { e.preventDefault(); execCmdkItem(cmdkItemsCache[cmdkActiveIdx]); }
  });

  window.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      if (cmdkOv.classList.contains('hidden')) openCmdk(); else closeCmdk();
    } else if (e.key === 'Escape') {
      closeCmdk();
      alertsOv?.classList.add('hidden');
      closePortfolioModal();
      dismissOps();
    }
  });

  window.addEventListener('resize', () => {
    clearTimeout(window.__alphaResizeTimer);
    window.__alphaResizeTimer = setTimeout(resizeAllCharts, 120);
  });
}

document.addEventListener('DOMContentLoaded', () => {
  initEvents();
  applyLanguage();
  safeCreateIcons();
  setInterval(updateLiveClockAndCountdown, 1000);
  loadAllData(false);
});
