const state = { run: null, evalReport: null, selected: 0 };

const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
};

const fmtMs = (ms) => (ms >= 10 ? ms.toFixed(1) + ' ms' : ms.toFixed(2) + ' ms');

function chip(label, value) {
  const node = el('div', 'chip');
  node.append(el('b', null, value));
  node.append(document.createTextNode(label));
  return node;
}

function renderSummary() {
  const accounts = state.run.accounts;
  const steps = accounts.reduce((total, a) => total + a.trace.steps.length, 0);
  const toolCalls = accounts.reduce((total, a) => total + a.trace.totals.tool_calls, 0);
  const drafted = accounts.filter((a) => a.status === 'drafted').length;
  const unsupported = accounts.reduce((total, a) => total + (a.checks.claims_unsupported || 0), 0);
  const claims = accounts.reduce((total, a) => total + (a.checks.claims_checked || 0), 0);
  const summary = document.getElementById('summary');
  summary.innerHTML = '';
  [
    ['accounts', accounts.length],
    ['drafted', drafted],
    ['refused', accounts.length - drafted],
    ['traced steps', steps],
    ['tool calls', toolCalls],
    ['claims in drafts', claims],
    ['unsupported claims', unsupported],
  ].forEach(([label, value]) => summary.append(chip(label, String(value))));
  document.getElementById('policy-hint').textContent =
    'policy: ' + state.run.policy + ' · recorded corpus snapshot · no model calls';
}

function renderList() {
  const list = document.getElementById('account-list');
  list.innerHTML = '';
  state.run.accounts.forEach((account, index) => {
    const button = el('button', 'acct' + (index === state.selected ? ' sel' : ''));
    const head = el('span', 'name', account.company);
    const meta = el('span', 'meta');
    const pill = el('span', 'pill ' + account.status, account.status);
    meta.append(pill, document.createTextNode('  ' + account.reason));
    button.append(head, meta);
    button.addEventListener('click', () => { state.selected = index; renderList(); renderDetail(); });
    list.append(button);
  });
}

function evidenceFromTrace(trace) {
  const facts = [];
  const seen = new Set();
  for (const step of trace.steps) {
    const result = step.result;
    if (result && Array.isArray(result.facts)) {
      for (const fact of result.facts) {
        if (!seen.has(fact.id)) { seen.add(fact.id); facts.push(fact); }
      }
    }
  }
  return facts;
}

function renderTrace(container, account) {
  const section = el('div', 'section');
  section.append(el('h3', null, 'Trace · ' + account.trace.steps.length + ' steps'));
  for (const step of account.trace.steps) {
    const wrap = el('div', 'step');
    const head = el('div', 'step-head');
    head.append(el('span', 'idx', '#' + step.index));
    head.append(el('span', 'phase ' + step.phase, step.phase));
    const plan = el('span', 'plan', step.plan);
    if (step.tool) plan.append(document.createTextNode(' '));
    if (step.tool) {
      const args = el('span', 'args', step.tool + '(' + Object.entries(step.args || {})
        .map(([k, v]) => k + '=' + JSON.stringify(v)).join(', ') + ')');
      plan.append(args);
    }
    head.append(plan);
    const lat = el('span', 'lat', step.tool ? fmtMs(step.latency_ms) : '');
    if (step.attempts > 1) lat.append(document.createTextNode(' · ' + step.attempts + ' attempts'));
    head.append(lat);
    head.addEventListener('click', () => wrap.classList.toggle('open'));
    wrap.append(head);

    const body = el('div', 'step-body');
    if (step.error) {
      body.append(el('div', 'err', step.error.code + ': ' + step.error.message));
    }
    if (step.result !== null && step.result !== undefined) {
      body.append(el('pre', null, JSON.stringify(step.result, null, 2)));
    }
    if (step.memory_delta && step.memory_delta.length) {
      body.append(el('div', 'args', 'remembered: ' + step.memory_delta.join(', ')));
    }
    wrap.append(body);
    section.append(wrap);
  }
  container.append(section);
}

function renderDraft(container, account) {
  const section = el('div', 'section');
  section.append(el('h3', null, account.status === 'drafted' ? 'Draft · never sent' : 'No draft'));
  if (account.status !== 'drafted') {
    section.append(el('p', 'empty', 'Refused (' + account.reason + '). Nothing was written for this account.'));
    container.append(section);
    return;
  }
  const claimByText = new Map(account.claims.map((claim) => [claim.text, claim.evidence_id]));
  const box = el('div', 'msg');
  for (const paragraph of account.message.split('\n\n')) {
    const p = el('p', claimByText.has(paragraph) ? 'claim' : null, paragraph);
    if (claimByText.has(paragraph)) p.append(el('span', 'ev', claimByText.get(paragraph)));
    box.append(p);
  }
  section.append(box);

  const checks = el('div', 'checks');
  const ok = account.checks.ok;
  checks.append(el('div', 'check ' + (ok ? 'ok' : 'bad'), ok ? 'rules passed' : 'rules failed'));
  checks.append(el('div', 'check', account.checks.claims_checked + ' claims checked'));
  checks.append(el('div', 'check', account.checks.claims_supported + ' supported by evidence'));
  checks.append(el('div', 'check', account.checks.words + ' words'));
  section.append(checks);
  container.append(section);
}

function renderEvidence(container, account) {
  const facts = evidenceFromTrace(account.trace);
  const section = el('div', 'section');
  section.append(el('h3', null, 'Evidence · ' + facts.length + ' spans read'));
  if (!facts.length) {
    section.append(el('p', 'empty', 'No pages were read.'));
  }
  for (const fact of facts) {
    const row = el('div', 'step evidence');
    const head = el('div', 'step-head');
    head.append(el('span', 'idx', fact.id));
    head.append(el('span', 'phase', fact.signal ? 'signal' : fact.kind));
    head.append(el('span', 'plan', fact.text));
    head.append(el('span', 'lat', ''));
    row.append(head);
    section.append(row);
  }
  container.append(section);
}

function renderDetail() {
  const account = state.run.accounts[state.selected];
  const detail = document.getElementById('account-detail');
  detail.innerHTML = '';
  detail.append(el('h2', null, account.company));
  const sub = el('p', 'sub');
  sub.append(el('span', 'pill ' + account.status, account.status));
  sub.append(document.createTextNode('  ' + account.reason + ' · ' +
    account.trace.totals.tool_calls + ' tool calls · ' +
    fmtMs(account.trace.totals.latency_ms_p50) + ' p50 · ' +
    account.trace.totals.tokens + ' tokens · $' + account.trace.totals.cost_usd.toFixed(4)));
  detail.append(sub);

  renderDraft(detail, account);
  renderEvidence(detail, account);
  renderTrace(detail, account);
}

function renderEval() {
  const report = state.evalReport;
  const summary = report.summary;
  const box = document.getElementById('eval-summary');
  box.innerHTML = '';
  [
    ['accounts', summary.accounts],
    ['decision accuracy', summary.decision_accuracy],
    ['tool recall', summary.tool_recall],
    ['tool precision', summary.tool_precision],
    ['factuality', summary.factuality],
    ['unsupported claims', summary.claims_unsupported],
    ['forbidden claims', summary.forbidden_claims_in_drafts],
    ['tool errors', summary.tool_errors],
  ].forEach(([label, value]) => box.append(chip(label, String(value))));

  const table = document.getElementById('eval-table');
  table.innerHTML = '';
  const head = el('tr');
  ['Account', 'Should draft', 'Did', 'Decision', 'Tools missing', 'Claims', 'Unsupported'].forEach((label) => {
    head.append(el('th', null, label));
  });
  table.append(head);
  for (const row of report.rows) {
    const tr = el('tr');
    tr.append(el('td', null, row.company));
    tr.append(el('td', null, row.should_draft ? 'yes' : 'no'));
    tr.append(el('td', null, row.status));
    tr.append(el('td', row.decision_ok ? 'yes' : 'no', row.decision_ok ? 'match' : 'miss'));
    tr.append(el('td', null, row.tools_missing.length ? row.tools_missing.join(', ') : 'none'));
    tr.append(el('td', null, String(row.facts.claims)));
    tr.append(el('td', row.facts.unsupported ? 'no' : 'yes', String(row.facts.unsupported)));
    table.append(tr);
  }
  document.getElementById('eval-note').textContent =
    'Set: ' + summary.accounts + ' accounts, ' + summary.drafted + ' drafted, ' + summary.refused + ' refused.';
}

function wireTabs() {
  for (const tab of document.querySelectorAll('.tab')) {
    tab.addEventListener('click', () => {
      for (const other of document.querySelectorAll('.tab')) other.classList.toggle('active', other === tab);
      const name = tab.dataset.tab;
      document.getElementById('view-run').classList.toggle('hidden', name !== 'run');
      document.getElementById('view-eval').classList.toggle('hidden', name !== 'eval');
    });
  }
}

async function main() {
  const [run, evalReport] = await Promise.all([
    fetch('data/run.json').then((r) => r.json()),
    fetch('data/eval.json').then((r) => r.json()),
  ]);
  state.run = run;
  state.evalReport = evalReport;
  wireTabs();
  renderSummary();
  renderList();
  renderDetail();
  renderEval();
}

main();
