// k6 stress test for the Healthcare Graph RAG API.
//
//   BASE_URL=https://<app>.azurecontainerapps.io k6 run tests/load/k6_stress_test.js
//
// Ramp 50 -> 500 -> 1000 VUs. Traffic mix (override with env):
//   REPEAT_RATIO (default 0.7): fraction of requests drawn from the fixed eval-query pool -> semantic-cache hits
//   the rest are unique rephrasings (cache misses that must run retrieval + synthesis)
// Thresholds follow the acceptance KPIs: P95 < 2500 ms overall, < 400 ms on cache hits, errors < 1%.
//
// Reports: set K6_WEB_DASHBOARD=true K6_WEB_DASHBOARD_EXPORT=tests/load/results/k6_report.html for the HTML report;
// the JSON summary is always written to tests/load/results/k6_summary.json by handleSummary().
import http from 'k6/http';
import { check, sleep } from 'k6';
import { Trend, Rate, Counter } from 'k6/metrics';

const BASE = __ENV.BASE_URL || 'http://localhost:8000';
const REPEAT = parseFloat(__ENV.REPEAT_RATIO || '0.7');
const SCALE = parseFloat(__ENV.VU_SCALE || '1');          // e.g. VU_SCALE=0.1 for a smoke run
const TSCALE = parseFloat(__ENV.TIME_SCALE || '1');       // e.g. TIME_SCALE=0.1 shortens every stage
const POOL = JSON.parse(open('./queries.json'));
const MODIFIERS = ['in an adult patient', 'per our formulary', 'according to the guideline', 'for a hospitalised patient',
                   'under current policy', 'for an elderly patient', 'with renal impairment', 'in outpatient care'];

const cacheHitLatency = new Trend('query_latency_cache_hit', true);
const cacheMissLatency = new Trend('query_latency_cache_miss', true);
const cacheHits = new Rate('cache_hit_rate');
const degraded = new Rate('degraded_rate');
const breakerOpen = new Counter('breaker_open_observed');

const vu = (n) => Math.max(1, Math.round(n * SCALE));
const dur = (s) => `${Math.max(1, Math.round(s * TSCALE))}s`;
export const options = {
  scenarios: {
    ramp: {
      executor: 'ramping-vus',
      startVUs: 0,
      gracefulRampDown: '10s',
      stages: [
        { duration: dur(30), target: vu(50) },    // warm-up
        { duration: dur(60), target: vu(50) },
        { duration: dur(60), target: vu(500) },   // ramp
        { duration: dur(60), target: vu(500) },
        { duration: dur(60), target: vu(1000) },  // spike
        { duration: dur(90), target: vu(1000) },  // hold at peak
        { duration: dur(30), target: 0 },
      ],
    },
    watcher: {                                   // 1 VU sampling /health to see the circuit breaker / hop cap react
      executor: 'constant-vus', vus: 1, duration: dur(390), exec: 'watch',
    },
  },
  thresholds: {
    'http_req_duration{endpoint:query}': ['p(95)<2500'],
    'query_latency_cache_hit': ['p(95)<400'],
    'http_req_failed{endpoint:query}': ['rate<0.01'],
    'checks{check:answered}': ['rate>0.99'],
  },
};

function pick() {
  const base = POOL[Math.floor(Math.random() * POOL.length)];
  if (Math.random() < REPEAT) return base;
  return base.replace(/\?$/, '') + ' ' + MODIFIERS[Math.floor(Math.random() * MODIFIERS.length)] + ' #' + Math.floor(Math.random() * 1e6) + '?';
}

export default function () {
  const res = http.post(`${BASE}/query`, JSON.stringify({ query: pick() }), {
    headers: { 'Content-Type': 'application/json' }, tags: { endpoint: 'query' }, timeout: '30s',
  });
  let body = {};
  try { body = res.json(); } catch (e) { /* non-JSON (5xx / timeout) is counted by the check below */ }
  check(res, { 'status 200': (r) => r.status === 200 }, { check: 'status' });
  check(res, { 'has answer': (r) => r.status === 200 && typeof body.answer === 'string' && body.answer.length > 0 && !body.error },
        { check: 'answered' });
  if (res.status === 200) {
    cacheHits.add(!!body.cache_hit);
    degraded.add(!!body.degraded);
    (body.cache_hit ? cacheHitLatency : cacheMissLatency).add(res.timings.duration);
  }
  sleep(0.5 + Math.random());                    // think time
}

export function watch() {
  const r = http.get(`${BASE}/health`, { tags: { endpoint: 'health' } });
  if (r.status === 200 || r.status === 503) {
    const h = r.json();
    if (h.breaker === 'open') breakerOpen.add(1);
    console.log(`health t=${new Date().toISOString()} breaker=${h.breaker} hop_cap=${h.hop_cap}`);
  }
  sleep(5);
}

export function handleSummary(data) {
  return {
    'tests/load/results/k6_summary.json': JSON.stringify(data, null, 2),
    stdout: `\nP95 query ${(data.metrics['http_req_duration{endpoint:query}']?.values['p(95)'] ?? NaN).toFixed(0)} ms | ` +
            `cache-hit P95 ${(data.metrics.query_latency_cache_hit?.values['p(95)'] ?? NaN).toFixed(0)} ms | ` +
            `failed ${(100 * (data.metrics['http_req_failed{endpoint:query}']?.values.rate ?? 0)).toFixed(2)}%\n`,
  };
}
