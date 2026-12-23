// P0 检索评测：本地记忆库 + 25 条正例（20 条记忆片段 + 5 条自然查询）+ 7 条无关查询。
// 指标：MRR@5 / Top-1 命中 / Recall@5（真正统计 top5 内）/ 无关查询拒答率。
import { DatabaseSync } from 'node:sqlite';
import {
  decodeVector,
  cosine,
  queryTerms,
  backgroundStats,
  rankCandidates,
  dedupeBySimilarity,
} from '../memcore.js';

const DB = process.env.HOME + '/.dsh/ollama-memory/memory.db';
const OLLAMA = 'http://127.0.0.1:11434';
const MODEL = process.env.EMB_MODEL || 'qwen3-embedding:0.6b';

const db = new DatabaseSync(DB, { readOnly: true });
const rows = db
  .prepare(
    'SELECT id, content, tags, created_at, kind, hits, vec, embedding ' +
    'FROM memories WHERE active = 1 AND superseded_by IS NULL'
  )
  .all()
  .map((r) => ({ ...r, v: decodeVector(r.vec) ?? decodeVector(r.embedding) }))
  .filter((r) => r.v);
db.close();

const vectors = new Map(rows.map((r) => [r.id, r.v]));
const stats = backgroundStats(rows.map((r) => r.v));

async function embed(text) {
  const res = await fetch(OLLAMA + '/api/embed', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model: MODEL, input: [text] }),
  });
  if (!res.ok) throw new Error(`embed HTTP ${String(res.status)}`);
  return (await res.json()).embeddings[0];
}

async function search(query, limit = 5) {
  const qv = await embed(query);
  const candidates = rows.map((r) => ({
    id: r.id,
    content: r.content,
    tags: r.tags,
    kind: r.kind,
    createdAt: r.created_at,
    hits: Number(r.hits ?? 0),
    similarity: cosine(qv, r.v),
    stale: false,
  }));
  const ranked = rankCandidates(candidates, {
    terms: queryTerms(query),
    baseHalfLife: 180,
    stats,
    lexicalMinScore: 0.4,
    vectorMinZ: 1.6,
    vectorMinMargin: 0.015,
  });
  return dedupeBySimilarity(ranked.items, limit, vectors);
}

let seed = 42;
const rnd = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;
const pool = rows.filter((r) => r.content.length > 40);
const positiveSet = [];
for (let i = 0; i < 20; i += 1) {
  const r = pool[Math.floor(rnd() * pool.length)];
  const mid = Math.floor(r.content.length / 2);
  const frag = r.content.slice(mid, mid + 14).replace(/\s+/g, ' ').trim();
  if (frag.length >= 6) positiveSet.push({ q: frag, want: r.id });
}
positiveSet.push(
  { q: 'PR 249 收录进度', want: 213 },
  { q: 'MiniMax 出图配额限制', want: 301 },
  { q: '飞书发文件失败 99992402', want: 257 },
  { q: 'OpenClaw 重写塔防项目', want: 307 },
  { q: '游戏平衡技能 目标感三层', want: 293 },
);
const ids = new Set(rows.map((r) => r.id));
const positiveEval = positiveSet.filter((x) => ids.has(x.want));
const negatives = [
  '火星探测器轨道计算',
  '酸面包烘焙配方',
  '今天天气怎么样',
  'xyzzy plugh quux 不存在的内容',
  '量子色动力学里的胶子自旋',
  'how to bake sourdough bread',
  '如何用 Rust 写异步代理',
];

let mrr = 0;
let top1 = 0;
let recall5 = 0;
let abstain = 0;
for (const it of positiveEval) {
  const picked = await search(it.q, 5);
  if (picked.length === 0) abstain += 1;
  const idx = picked.findIndex((x) => x.id === it.want);
  if (idx >= 0) {
    mrr += 1 / (idx + 1);
    recall5 += 1;
    if (idx === 0) top1 += 1;
  }
}

let negAbstain = 0;
for (const q of negatives) {
  const picked = await search(q, 5);
  if (picked.length === 0) negAbstain += 1;
}

console.log(JSON.stringify({
  model: MODEL,
  activeRows: rows.length,
  positives: positiveEval.length,
  negatives: negatives.length,
  mrr5: Number((mrr / positiveEval.length).toFixed(3)),
  top1: Number((top1 / positiveEval.length).toFixed(3)),
  recall5: Number((recall5 / positiveEval.length).toFixed(3)),
  positiveAbstain: abstain,
  negativeAbstain: negAbstain,
  negativeReturned: negatives.length - negAbstain,
  background: {
    mean: Number(stats.mean.toFixed(4)),
    std: Number(stats.std.toFixed(4)),
    sampledPairs: stats.count,
  },
}, null, 2));
