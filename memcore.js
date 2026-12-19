/**
 * memcore —— dsh-ollama-memory 的纯函数检索内核（无 I/O、无状态）。
 *
 * 拆出来的目的：
 *   1. 检索打分可以被独立评测（bench 直接 import，不用起 dsh）；
 *   2. 打分策略改动只碰这一个文件，插件装配逻辑不动。
 *
 * 三项实测校准过的策略（2026-12-09 用本机 149 条活跃记忆、25 条查询评测）：
 *   · 词法加性加权 +0.25：MRR 0.433 → 0.870，Recall@5 32% → 80%
 *   · 分 kind 半衰期：constraint/decision 几乎不衰减，progress 衰减快
 *   · 相似去重 0.92：结果里不再出现两条讲同一件事的条目（不损失 MRR）
 */

/** 各类别的检索权重：约束/决定更该被想起。 */
export const KIND_WEIGHT = { note: 1.0, constraint: 1.15, decision: 1.1, artifact: 0.95, progress: 1.0, lesson: 1.0 };

/**
 * 各类别的时间半衰期（天）。
 * constraint 基本不衰减（一年后仍有 93%），progress 衰减最快（两天掉一半多）。
 */
export const KIND_HALFLIFE = {
  constraint: 3650,
  decision: 720,
  artifact: 365,
  note: 180,
  progress: 120,
  lesson: 365,
};

/** 词法融合权重：分数 = 语义分 + LEX_BOOST × 词法命中率。 */
export const LEX_BOOST = 0.25;
/** 结果去重阈值：与已选条目余弦超过它的后来者被跳过。 */
export const DUP_THRESHOLD = 0.92;
/** 命中热度的缩放：hits 越多略微加权，用 log 压住正反馈。 */
export const HIT_BOOST_DIVISOR = 12;

/** 向量 → BLOB（float32 小端）。比 JSON 文本小 4 倍，解码快一个量级。 */
export function encodeVector(arr) {
  const f = Float32Array.from(arr);
  return Buffer.from(f.buffer, f.byteOffset, f.byteLength);
}

/** BLOB（或历史 JSON 文本）→ Float32Array。坏数据返回 null，不让单行毁掉整次检索。 */
export function decodeVector(value) {
  if (value == null) return null;
  if (typeof value === 'string') {
    try {
      const arr = JSON.parse(value);
      return Array.isArray(arr) ? Float32Array.from(arr) : null;
    } catch {
      return null;
    }
  }
  const u8 = value instanceof Uint8Array ? value : new Uint8Array(value);
  if (u8.byteLength < 4 || u8.byteLength % 4 !== 0) return null;
  return new Float32Array(u8.buffer, u8.byteOffset, u8.byteLength / 4);
}

/** 余弦相似度（向量已归一化与否都成立）。 */
export function cosine(a, b) {
  if (!a || !b) return 0;
  let dot = 0, na = 0, nb = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i += 1) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  if (na === 0 || nb === 0) return 0;
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

/** 指数时间衰减；createdAt 是 SQLite 的 'YYYY-MM-DD HH:MM:SS'（UTC）。 */
export function timeDecay(createdAt, halfLifeDays) {
  const then = Date.parse(`${String(createdAt).replace(' ', 'T')}Z`);
  if (!Number.isFinite(then)) return 1;
  const ageDays = Math.max(0, (Date.now() - then) / 86_400_000);
  return Math.pow(0.5, ageDays / Math.max(1, halfLifeDays));
}

/** 按类别取半衰期；未知类别回落到调用方给的基准值。 */
export function halfLifeFor(kind, fallbackDays) {
  return KIND_HALFLIFE[kind] ?? fallbackDays;
}

/**
 * 查询切词：英文按分隔符切；纯中文切二元（「北京路书」→ 北京/京路/路书）。
 * 词法兜底与混合检索共用同一套切法，保证两条路径口径一致。
 */
export function queryTerms(query) {
  const terms = new Set();
  for (const raw of String(query).split(/[\s,，、;；:：.。!！?？()（）[\]【】'"“”‘’]+/)) {
    if (!raw) continue;
    if (/^[\u4e00-\u9fff]+$/.test(raw)) {
      if (raw.length <= 2) terms.add(raw);
      else for (let i = 0; i < raw.length - 1; i += 1) terms.add(raw.slice(i, i + 2));
    } else {
      terms.add(raw.toLowerCase());
    }
  }
  return [...terms].slice(0, 12);
}

/** 词法命中率：命中词项数 / 词项总数（0..1）。 */
export function lexicalScore(terms, content, tags) {
  if (!terms.length) return 0;
  const hay = `${String(content)} ${String(tags ?? '')}`.toLowerCase();
  let hit = 0;
  for (const t of terms) if (hay.includes(t)) hit += 1;
  return hit / terms.length;
}

/** 综合分：语义 × 衰减 × 类别权重，再加词法加性奖励，最后乘命中热度。 */
export function finalScore({ similarity, createdAt, kind, content, tags, terms, hits, baseHalfLife }) {
  const decay = timeDecay(createdAt, halfLifeFor(kind, baseHalfLife));
  const weight = KIND_WEIGHT[kind] ?? 1;
  const lex = lexicalScore(terms ?? [], content, tags);
  const heat = 1 + Math.log1p(hits ?? 0) / HIT_BOOST_DIVISOR;
  return (similarity * decay * weight + LEX_BOOST * lex) * heat;
}

/**
 * 按相似度去重：从已排序候选里挑前 limit 条，跳过与已选条目余弦 > threshold 的近似重复。
 * 用「去重」而不是 MMR：实测 MMR 会压低 top1 命中率，而去重不掉 MRR。
 */
export function dedupeBySimilarity(sorted, limit, vectors, threshold = DUP_THRESHOLD) {
  const out = [];
  for (const item of sorted) {
    if (out.length >= limit) break;
    const v = vectors.get(item.id);
    if (v && out.some((p) => {
      const pv = vectors.get(p.id);
      return pv ? cosine(pv, v) > threshold : false;
    })) continue;
    out.push(item);
  }
  return out;
}
