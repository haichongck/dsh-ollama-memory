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
 *
 * v1.4 P0（2026-12-23）：
 *   · 词法锚点优先：先按词法命中分档，向量只做候选补充，不能把强词法命中挤掉；
 *   · 向量置信门槛：用库内两两余弦的背景均值/方差计算 z-score，并要求 top1-top2 有间隔；
 *   · 无相关结果时拒答（items=[] + abstained），不再硬返回 Top-K；
 *   · 词法切词加停用词、英文词边界，tags 命中的权重略高于 content。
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

/** P0 默认门槛；插件 Config 可覆盖。 */
export const LEXICAL_MIN_SCORE_DEFAULT = 0.4;
export const VECTOR_MIN_Z_DEFAULT = 1.6;
export const VECTOR_MIN_MARGIN_DEFAULT = 0.015;
/** 库太小时背景统计不可用时的回退值（query-doc 余弦背景）。 */
const BG_DEFAULT_MEAN = 0.45;
const BG_DEFAULT_STD = 0.12;

/** 中文查询切二元后的常用虚词/泛词，避免“怎么/内容”等制造假命中。 */
const CN_STOP = new Set([
  '怎么', '么样', '如何', '什么', '为什', '是什', '可以', '需要',
  '一个', '这个', '那个', '哪些', '哪个', '是否', '有没有',
  '我们', '你们', '他们', '她们', '它们', '现在', '已经',
  '还是', '或者', '不是', '就是', '如果', '然后', '因为', '所以',
  '但是', '比较', '进行', '通过', '关于', '对于', '以及', '以上',
  '以下', '一下', '帮我', '请问', '谢谢',
  '内容', '东西', '问题', '情况', '部分', '时候', '方面', '方式',
  '办法', '地方', '事情', '存在', '不存', '在的', '的内', '没有',
  '不能', '不会', '不要', '可能', '应该', '一直', '真的', '好的',
  '是的', '对的',
]);

/** 英文虚词（小写）。 */
const EN_STOP = new Set([
  'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
  'do', 'does', 'did', 'to', 'of', 'in', 'on', 'for', 'and', 'or', 'but',
  'with', 'from', 'by', 'at', 'as', 'it', 'this', 'that', 'these', 'those',
  'i', 'you', 'we', 'they', 'he', 'she', 'me', 'my', 'our', 'your', 'his',
  'her', 'its', 'their', 'how', 'what', 'why', 'when', 'where', 'which', 'who',
  'can', 'could', 'should', 'would', 'will', 'may', 'might', 'please', 'help',
  'tell', 'show', 'find', 'get', 'use', 'using', 'used', 'about', 'into',
  'over', 'under', 'again', 'then', 'than', 'not', 'no', 'yes', 'if', 'so',
  'such', 'have', 'has', 'had', 'there', 'here', 'any', 'some', 'all', 'more',
  'most', 'other', 'only', 'just', 'also', 'very', 'too', 'up', 'down', 'out',
  'off', 'before', 'after', 'above', 'below', 'between', 'through', 'against',
  'within', 'without',
]);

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
 * 查询切词：英文按分隔符切并去停用词；纯中文切二元并去常用虚词/泛词。
 * 词法兜底与混合检索共用同一套切法，保证两条路径口径一致。
 */
export function queryTerms(query) {
  const terms = new Set();
  const rawQuery = String(query ?? '').trim().toLowerCase();
  for (const raw of rawQuery.split(/[\s,，、;；:：.。!！?？()（）[\]【】'"“”‘’]+/)) {
    if (!raw) continue;
    if (/^[\u4e00-\u9fff]+$/.test(raw)) {
      if (raw.length <= 2) {
        if (!CN_STOP.has(raw)) terms.add(raw);
      } else {
        for (let i = 0; i < raw.length - 1; i += 1) {
          const bigram = raw.slice(i, i + 2);
          if (!CN_STOP.has(bigram)) terms.add(bigram);
        }
      }
    } else if (raw.length >= 1 && !EN_STOP.has(raw)) {
      terms.add(raw);
    }
  }
  return [...terms].slice(0, 12);
}

/** 英文/数字词项按完整词边界匹配；中文等其余词项按子串匹配。 */
function hasTerm(haystack, term) {
  if (!term) return false;
  if (/[\u4e00-\u9fff]/.test(term)) return haystack.includes(term);
  if (/^[a-z0-9][a-z0-9._-]*$/.test(term)) {
    const isWordChar = (ch) => ch >= 'a' && ch <= 'z' || ch >= '0' && ch <= '9';
    let from = 0;
    while (true) {
      const idx = haystack.indexOf(term, from);
      if (idx === -1) return false;
      const before = idx > 0 ? haystack[idx - 1] : '';
      const after = idx + term.length < haystack.length ? haystack[idx + term.length] : '';
      if ((!before || !isWordChar(before)) && (!after || !isWordChar(after))) return true;
      from = idx + 1;
    }
  }
  return haystack.includes(term);
}

/**
 * 词法命中率（0..1）：content 命中权重 1，tags 命中略高（1.15），
 * 避免 curation 过的 tags 被长正文稀释；所有词都命中时封顶 1。
 */
export function lexicalScore(terms, content, tags) {
  if (!Array.isArray(terms) || terms.length === 0) return 0;
  const hay = String(content ?? '').toLowerCase();
  const tagHay = String(tags ?? '').toLowerCase();
  let hit = 0;
  for (const term of terms) {
    if (hasTerm(hay, term)) hit += 1;
    else if (hasTerm(tagHay, term)) hit += 1.15;
  }
  return Math.min(1, hit / terms.length);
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
 * 估算库内向量两两余弦的背景均值和标准差。
 * 活跃条目很多时确定性抽样（最多 maxPairs 对），只用于向量置信门槛，不阻塞检索。
 */
export function backgroundStats(vectors, maxPairs = 1024) {
  const list = (Array.isArray(vectors) ? vectors : []).filter((v) => v && v.length > 0);
  const n = list.length;
  if (n < 2) return { mean: BG_DEFAULT_MEAN, std: BG_DEFAULT_STD, count: 0 };
  const sims = [];
  const totalPairs = (n * (n - 1)) / 2;
  if (totalPairs <= maxPairs) {
    for (let i = 0; i < n; i += 1) {
      for (let j = i + 1; j < n; j += 1) sims.push(cosine(list[i], list[j]));
    }
  } else {
    // 固定种子线性同余，保证同一库每次构建得到相同的校准值。
    let state = 0x9e3779b9;
    const rand = () => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      return state / 4294967296;
    };
    for (let k = 0; k < maxPairs; k += 1) {
      let i = Math.floor(rand() * n);
      let j = Math.floor(rand() * n);
      if (i === j) j = (j + 1) % n;
      if (i > j) [i, j] = [j, i];
      sims.push(cosine(list[i], list[j]));
    }
  }
  let sum = 0;
  let sum2 = 0;
  for (const s of sims) {
    sum += s;
    sum2 += s * s;
  }
  const mean = sum / sims.length;
  const variance = Math.max(0, sum2 / sims.length - mean * mean);
  return { mean, std: Math.sqrt(variance), count: sims.length };
}

/** 余弦相对库背景的标准分；std 有下限，防止极小样本产生无穷大 z。 */
export function vectorZ(similarity, stats) {
  const mean = Number.isFinite(stats?.mean) ? stats.mean : BG_DEFAULT_MEAN;
  const std = Math.max(Number.isFinite(stats?.std) ? stats.std : BG_DEFAULT_STD, 0.02);
  return (Number(similarity) - mean) / std;
}

/**
 * P0 排序：
 *   1. 词法命中达到 lexicalMinScore 的条目是锚点层，永远排在纯向量候选之前；
 *   2. 只有在 top1 的 cos z-score 达到门槛且 top1-top2 余弦间隔达标时，
 *      才放行语义候选；否则无词法命中就整体拒答（mode='abstain'）。
 * 返回的 items 已按“词法锚点层 → 向量候选层”排序，调用方再按 limit 去重截断。
 */
export function rankCandidates(candidates, {
  terms = [],
  baseHalfLife = 180,
  stats,
  lexicalMinScore = LEXICAL_MIN_SCORE_DEFAULT,
  vectorMinZ = VECTOR_MIN_Z_DEFAULT,
  vectorMinMargin = VECTOR_MIN_MARGIN_DEFAULT,
} = {}) {
  if (!Array.isArray(candidates) || candidates.length === 0) {
    return { items: [], mode: 'abstain', top1Z: null, top1Margin: 0, vectorPass: false };
  }
  const enriched = candidates.map((c) => {
    const lexical = lexicalScore(terms, c.content, c.tags);
    return {
      ...c,
      lexicalScore: lexical,
      vectorZ: vectorZ(c.similarity, stats),
      score: finalScore({
        similarity: c.similarity,
        createdAt: c.createdAt,
        kind: c.kind,
        content: c.content,
        tags: c.tags,
        terms,
        hits: c.hits,
        baseHalfLife,
      }),
    };
  });

  const lexical = enriched
    .filter((c) => c.lexicalScore >= lexicalMinScore)
    .sort((a, b) => b.score - a.score || b.similarity - a.similarity);
  const bySim = [...enriched].sort((a, b) => b.similarity - a.similarity);
  const top1 = bySim[0];
  const top2 = bySim[1];
  const top1Z = top1 ? top1.vectorZ : null;
  const top1Margin = top1 && top2 ? top1.similarity - top2.similarity : 0;
  const vectorPass = Boolean(top1 && top1Z >= vectorMinZ && top1Margin >= vectorMinMargin);
  const vector = vectorPass
    ? bySim.filter((c) => c.vectorZ >= vectorMinZ).sort((a, b) => b.score - a.score || b.similarity - a.similarity)
    : [];

  const items = [];
  const seen = new Set();
  for (const c of [...lexical, ...vector]) {
    if (seen.has(c.id)) continue;
    seen.add(c.id);
    items.push({ ...c, matchedBy: c.lexicalScore >= lexicalMinScore ? 'lexical' : 'vector' });
  }
  return {
    items,
    mode: lexical.length > 0 ? 'lexical' : (vector.length > 0 ? 'vector' : 'abstain'),
    top1Z,
    top1Margin,
    vectorPass,
  };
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
