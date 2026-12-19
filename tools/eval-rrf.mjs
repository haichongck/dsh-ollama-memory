// ⑨ 多路查询改写 + RRF  vs  现有单路混合检索；⑩ 换模型 A/B
import { DatabaseSync } from 'node:sqlite';

const MODEL = process.env.EMB_MODEL || 'qwen3-embedding:0.6b';
const DB = process.env.HOME + '/.dsh/ollama-memory/memory.db';
const OLLAMA = 'http://127.0.0.1:11434';

const KIND_W = { note:1, constraint:1.15, decision:1.1, artifact:0.95, progress:1, lesson:1 };
const KIND_HL = { constraint:3650, decision:720, artifact:365, note:180, progress:120, lesson:365 };
const cos = (a,b) => { let d=0,na=0,nb=0; const n=Math.min(a.length,b.length);
  for(let i=0;i<n;i++){d+=a[i]*b[i];na+=a[i]*a[i];nb+=b[i]*b[i];} return na&&nb?d/Math.sqrt(na*nb):0; };
const dec = (t,hl) => { const then=Date.parse(String(t).replace(' ','T')+'Z');
  if(!Number.isFinite(then)) return 1; const d=Math.max(0,(Date.now()-then)/86400000); return Math.pow(0.5,d/Math.max(1,hl)); };
const terms = (q) => { const out=new Set();
  for(const raw of String(q).split(/[\s,，、;；:：.。!！?？()（）\[\]【】'"“”‘’]+/)){ if(!raw) continue;
    if(/^[\u4e00-\u9fff]+$/.test(raw)){ if(raw.length<=2) out.add(raw); else for(let i=0;i<raw.length-1;i++) out.add(raw.slice(i,i+2)); }
    else out.add(raw.toLowerCase()); } return [...out].slice(0,12); };
const lex = (ts,c,t) => { if(!ts.length) return 0; const hay=(c+' '+(t||'')).toLowerCase();
  let h=0; for(const x of ts) if(hay.includes(x)) h++; return h/ts.length; };

const db = new DatabaseSync(DB);
const rows = db.prepare('SELECT id,content,tags,embedding,created_at,kind FROM memories WHERE active=1 AND superseded_by IS NULL').all()
  .map(r => ({ ...r, v: JSON.parse(r.embedding) }));

async function embed(texts) {
  const r = await fetch(OLLAMA+'/api/embed', { method:'POST', headers:{'content-type':'application/json'},
    body: JSON.stringify({ model: MODEL, input: texts }) });
  if (!r.ok) throw new Error('embed HTTP '+r.status+' '+(await r.text()).slice(0,120));
  return (await r.json()).embeddings;
}

// —— 评测集（与上次一致）——
let seed=42; const rnd=()=> (seed=(seed*1103515245+12345)&0x7fffffff)/0x7fffffff;
const pool = rows.filter(r=>r.content.length>40);
const set=[];
for(let i=0;i<20;i++){ const r=pool[Math.floor(rnd()*pool.length)];
  const mid=Math.floor(r.content.length/2); const frag=r.content.slice(mid,mid+14).replace(/\s+/g,' ').trim();
  if(frag.length>=6) set.push({q:frag,want:r.id}); }
set.push({q:'PR 249 收录进度',want:213},{q:'MiniMax 出图配额限制',want:301},
  {q:'飞书发文件失败 99992402',want:257},{q:'OpenClaw 重写塔防项目',want:307},
  {q:'游戏平衡技能 目标感三层',want:293});
const has=new Set(rows.map(r=>r.id));
const evalSet=set.filter(x=>has.has(x.want));

// 查询改写视图（无 LLM，规则式）
const STOP = /^(的|了|是|在|和|与|就|都|也|把|被|让|给|对|从|到|一个|这个|那个|怎么|如何|什么|为什么|可以|需要|请|帮|看|下)$/;
function views(q) {
  const raw = String(q).trim();
  const cn = raw.match(/[\u4e00-\u9fff]{2,}/g) || [];
  const en = raw.match(/[A-Za-z0-9_#.\-]{2,}/g) || [];
  const kw = [...cn.filter(w=>!STOP.test(w)), ...en].join(' ');
  const bin = terms(raw).join(' ');
  return [...new Set([raw, kw || raw, bin || raw])].slice(0, 3);
}

function rankSemantic(qv, limit=50) {
  return rows.map(r => ({ id:r.id, s:(cos(qv,r.v)*dec(r.created_at, KIND_HL[r.kind]??180)*(KIND_W[r.kind]||1)) }))
    .sort((a,b)=>b.s-a.s).slice(0,limit);
}
// v1.3 现状：语义 + 0.25×词法（加性），再按 kind 衰减
function rankHybrid(qv, q, limit=50) {
  const ts = terms(q);
  return rows.map(r => {
    const base = cos(qv, r.v) * dec(r.created_at, KIND_HL[r.kind] ?? 180) * (KIND_W[r.kind] || 1);
    return { id: r.id, s: base + 0.25 * lex(ts, r.content, r.tags) };
  }).sort((a,b)=>b.s-a.s).slice(0,limit);
}
function rankLexical(q, limit=50) {
  const ts = terms(q);
  return rows.map(r => ({ id:r.id, s: lex(ts, r.content, r.tags) * dec(r.created_at, KIND_HL[r.kind]??180) }))
    .sort((a,b)=>b.s-a.s).slice(0,limit);
}
function rrf(lists, k=60, limit=5) {
  const acc = new Map();
  for (const list of lists) list.forEach((it, i) => {
    acc.set(it.id, (acc.get(it.id)||0) + 1/(k + i + 1));
  });
  return [...acc.entries()].map(([id,s])=>({id,s})).sort((a,b)=>b.s-a.s).slice(0,limit);
}

async function runVariant(name, fn) {
  let mrr=0, hit=0, ms=0;
  for (const it of evalSet) {
    const t0 = process.hrtime.bigint();
    const top = await fn(it.q);
    ms += Number(process.hrtime.bigint()-t0)/1e6;
    const idx = top.findIndex(x=>x.id===it.want);
    if (idx===0){mrr+=1;hit++;} else if (idx>0) mrr+=1/(idx+1);
  }
  const n=evalSet.length;
  console.log(`  ${name.padEnd(30)} MRR@5 ${(mrr/n).toFixed(3)}  Recall@5 ${(hit/n*100).toFixed(0)}%  ${(ms/n).toFixed(0)} ms/次`);
  return { mrr:mrr/n, recall:hit/n, ms:ms/n };
}

const qvCache = new Map();
async function qvec(t) { if(!qvCache.has(t)) qvCache.set(t, (await embed([t]))[0]); return qvCache.get(t); }

console.log(`模型: ${MODEL} | 库: ${rows.length} 活跃条 | 评测集 ${evalSet.length} 条`);

await runVariant('纯语义（对照，=旧基线）', async (q) => rankSemantic(await qvec(q)).slice(0,5));
await runVariant('单路 hybrid（v1.3 现状）', async (q) => rankHybrid(await qvec(q), q).slice(0,5));

await runVariant('RRF 3视图(语义)', async (q) => {
  const vs = views(q);
  const lists = [];
  for (const v of vs) lists.push(rankSemantic(await qvec(v)));
  lists.push(rankLexical(q));
  return rrf(lists, 60, 5);
});
await runVariant('RRF 3视图(每路都 hybrid)', async (q) => {
  const vs = views(q);
  const lists = [];
  for (const v of vs) lists.push(rankHybrid(await qvec(v), v));
  lists.push(rankLexical(q));
  return rrf(lists, 60, 5);
});

// 条件触发：阈值扫描
for (const TH of [0.55, 0.65, 0.75, 0.85]) {
  await runVariant(`hybrid + 低置信RRF(<${TH})`, async (q) => {
    const qv = await qvec(q);
    const base = rankHybrid(qv, q);
    if ((base[0] ? base[0].s : 0) >= TH) return base.slice(0, 5);
    const vs = views(q);
    const lists = [];
    for (const v of vs) lists.push(rankHybrid(await qvec(v), v));
    lists.push(rankLexical(q));
    return rrf(lists, 60, 5);
  });
}
if (false) await runVariant('dummy', async (q) => {
  const qv = await qvec(q);
  const base = rankHybrid(qv, q);
  const top1Raw = base[0] ? base[0].s : 0;
  if (top1Raw >= 0.55) return base.slice(0, 5);
  const vs = views(q);
  const lists = [];
  for (const v of vs) lists.push(rankHybrid(await qvec(v), v));
  lists.push(rankLexical(q));
  return rrf(lists, 60, 5);
});

await runVariant('RRF 3视图 + 词法权重×2', async (q) => {
  const vs = views(q);
  const lists = [];
  for (const v of vs) lists.push(rankSemantic(await qvec(v)));
  lists.push(rankLexical(q)); lists.push(rankLexical(q));   // 词法重复两路 ≈ 加倍权重
  return rrf(lists, 60, 5);
});
