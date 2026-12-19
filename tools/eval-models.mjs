// ⑩ 模型 A/B：qwen3-embedding:0.6b vs bge-m3-q8（同一评测集、同一打分策略）
import { DatabaseSync } from 'node:sqlite';
const DB = process.env.HOME + '/.dsh/ollama-memory/memory.db';
const OLLAMA = 'http://127.0.0.1:11434';
const KIND_W = { note:1, constraint:1.15, decision:1.1, artifact:0.95, progress:1, lesson:1 };
const KIND_HL = { constraint:3650, decision:720, artifact:365, note:180, progress:120, lesson:365 };
const cos=(a,b)=>{let d=0,na=0,nb=0;const n=Math.min(a.length,b.length);for(let i=0;i<n;i++){d+=a[i]*b[i];na+=a[i]*a[i];nb+=b[i]*b[i];}return na&&nb?d/Math.sqrt(na*nb):0;};
const dec=(t,hl)=>{const th=Date.parse(String(t).replace(' ','T')+'Z');if(!Number.isFinite(th))return 1;const d=Math.max(0,(Date.now()-th)/86400000);return Math.pow(0.5,d/Math.max(1,hl));};
const terms=(q)=>{const o=new Set();for(const raw of String(q).split(/[\s,，、;；:：.。!！?？()（）\[\]【】'"“”‘’]+/)){if(!raw)continue;
  if(/^[\u4e00-\u9fff]+$/.test(raw)){if(raw.length<=2)o.add(raw);else for(let i=0;i<raw.length-1;i++)o.add(raw.slice(i,i+2));}else o.add(raw.toLowerCase());}return[...o].slice(0,12);};
const lex=(ts,c,t)=>{if(!ts.length)return 0;const h=(c+' '+(t||'')).toLowerCase();let n=0;for(const x of ts)if(h.includes(x))n++;return n/ts.length;};

const db=new DatabaseSync(DB);
const rows=db.prepare('SELECT id,content,tags,created_at,kind FROM memories WHERE active=1 AND superseded_by IS NULL').all();
let seed=42;const rnd=()=>(seed=(seed*1103515245+12345)&0x7fffffff)/0x7fffffff;
const pool=rows.filter(r=>r.content.length>40);const set=[];
for(let i=0;i<20;i++){const r=pool[Math.floor(rnd()*pool.length)];const mid=Math.floor(r.content.length/2);
  const frag=r.content.slice(mid,mid+14).replace(/\s+/g,' ').trim();if(frag.length>=6)set.push({q:frag,want:r.id});}
set.push({q:'PR 249 收录进度',want:213},{q:'MiniMax 出图配额限制',want:301},{q:'飞书发文件失败 99992402',want:257},
  {q:'OpenClaw 重写塔防项目',want:307},{q:'游戏平衡技能 目标感三层',want:293});
const has=new Set(rows.map(r=>r.id));const evalSet=set.filter(x=>has.has(x.want));

async function embedBatch(model, texts) {
  const out=[]; for(let i=0;i<texts.length;i+=16){
    const r=await fetch(OLLAMA+'/api/embed',{method:'POST',headers:{'content-type':'application/json'},
      body:JSON.stringify({model,input:texts.slice(i,i+16)})});
    if(!r.ok) throw new Error(model+' HTTP '+r.status);
    out.push(...(await r.json()).embeddings);
  } return out;
}

async function evaluate(model) {
  const docVecs = await embedBatch(model, rows.map(r=>r.content));
  const qVecs = await embedBatch(model, evalSet.map(x=>x.q));
  let mrrSem=0, hitSem=0, mrrHy=0, hitHy=0, ms=0;
  for (let k=0;k<evalSet.length;k++){
    const q=evalSet[k].q, want=evalSet[k].want, qv=qVecs[k];
    const ts=terms(q);
    const sem=[], hy=[];
    for (let i=0;i<rows.length;i++){
      const r=rows[i], sim=cos(qv,docVecs[i]), dl=dec(r.created_at,KIND_HL[r.kind]??180), w=KIND_W[r.kind]||1;
      sem.push({id:r.id,s:sim*dl*w});
      hy.push({id:r.id,s:sim*dl*w+0.25*lex(ts,r.content,r.tags)});
    }
    sem.sort((a,b)=>b.s-a.s); hy.sort((a,b)=>b.s-a.s);
    const i1=sem.findIndex(x=>x.id===want), i2=hy.findIndex(x=>x.id===want);
    if(i1===0){mrrSem+=1;hitSem++;}else if(i1>0)mrrSem+=1/(i1+1);
    if(i2===0){mrrHy+=1;hitHy++;}else if(i2>0)mrrHy+=1/(i2+1);
  }
  // 查询嵌入延迟（含模型装载后稳态）
  for (const x of evalSet.slice(0,5)){const t0=process.hrtime.bigint();await embedBatch(model,[x.q]);ms+=Number(process.hrtime.bigint()-t0)/1e6;}
  return { sem:{mrr:mrrSem/evalSet.length,recall:hitSem/evalSet.length},
           hy:{mrr:mrrHy/evalSet.length,recall:hitHy/evalSet.length}, ms:ms/5, dims:docVecs[0].length };
}

for (const m of ['qwen3-embedding:0.6b','bge-m3-q8']) {
  const r=await evaluate(m);
  console.log(`  ${m.padEnd(22)} dim ${String(r.dims).padEnd(5)} 纯语义 MRR ${r.sem.mrr.toFixed(3)}/R@5 ${(r.sem.recall*100).toFixed(0)}%  |  hybrid MRR ${r.hy.mrr.toFixed(3)}/R@5 ${(r.hy.recall*100).toFixed(0)}%  | 嵌入 ${r.ms.toFixed(0)} ms`);
}
