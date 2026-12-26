// 인식에 필요한 파일은 화면 쪽(src/engine.ts)이 먼저 판을 맞춰 브라우저 보관함에 받아 둔다. 여기서는 꺼내 쓰기만 하고, 없으면 새로 받는다.
export const STORE='yp-engine-2', ROOT=new URL('../',import.meta.url).pathname;
export async function cached(url){ const c=await caches.open(STORE), k=ROOT+url, h=await c.match(k); if(h) return h; const r=await fetch(k,{cache:'no-cache'}).catch(()=>null); if(!r||!r.ok) throw new Error('파일을 받지 못했습니다: '+url); await c.put(k,r.clone()); return r; }
