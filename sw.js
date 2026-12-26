// 1) 악보 인식에 필요한 보안 헤더를 붙인다(헤더를 정할 수 없는 웹 공간에서도 돌아가게)
// 2) 한 번 받은 큰 파일(인식 엔진, 악기 소리)은 다시 받지 않는다  3) 인터넷이 끊겨도 저장한 곡을 연습할 수 있게 화면 파일도 남겨 둔다
const BIG='yp-engine-2', APP='yp-app-1', ROOT=new URL('./',self.location.href).pathname;
self.addEventListener('install',()=>self.skipWaiting());
self.addEventListener('activate',e=>e.waitUntil((async()=>{ for(const k of await caches.keys()) if(k.startsWith('yp-')&&k!==BIG&&k!==APP) await caches.delete(k); await self.clients.claim(); })()));
const safe=r=>{ if(!r||r.type==='opaque'||r.status===0||r.status===304) return r; const h=new Headers(r.headers); h.set('Cross-Origin-Opener-Policy','same-origin'); h.set('Cross-Origin-Embedder-Policy','require-corp'); h.set('Cross-Origin-Resource-Policy','same-origin'); return new Response(r.body,{status:r.status,statusText:r.statusText,headers:h}); };
self.addEventListener('fetch',e=>{
  const q=e.request, u=new URL(q.url); if(q.method!=='GET'||u.origin!==location.origin||!u.pathname.startsWith(ROOT)||q.headers.has('range')) return; const p=u.pathname.slice(ROOT.length); if(/^(src|@|node_modules)/.test(p)) return;
  e.respondWith((async()=>{
    const big=/^(engine\/(models|pyodide|ort|tess)|sound)\//.test(p), c=await caches.open(big?BIG:APP), key=ROOT+p;
    if(big){ const h=await c.match(key); if(h) return safe(h); const r=await fetch(q); if(r.status===200) await c.put(key,r.clone()); return safe(r); }
    try{ const r=await fetch(q,q.mode==='navigate'?{cache:'no-cache'}:undefined); if(r.status===404){ const h=await c.match(key); if(h) return safe(h); } if(r.status===200&&p!=='sw.js') await c.put(key,r.clone()); return safe(r); }catch(x){ const h=await c.match(key); if(h) return safe(h); throw x; }
  })());
});
