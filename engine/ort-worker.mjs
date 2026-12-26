// 모델 실행 담당. 파이썬 쪽은 Atomics.wait 로 기다리고, 여기서 계산해 공유 메모리로 돌려준다.
import {cached} from './cached.mjs';
let W,cfg,ctl,data,vid=0; const sess=new Map(), vals=new Map(), enc=new TextEncoder();
const TA={float32:Float32Array,int64:BigInt64Array,int32:Int32Array,uint8:Uint8Array,bool:Uint8Array};
async function handle(m,buf){
  const name=m.path.split('/').pop();
  if(m.op==='load'){
    if(!sess.has(name)){
      if(!W){ W=await import('./ort/ort.wasm.min.mjs'); W.env.wasm.wasmPaths=new URL('./ort/',import.meta.url).href; W.env.wasm.numThreads=cfg.threads; }
      const b=await (await cached('engine/models/'+name)).arrayBuffer();
      sess.set(name,await W.InferenceSession.create(b,{executionProviders:['wasm'],graphOptimizationLevel:'all'}));
    }
    return [{ep:'wasm'},[]];
  }
  const s=sess.get(name), feeds={}, used=[];
  for(const f of m.feeds){ if(f.h!==undefined){feeds[f.name]=vals.get(f.h);used.push(f.h);} else feeds[f.name]=new W.Tensor(f.dtype,new TA[f.dtype](buf.slice(f.off,f.off+f.len).buffer),f.dims); }
  const o=await s.run(feeds,m.outs||undefined); for(const h of used){vals.get(h).dispose?.();vals.delete(h);}
  const meta=[],bufs=[]; let off=0;
  for(const n of (m.outs||s.outputNames)){ const x=o[n]; if(n.startsWith('cache_')){vals.set(++vid,x);meta.push({h:vid});continue;}
    const d=await x.getData(), u=new Uint8Array(d.buffer,d.byteOffset,d.byteLength); meta.push({dtype:x.type,dims:x.dims,off,len:u.length}); bufs.push(u); off+=u.length; }
  return [{outs:meta},bufs];
}
async function send(head,bufs){
  const h=enc.encode(JSON.stringify(head)), n=bufs.reduce((a,b)=>a+b.length,0), all=new Uint8Array(4+h.length+n);
  new DataView(all.buffer).setUint32(0,h.length,true); all.set(h,4); let p=4+h.length; for(const b of bufs){all.set(b,p);p+=b.length;}
  for(let i=0;i<all.length;){ const e=Math.min(all.length,i+data.length); data.set(all.subarray(i,e)); ctl[1]=e-i; ctl[2]=all.length; Atomics.store(ctl,0,1); Atomics.notify(ctl,0); i=e; if(i<all.length) await Atomics.waitAsync(ctl,0,1).value; }
}
self.onmessage=e=>{ const d=e.data; cfg=d.cfg; ctl=new Int32Array(d.ctl); data=new Uint8Array(d.data);
  d.port.onmessage=async ev=>{ try{ await send(...await handle(ev.data.meta,ev.data.buf)); }catch(x){ await send({error:String(x&&x.stack||x)},[]); } }; };
