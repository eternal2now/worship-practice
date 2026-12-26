// 악보 인식 담당: Pyodide 안에서 homr 와 omr_extra 를 돌린다.
import {cached} from './cached.mjs'; import {loadPyodide} from './pyodide/pyodide.mjs';
let ctl,data,port,py,work; const text=async u=>(await cached(u)).text();
globalThis.ortCall=(meta,buf)=>{ const u=buf.slice(); Atomics.store(ctl,0,0); port.postMessage({meta:JSON.parse(meta),buf:u},[u.buffer]);
  let all=null,p=0; for(;;){ Atomics.wait(ctl,0,0); const n=ctl[1]; if(!all) all=new Uint8Array(ctl[2]); all.set(data.subarray(0,n),p); p+=n; Atomics.store(ctl,0,0); Atomics.notify(ctl,0); if(p>=all.length) break; } return all; };
const err=s=>{ let m; if(m=s.match(/^Running TrOmr inference on staff image (\d+)/)) postMessage({type:'staff',n:+m[1]}); else if(/^Found \d+ staff line/.test(s)) postMessage({type:'found'}); };
async function init(d){
  ctl=new Int32Array(d.ctl); data=new Uint8Array(d.data); port=d.port;
  py=await loadPyodide({indexURL:new URL('./pyodide/',import.meta.url).href,stdout:()=>{},stderr:err}); await py.loadPackage(['numpy','opencv-python','pillow','typing-extensions'],{messageCallback:()=>{}});
  py.FS.mkdirTree('/app'); py.FS.mkdirTree('/work'); py.unpackArchive(await (await cached('engine/homr.zip')).arrayBuffer(),'zip',{extractDir:'/app'});
  for(const [f,to] of [['ort_shim.py','onnxruntime.py'],['omr_extra.py','omr_extra.py'],['chord_chars.json','chord_chars.json']]) py.FS.writeFile('/app/'+to,await text('engine/'+f));
  // homr 는 모델 파일이 있는지 먼저 확인한다. 실제 모델은 ort-worker 가 읽으므로 빈 표시 파일만 둔다.
  for(const url of d.files) if(url.endsWith('.onnx')){ const f=url.split('/').pop(), dir=/^numbers/.test(f)?'number_recognition':/^segnet/.test(f)?'segmentation':/^staff_/.test(f)?'staff_relations':'transformer'; py.FS.mkdirTree('/app/homr/'+dir); py.FS.writeFile(`/app/homr/${dir}/${f}`,'x'); }
  await py.runPythonAsync(`
import sys, types, json
sys.path.insert(0,'/app')
def stub(name, **kw):
    m=types.ModuleType(name); m.__dict__.update(kw); sys.modules[name]=m
class _X: pass
stub('rapidocr',RapidOCR=_X); stub('rapidocr.utils'); stub('rapidocr.utils.output',RapidOCROutput=_X); stub('pypdfium2'); stub('requests')
import xml.etree.ElementTree as ET
import onnxruntime, omr_extra
from homr.main import process_image, ProcessingConfig, XmlGeneratorArguments
from homr.music_xml_generator import last_time_signatures
reader=omr_extra.Reader(onnxruntime.InferenceSession('/app/chord_rec.onnx'), json.load(open('/app/chord_chars.json')))
def go(path, inherited):
    times=[tuple(t) if t else None for t in json.loads(inherited)] or None
    f=process_image(path,ProcessingConfig(enable_debug=False,enable_cache=False,write_staff_positions=False,read_staff_positions=False,selected_staff=-1,transformer_use_gpu=False,segnet_use_gpu=False,coreml_encoder=False,title_detection=False),XmlGeneratorArguments(),times)
    xml=open(f).read()
    extra,crops=omr_extra.analyze(path,omr_extra.staves_in(xml),reader)
    extra['parts']=omr_extra.notes_of(xml); omr_extra.refine_x(path,extra,extra['parts']); extra['times']=last_time_signatures(ET.fromstring(xml))
    return json.dumps(extra), crops
`); work=py.globals.get('go');
}
self.onmessage=async e=>{ const d=e.data; try{
  if(d.type==='init'){ await init(d); postMessage({type:'ready'}); }
  if(d.type==='page'){ py.FS.writeFile('/work/page.jpg',new Uint8Array(d.image)); const r=work('/work/page.jpg',JSON.stringify(d.inherited||[])), [json,crops]=r.toJs({create_proxies:false}); r.destroy?.();
    postMessage({type:'page',id:d.id,result:JSON.parse(json),crops:crops.map(c=>new Uint8Array(c))}); }
 }catch(x){ postMessage({type:'error',id:d.id,message:String(x&&x.message||x).slice(-1200)}); } };
