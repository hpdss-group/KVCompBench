"use strict";
function parseManifest(text){
 const rows=[],result=new Map();
 let row=[],cell='',quoted=false;
 text=text.replace(/^\uFEFF/,'')+'\n';
 for(let i=0;i<text.length;i++){
  const c=text[i];
  if(c==='"'){
   if(quoted&&text[i+1]==='"'){cell+='"';i++;}else quoted=!quoted;
  }else if(!quoted&&(c===','||c==='\n')){
   row.push(cell.trim());cell='';
   if(c==='\n'){if(row.some(Boolean))rows.push(row);row=[];}
  }else cell+=c;
 }
 if(quoted)throw Error('Unclosed CSV quote');
 const header=rows.shift()||[];
 const fields=['model','dataset','category','sample_id','sample','precision','quantization','component','encoding','platform'];
 for(const values of rows){
  const get=key=>values[header.indexOf(key)];
  const path=(get('input_file')||get('path')||'').replaceAll('\\','/').trim();
  if(!path||result.has(path))throw Error('Missing or duplicate manifest path: '+path);
  result.set(path,Object.fromEntries(fields.filter(get).map(k=>[k,get(k)])));
 }
 if(!result.size)throw Error('Empty manifest');
 return result;
}
function validateResults(report){
 if(!report||report.schema!=='kvcompbench.results.v1')throw Error('Select a benchmark results.json file (kvcompbench.results.v1)');
 if(!['raw','preprocessing'].includes(report.mode))throw Error('Unknown benchmark mode');
 for(const name of ['groups','datasets','configs','native_records','tables'])if(!Array.isArray(report[name]))throw Error('Missing result field: '+name);
 if(typeof report.encode_weight!=='number'||report.encode_weight<0||report.encode_weight>1)throw Error('Invalid encode_weight');
 if(report.raw_only!==(report.mode==='raw'))throw Error('Mode and raw_only disagree');
 const seen=new Set();
 for(const g of report.groups){
  if(typeof g.dataset!=='string'||!['CPU-CPU','CPU-GPU','GPU-GPU','GPU-CPU'].includes(g.route)||!Array.isArray(g.points))throw Error('Invalid dataset or execution path');
  const key=JSON.stringify([g.dataset,g.route]);if(seen.has(key))throw Error('Duplicate dataset and execution path');seen.add(key);
  for(const p of g.points){if(typeof p.codec!=='string'||typeof p.config!=='string')throw Error('Invalid measurement label');for(const k of ['cr','enc','dec','tp'])if(typeof p[k]!=='number'||!Number.isFinite(p[k])||p[k]<=0)throw Error('Invalid measurement value '+k);}
 }
 for(const d of report.datasets)if(typeof d.id!=='string'||!Array.isArray(d.routes))throw Error('Invalid dataset metadata');
 return report;
}
function defaultPublishedIndex(entries){
 if(!Array.isArray(entries)||!entries.length)return -1;
 const preferred=entries.findIndex(entry=>entry?.default===true);
 if(preferred>=0)return preferred;
 const preprocessing=entries.findIndex(entry=>entry?.mode==='preprocessing');
 return preprocessing>=0?preprocessing:0;
}
function mergeLocalReports(items){
 if(!Array.isArray(items)||!items.length)throw Error('Select at least one result');
 const reports=items.map(item=>validateResults(item.report));
 const bases=items.map((item,index)=>String(item.source||item.label||('Result '+(index+1))));
 const totals=new Map(),used=new Map();
 bases.forEach(base=>totals.set(base,(totals.get(base)||0)+1));
 const sources=bases.map(base=>{
  const current=(used.get(base)||0)+1;used.set(base,current);
  return totals.get(base)>1?base+' #'+current:base;
 });
 const merged={schema:'kvcompbench.results.v1',mode:'raw',encode_weight:reports[0].encode_weight,
  groups:[],configs:[],datasets:[],details:{},raw_only:true,native_records:[],tables:[],
  native_omissions:{},capabilities:[],sources:[]};
 const configs=new Set(),inputs=new Map(),groups=new Map(),versions=new Map(),codecs=new Set();
 for(const r of reports)for(const d of r.datasets)for(const m of d.measurement_environments||[]){
  if(!versions.has(m.codec))versions.set(m.codec,new Set());
  if(m.installation?.revision)versions.get(m.codec).add(m.installation.revision);
 }
 merged.conflicts=0;
 merged.reweighted=reports.some(r=>r.encode_weight!==merged.encode_weight);
 reports.forEach((report,index)=>{
  const source=sources[index],ids=new Map(),revisions=new Map();
  merged.sources.push({label:source,mode:report.mode,datasets:report.datasets.length,groups:report.groups.length});
  report.configs.forEach(config=>configs.add(config));
  for(const d of report.datasets){
   const fields=[d.storage_dtype,d.page_format,d.layout,d.axes,d.kv_semantics,d.page_tokens,d.block_bytes,d.pages];
   const verified=/^[a-f0-9]{64}$/i.test(d.sha256)&&Array.isArray(d.shape)&&d.shape.length&&fields.every(v=>v!=null&&v!=='');
   const key=verified?JSON.stringify([d.sha256.toLowerCase(),d.shape,...fields.map(String)]):JSON.stringify([index,d.id]);
   if(!inputs.has(key)){
    const id=verified?'input-'+inputs.size:source+' :: '+d.id;
    inputs.set(key,{...d,id,original_id:d.id,comparison_source:verified?null:source,origins:[],routes:[],measurement_environments:[]});
   }
   const item=inputs.get(key);
   item.origins.push({...d,comparison_source:source});
   item.routes=[...new Set([...item.routes,...d.routes])];
   ids.set(d.id,item.id);
   for(const alias of [d.input_file,d.input_collection?.file,d.id+'.pt'])if(alias&&!ids.has(alias))ids.set(alias,item.id);
   for(const m of d.measurement_environments||[]){
    item.measurement_environments.push({...m,source});
    if(m.installation?.revision)revisions.set(item.id+'::'+m.codec,m.installation.revision);
   }
  }
  const dataset=id=>ids.get(id)||source+' :: '+id;
  function identify(id,name){
   const version=revisions.get(id+'::'+name);
   const codec=versions.get(name)?.size>1?name+' ['+(version||source)+']':name;
   return {codec,version};
  }
  for(const g of report.groups){
   const id=dataset(g.dataset),key=JSON.stringify([id,g.route]);
   if(!groups.has(key))groups.set(key,{dataset:id,route:g.route,base:[],points:[],failures:[],omissions:{},cells:new Map(),conflicts:[]});
   const group=groups.get(key),label=name=>identify(id,name).codec;
   group.base=[...new Set([...group.base,...(g.base||[]).map(label)])];
   for(const [path,reason] of Object.entries(g.omissions||{})){
    const [,name,route]=path.split('/');
    if(route===g.route&&name)group.omissions[id+'/'+label(name)+'/'+route]=reason;
   }
   for(const f of g.failures||[]){
    group.failures.push({...f,codec:label(f.codec),source});
    codecs.add(label(f.codec));
    if(f.config!=='native')configs.add(f.config);
   }
   for(const point of g.points){
    const {codec,version}=identify(id,point.codec);
    codecs.add(codec);
    const {config,scope,cr,enc,dec}=point;
    if(config!=='native')configs.add(config);
    const cell=JSON.stringify([codec,config,scope]);
    if(!group.cells.has(cell))group.cells.set(cell,[]);
    const variants=group.cells.get(cell);
    const same=variants.find(p=>p.cr===cr&&p.enc===enc&&p.dec===dec&&
     (merged.reweighted||p.tp===point.tp)&&['measured_pages','measured_bytes','calibration_pages'].every(k=>p[k]===point[k]));
    if(same){same.sources.push(source);continue;}
    const w=merged.encode_weight;
    variants.push({...point,codec,version,sources:[source],tp:merged.reweighted?1/(w/enc+(1-w)/dec):point.tp});
   }
  }
  for(const field of ['native_records','tables','capabilities']){
   for(const row of report[field]||[]){
    const copy={...row,source};
    if(row.dataset!==undefined)copy.dataset=dataset(row.dataset);
    if(row.codec)Object.assign(copy,identify(copy.dataset,row.codec));
    merged[field].push(copy);
   }
  }
  for(const [key,value] of Object.entries(report.native_omissions||{})){
   const [file,name]=key.split('::'),id=dataset(file);
   merged.native_omissions[id+'::'+identify(id,name).codec]=value;
  }
  for(const [key,value] of Object.entries(report.details||{}))merged.details[source+' :: '+key]=value;
 });
 merged.datasets=[...inputs.values()];
 for(const d of merged.datasets){
  if(!d.comparison_source&&merged.datasets.some(other=>other!==d&&other.original_id===d.original_id)){
   d.comparison_source=d.origins[0].comparison_source;
  }
 }
 merged.groups=[...groups.values()];
 for(const group of merged.groups){
  for(const variants of group.cells.values()){
   if(variants.length===1)group.points.push(variants[0]);
   else{
    const {codec,config,scope}=variants[0];
    group.conflicts.push({codec,config,scope,variants});
    merged.conflicts++;
   }
  }
  delete group.cells;
  const bases=new Map(group.points.filter(p=>p.config==='native').map(p=>[p.codec,p.cr]));
  for(const p of group.points)if(p.config!=='native'){
   if(bases.has(p.codec))p.gain=p.cr/bases.get(p.codec);
   else delete p.gain;
  }
 }
 merged.codecCount=codecs.size;
 merged.environmentWarning=merged.datasets.some(d=>{
  const signatures=d.origins.map(o=>[...new Set((o.measurement_environments?.length?o.measurement_environments:[{environment:o.measurement_environment}]).map(m=>{
   const e=m.environment||{};
   return JSON.stringify([e.cpu,e.gpu||e.device,e.cuda,e.torch,e.torch_threads]);
  }))].sort().join());
  return new Set(signatures.filter(Boolean)).size>1;
 });
 merged.mode=reports.every(report=>report.mode==='raw')?'raw':'preprocessing';
 merged.raw_only=merged.mode==='raw';
 merged.configs=[...configs];
 return validateResults(merged);
}
if(typeof module!=='undefined')module.exports={parseManifest,validateResults,defaultPublishedIndex,mergeLocalReports};
if(typeof document!=='undefined'){
 const el=id=>document.getElementById(id);
 const status=el('status'),frame=document.querySelector('iframe'),input=el('files'),select=el('show-results');
 let active='show',version=0,entries=[],templatePromise;
 const cached={show:null,local:null};
 window.addEventListener('message',event=>{const d=event.data;if(event.source===frame.contentWindow&&d?.type==='kvbench-height'&&Number.isFinite(d.height)&&d.height>0&&d.height<200000){frame.style.height=Math.max(400,d.height)+'px';syncViewport();}});
 function syncViewport(){
  if(!frame.hidden&&frame.contentWindow)frame.contentWindow.postMessage({type:'kvbench-viewport',top:-frame.getBoundingClientRect().top,height:window.innerHeight},'*');
 }
 window.addEventListener('scroll',syncViewport,{passive:true});
 window.addEventListener('resize',syncViewport);
 frame.addEventListener('load',syncViewport);
 function followViewport(){
  // The iframe spans the whole report, so its vh and scroll position differ from the reader's.
  let top=0,height=0;
  function pinHeaders(){
   for(const box of document.querySelectorAll('#native-table .fixed')){
    box.style.maxHeight=Math.round(height*.68)+'px';
    const offset=Math.max(0,Math.min(top-box.getBoundingClientRect().top,box.clientHeight-box.querySelector('thead').offsetHeight));
    box.style.setProperty('--codec-top',offset+'px');
   }
  }
  window.addEventListener('message',event=>{
   const d=event.data;
   if(event.source!==parent||d?.type!=='kvbench-viewport'||!Number.isFinite(d.top)||!Number.isFinite(d.height)||d.height<=0)return;
   top=d.top;height=d.height;pinHeaders();
  });
  new MutationObserver(()=>{if(height)pinHeaders();}).observe(document.getElementById('native-table'),{childList:true});
 }
 const reset=()=>{frame.srcdoc='';frame.hidden=true;};
 const switchTab=source=>{
  active=source;version++;reset();
  for(const name of ['show','local']){el(name+'-panel').hidden=name!==source;el(name+'-tab').setAttribute('aria-selected',String(name===source));}
  if(cached[source])render(cached[source].report,cached[source].label);
  else status.textContent=source==='local'?'Add one or more local results.json files.':entries.length?'Select a published experiment.':'No published experiments。';
 };
 async function render(report,label){
  const ticket=++version;
  if(!report.groups.length){reset();status.textContent='No full performance measurements. Input metadata and validation status are available in results.json.';return;}
  try{
  templatePromise??=fetch('template.html').then(async r=>{if(!r.ok)throw Error('Unable to load report template');return r.text();}).catch(e=>{templatePromise=null;throw e;});
  const template=await templatePromise;if(ticket!==version)return;
  const embedded=template.replace('<header class="page-head">','<header class="page-head" style="display:none">');
  const documentSource=embedded.replace('__REPORT_DATA__',()=>JSON.stringify(report).replace(/</g,'\\u003c'));frame.hidden=false;frame.srcdoc=documentSource.replace('</html>', '<style>#native-table thead th{top:var(--codec-top,0px)}</style><script>('+followViewport.toString()+')();const sendHeight=()=>parent.postMessage({type:"kvbench-height",height:Math.ceil(document.querySelector("main").getBoundingClientRect().height+40)},"*");new ResizeObserver(sendHeight).observe(document.querySelector("main"));window.addEventListener("load",sendHeight);setTimeout(sendHeight,200);</script></html>');frame.hidden=false;
  status.textContent=report.codecCount!==undefined?label+' · '+report.datasets.length+' datasets · '+report.codecCount+' codecs · '+report.conflicts+' conflicts'+
   (report.reweighted?' · Throughput recalculated with encode weight '+report.encode_weight:'')+
   (report.environmentWarning?' · Measurement environments differ':''):label+' · '+report.groups.length+' groups · '+report.datasets.length+' input datasets';
  }catch(e){if(ticket===version){reset();status.textContent='Unable to display: '+e.message;}}
 }
 el('show-tab').onclick=()=>switchTab('show');
 el('local-tab').onclick=()=>switchTab('local');
 const localReports=[],localSelect=el('local-results'),
  mergeList=el('local-merge-list'),mergeNote=el('merge-note'),mergeButton=el('open-merge'),selectAll=el('select-all');
 let localGeneration=0,localQueue=Promise.resolve();
 function localReportLabel(fileName,report,index){
  const names=report.datasets.slice(0,2).map(d=>d.input_collection?.name||d.display_name||d.id).join(', ');
  return fileName+' — '+(names||report.mode)+(report.datasets.length>2?' +'+(report.datasets.length-2)+' more':'')+' ['+(index+1)+']';
 }
 function openLocal(){
  const item=localReports[Number(localSelect.value)];if(!item)return;
  cached.local=item;if(active==='local')return render(item.report,item.label);
 }
 function updateMergeControls(){
  const count=localReports.filter(item=>item.mergeSelected).length;
  mergeButton.disabled=count<1;
  mergeNote.textContent=!localReports.length?'No reports available yet. Upload local files or use a published experiment.':count===0?'Select one or more reports.':count===1?'1 selected report will open as-is. Select more to combine.':count+' selected reports will be merged by input and execution path.';
 }
 function renderMergeList(){
  selectAll.disabled=!localReports.length;
  selectAll.textContent=localReports.length&&localReports.every(item=>item.mergeSelected)?'Clear selection':'Select all';
  const rows=localReports.map((item,index)=>{
   const row=document.createElement('label'),checkbox=document.createElement('input'),label=document.createElement('span');
   row.className='merge-choice';checkbox.type='checkbox';checkbox.checked=!!item.mergeSelected;
   checkbox.onchange=()=>{item.mergeSelected=checkbox.checked;renderMergeList();};
   label.textContent=item.label;row.append(checkbox,label);return row;
  });
  if(!rows.length){const empty=document.createElement('p');empty.className='merge-empty';empty.textContent='No local reports yet.';rows.push(empty);}
  mergeList.replaceChildren(...rows);
  updateMergeControls();
 }
 function updateLocalList(){
  const previous=Number(localSelect.value);
  localSelect.replaceChildren(...localReports.map((item,i)=>new Option(item.label,String(i))));
  if(localReports.length&&Number.isInteger(previous)&&previous>=0&&previous<localReports.length)localSelect.value=String(previous);
  el('local-selection').hidden=!localReports.length;el('open').disabled=!localReports.length;
  renderMergeList();
 }
 function openMerged(){
  const selected=localReports.filter(item=>item.mergeSelected);
  if(!selected.length)return;
  const single=selected.length===1,report=single?selected[0].report:mergeLocalReports(selected),
   label=single?selected[0].label:'Merged '+selected.length+' selected reports';
  cached.local={report,label};if(active==='local')return render(report,label);
 }
 selectAll.onclick=()=>{
  const select=!localReports.every(item=>item.mergeSelected);
  localReports.forEach(item=>{item.mergeSelected=select;});renderMergeList();
 };
 mergeButton.onclick=openMerged;
 renderMergeList();
 el('clear').onclick=()=>{version++;localGeneration++;localReports.length=0;cached.local=null;updateLocalList();reset();input.value='';el('local-note').textContent='';status.textContent='Local results cleared.';};
 async function importLocal(files,generation){
  if(generation!==localGeneration)return;
  let added=0;const errors=[],first=localReports.length;
  const csv=files.filter(f=>/\.csv$/i.test(f.name));
  if(csv.length>1||files.length===csv.length)throw Error('Select results.json with one optional manifest.csv');
  const manifest=csv.length?parseManifest(await csv[0].text()):null;
  let matches=0;
  for(const file of files){try{
   if(file===csv[0])continue;
   if(file.size>500*1024*1024&&!window.confirm(
    file.name+' exceeds 500 MiB. Loading it may use a lot of memory or make this tab unresponsive. Continue?'
   )){errors.push(file.name+': canceled');continue;}
   const report=validateResults(JSON.parse((await file.text()).replace(/^\uFEFF/,'')));
   if(generation!==localGeneration)return;
   if(manifest)for(const d of report.datasets){
    const key=String(d.input_file||d.input_collection?.file||'').replaceAll('\\','/');
    if(manifest.has(key)){d.comparison={...d.comparison,...manifest.get(key)};matches++;}
   }
   const label=localReportLabel(file.name,report,localReports.length);
   localReports.push({report,label,source:file.name,mergeSelected:true});added++;
  }catch(e){errors.push(file.name+': '+e.message);}}
  if(generation!==localGeneration)return;
  updateLocalList();
  el('local-note').textContent=added+' added · '+localReports.length+' imported report'+(localReports.length===1?'':'s')+(errors.length?'. Skipped '+errors.join('; '):'');
  if(manifest)el('local-note').textContent+=' · '+matches+' manifest matches';
  if(added){localSelect.value=String(first);await openLocal();}
 }
 function addLocal(files){
  const batch=Array.from(files),generation=localGeneration;if(!batch.length)return;
  localQueue=localQueue.then(()=>importLocal(batch,generation)).catch(e=>{if(generation===localGeneration)el('local-note').textContent='Import failed: '+e.message;});
 }
 el('open').onclick=openLocal;localSelect.onchange=openLocal;
 input.onchange=()=>{addLocal(input.files);input.value='';};
 const drop=el('drop-zone');drop.onclick=()=>input.click();drop.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();input.click();}};
 drop.ondragover=e=>e.preventDefault();drop.ondrop=e=>{e.preventDefault();addLocal(e.dataTransfer.files);};
 async function fetchPublished(item){
  const url=new URL('show/'+item.file.split('/').map(encodeURIComponent).join('/'),location.href);
  const base=new URL('show/',location.href);if(url.origin!==base.origin||!url.pathname.startsWith(base.pathname))throw Error('Invalid result path');
  const response=await fetch(url);if(!response.ok)throw Error('Unable to load experiment');
  return validateResults(JSON.parse((await response.text()).replace(/^\uFEFF/,'')));
 }
 async function openShow(){
  const item=entries[Number(select.value)];if(!item)return;
  const ticket=++version;status.textContent='Loading '+item.title+'…';
  try{
   const report=await fetchPublished(item);if(ticket!==version||active!=='show')return;
   cached.show={report,label:item.title,file:item.file};await render(report,item.title);
  }catch(e){if(ticket===version){reset();status.textContent='Unable to display: '+e.message;}}
 }
 async function usePublishedAsLocal(){
  const item=entries[Number(select.value)];if(!item)return;
  const button=el('show-to-local'),original=button.textContent;button.disabled=true;button.textContent='Adding…';
  try{
   const report=cached.show?.file===item.file?cached.show.report:await fetchPublished(item);
   let index=localReports.findIndex(local=>local.publishedFile===item.file);
   if(index<0){
    const label=localReportLabel('Published: '+item.title,report,localReports.length);
    localReports.push({report,label,source:item.title,publishedFile:item.file,mergeSelected:true});
    index=localReports.length-1;updateLocalList();
    el('local-note').textContent='Copied the selected published results.json to Local results only.';
   }else el('local-note').textContent='Published experiment is already in Local results.';
   localSelect.value=String(index);cached.local=localReports[index];switchTab('local');
  }catch(e){status.textContent='Unable to add published experiment: '+e.message;}
  finally{button.textContent=original;button.disabled=!entries.length;}
 }
 el('open-show').onclick=openShow;
 el('show-to-local').onclick=usePublishedAsLocal;
 select.onchange=openShow;
 async function loadShow(){
  try{
   const response=await fetch('show/index.json');if(!response.ok)throw Error('Experiment list unavailable');
   const catalog=await response.json();if(catalog.schema!=='kvcompbench.show.v1'||!Array.isArray(catalog.results))throw Error('Invalid experiment list');
   entries=catalog.results;
   select.replaceChildren(...entries.map((entry,i)=>new Option(entry.title,String(i))));
   select.disabled=el('open-show').disabled=el('show-to-local').disabled=!entries.length;
   const defaultIndex=defaultPublishedIndex(entries);
   if(defaultIndex>=0)select.value=String(defaultIndex);
   if(!entries.length){select.replaceChildren(new Option('No published experiments',''));el('show-note').textContent='Publish results.json under show/<experiment>/ and rebuild the website.';if(active==='show')status.textContent='No published experiments. Open local results instead.';}
   else if(active==='show')await openShow();
  }catch(e){select.replaceChildren(new Option('No published experiments',''));el('show-note').textContent='Experiment list unavailable. Rebuild the site or open local results.';if(active==='show')status.textContent='Open Local results to import results.json.';}
 }
 loadShow();
}
