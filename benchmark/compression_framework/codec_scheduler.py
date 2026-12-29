"""Process-isolated codec scheduling; one active codec per GPU."""
from pathlib import Path
import configparser,csv,hashlib,json,os,shutil,subprocess,sys,time


def phase_sequence(order):
    if order == 'gpu-first':return (True,False)
    if order == 'cpu-first':return (False,True)
    if order == 'simultaneous':return (None,)
    raise ValueError('phase_order must be gpu-first, cpu-first or simultaneous')


def cpu_slots(allowed, workers, cores):
    if workers < 1 or cores < 1 or workers * cores > len(allowed):
        raise ValueError('scheduler CPU workers * cores exceeds allowed CPU affinity')
    return [sorted(allowed)[i*cores:(i+1)*cores] for i in range(workers)]


def resource_affinity(allowed,workers,cores,gpu_count,simultaneous=False):
    if simultaneous and gpu_count:
        all_slots=cpu_slots(allowed,workers+gpu_count,cores)
        return all_slots[gpu_count:],all_slots[:gpu_count]
    return cpu_slots(allowed,workers,cores),cpu_slots(allowed,max(1,gpu_count),cores)


def gpu_inventory():
    command=['nvidia-smi','--query-gpu=index,uuid,utilization.gpu,memory.used','--format=csv,noheader,nounits']
    result=subprocess.run(command,capture_output=True,text=True,check=True,timeout=30)
    inventory=[]
    for row in csv.reader(result.stdout.splitlines()):
        if len(row)!=4:
            continue
        index,uuid,util,memory=(value.strip() for value in row)
        try:
            util,memory=int(util),int(memory)
        except ValueError:
            continue  # Unknown telemetry cannot establish that a GPU is idle.
        if not uuid or not 0<=util<=100 or memory<0:
            continue
        inventory.append(dict(index=index,uuid=uuid,util=util,memory=memory))
    return inventory


def idle(card):
    return card['util'] <= 5 and card['memory'] <= 256


def idle_slot(devices, slots):
    ready = {card['uuid'] for card in gpu_inventory() if idle(card)}
    return next((i for i in slots if devices[i] in ready), None)


def gpu_slots(request, inventory, visible=None, *, defer_busy=False):
    # Respect an inherited visibility restriction even for auto selection.
    allowed=None if visible is None else {x.strip() for x in visible.split(',') if x.strip()}
    available=[x for x in inventory if allowed is None or x['index'] in allowed or x['uuid'] in allowed]
    request=request.strip()
    limit=None
    if request.isascii() and request.isdecimal():
        limit=int(request)
        if limit < 1:raise ValueError('GPU count must be a positive integer')
        request='auto'
    if request.startswith('ids:'):
        request=request[4:].strip()
        if not request:raise ValueError('Empty GPU ID list')
    if request == 'visible':
        if allowed is None:raise ValueError('scheduler_gpus=visible requires CUDA_VISIBLE_DEVICES')
        selected=available
    elif request == 'auto':selected=[x for x in available if idle(x)] or (available if defer_busy else [])
    else:
        wanted=[x.strip() for x in request.split(',')]
        selected=[x for x in available if x['index'] in wanted or x['uuid'] in wanted]
        if len(set(wanted))!=len(wanted) or len(selected)!=len(wanted):raise ValueError('Invalid or invisible scheduler GPU selection')
    if not selected:raise RuntimeError('No eligible idle GPU; no GPU workers launched')
    if not defer_busy and not all(map(idle,selected)):raise RuntimeError('Selected GPU is busy')
    return [x['uuid'] for x in (selected[:limit] if limit is not None else selected)]


def worker_context():
    value=os.environ.get('KVBENCH_SCHEDULER_CONTEXT')
    if not value:return None
    context=json.loads(value)
    os.sched_setaffinity(0,context['cpu_affinity'])
    return context


def merge_results(root,out,folders,config):
    rows=[];capabilities=[];omitted={}
    for folder in folders:
        path=folder/'result.csv'
        if path.exists():
            with path.open(encoding='utf8',newline='') as f:rows.extend(csv.DictReader(f))
        for name,target in [('capabilities.json',capabilities),('unavailable_codecs.json',omitted)]:
            if (folder/name).exists():
                value=json.loads((folder/name).read_text())
                target.extend(value) if isinstance(target,list) else target.update(value)
    keys=[(r['dataset'],r['codec'],r['execution_path']) for r in rows]
    if len(keys)!=len(set(keys)):raise ValueError('Duplicate scheduled result keys')
    if any(r['blocks']!=r['verified_blocks'] for r in rows):raise ValueError('Incomplete lossless verification')
    if not rows:return 0
    from runner import write_rows
    write_rows(out,rows)
    for name in ['progress.jsonl','batch-progress.jsonl']:
        temporary=out/(name+'.tmp')
        with temporary.open('wb') as dest:
            for folder in folders:
                path=folder/name
                if path.exists():
                    with path.open('rb') as src:shutil.copyfileobj(src,dest)
        os.replace(temporary,out/name)
    for name,value in [('capabilities.json',capabilities),('unavailable_codecs.json',omitted)]:
        (out/name).write_text(json.dumps(value,indent=2))
    return len(rows)


def run(args,config,out):
    if not hasattr(os,'sched_setaffinity'):raise RuntimeError('Parallel scheduler requires Linux CPU affinity')
    root=args.root.resolve()
    c=configparser.ConfigParser(interpolation=None);c.optionxform=str;c.read(config)
    phase_order=c.get('scheduler','phase_order',fallback='gpu-first').strip()
    phases=phase_sequence(phase_order)
    workers=c.getint('scheduler','cpu_workers',fallback=2)
    cores=c.getint('scheduler','cpu_cores_per_worker',fallback=1)
    cpu=cpu_slots(os.sched_getaffinity(0),workers,cores)
    threads=c.getint('benchmark','cpu_encode_threads',fallback=1)
    if threads>cores:raise ValueError('cpu_cores_per_worker must cover cpu_encode_threads')
    from benchmark_routes import select_routes, execution_routes
    from page_alignment import aligned_dataset_configs
    from experiment_config import load_settings,configured_path
    input_dir=configured_path(load_settings(config),root,'input','benchmark/input')
    layouts=aligned_dataset_configs(config,input_dir)
    routes={}
    for layout in layouts.values():
        dtype=layout.get('dtype','bf16')
        native_formats = {dtype} if layout.get('native_format') == 'deepseek_allfp8_rows' else ({dtype,'bf16'} if layout.get('native_kv') else {dtype})
        for fmt in native_formats:
            selected=select_routes(root/'benchmark/compressors',codec_set=c.get('benchmark','codec_set',fallback='core'),execution_device='cpu' if args.cpu_only else c.get('benchmark','execution_device',fallback='cpu'),codecs=args.codecs if args.codecs is not None else c.get('benchmark','codecs',fallback=None),dtype=fmt,skip_incompatible=True)
            if layout.get('_raw_only') == 'true' or layout['layout'] in ('raw_bundle','tensor_tree') or layout.get('native_format') == 'deepseek_allfp8_rows':
                from native_kv_pages import compatible_raw_routes
                selected=compatible_raw_routes(selected,{})
            routes.update(selected)
    if args.cpu_only:routes={n:r for n,r in routes.items() if r.mode=='CPU-CPU'}
    selected_paths={p.strip() for p in c.get('benchmark','execution_paths',fallback='').split(',') if p.strip()}
    routes=execution_routes(routes,selected_paths)
    queues={False:[],True:[]}
    for name,route in sorted(routes.items()):queues['GPU' in route.mode].append(name)
    if not routes:raise ValueError('No compatible codecs selected')
    devices=gpu_slots(c.get('scheduler','gpus',fallback='auto'),gpu_inventory(),os.environ.get('CUDA_VISIBLE_DEVICES'),defer_busy=True) if queues[True] else []
    cpu,gpu_cpu=resource_affinity(os.sched_getaffinity(0),workers,cores,len(devices),phase_order=='simultaneous')
    # Refuse to combine scheduled records with a previous serial experiment.
    if (out/'result.csv').exists() and not (out/'scheduler.json').exists():
        raise ValueError('Use a new output directory for the scheduled experiment')
    out.mkdir(parents=True,exist_ok=True)
    lock=out/'scheduler.lock'
    descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    os.write(descriptor,str(os.getpid()).encode());os.close(descriptor)
    folders=[];active=[];state=dict(policy='codec-process-v1',status='running',cpu_workers=workers,cpu_cores_per_worker=cores,gpus=devices,jobs=[],phase_order=phase_order,phases=['gpu','cpu'] if phase_order=='simultaneous' else ['gpu' if gpu else 'cpu' for gpu in phases])
    def save():
        temporary=out/'scheduler.json.tmp';temporary.write_text(json.dumps(state,indent=2));os.replace(temporary,out/'scheduler.json')
    try:
        save()
        if Path(config).resolve() != (out/'settings-run.ini').resolve():
            shutil.copyfile(config,out/'settings-run.ini')
        inventory=[dict(dataset=n,source=v.get('source_file',n),component=v.get('component','primary_kv')) for n,v in layouts.items()]
        (out/'input-pages.json').write_text(json.dumps(inventory,indent=2))
        for phase in phases:
            pending={gpu:list(queues[gpu]) if phase is None or phase==gpu else [] for gpu in (False,True)}
            slots={False:list(range(workers)),True:list(range(len(devices)))}
            while any(pending.values()) or active:
                for gpu in (True,False):
                    while pending[gpu] and slots[gpu]:
                        slot=idle_slot(devices,slots[gpu]) if gpu else slots[gpu][0]
                        if slot is None:
                            break
                        slots[gpu].remove(slot)
                        key=pending[gpu].pop(0)
                        route=routes[key];name=route.name
                        device=devices[slot] if gpu else None
                        affinity=gpu_cpu[slot] if gpu else cpu[slot]
                        context=dict(policy=state['policy'],phase_order=phase_order,phase='gpu' if gpu else 'cpu',cpu_affinity=affinity,phase_workers=len(devices) if gpu else workers,gpu_uuid=device)
                        if phase_order=='simultaneous':context['concurrency_limits']={'cpu':workers,'gpu':len(devices)}
                        folder=out/'workers'/hashlib.sha256(key.encode()).hexdigest()[:16];folder.mkdir(parents=True,exist_ok=True);folders.append(folder)
                        child=c.__class__(interpolation=None);child.optionxform=str;child.read(config)
                        if not child.has_section('scheduler'):child.add_section('scheduler')
                        child.set('scheduler','enabled','false')
                        if route.options.get('execution_paths'):
                            child.set('benchmark','execution_paths',route.mode)
                        settings=folder/'settings.ini'
                        with settings.open('w') as f:child.write(f)
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=device or '',KVBENCH_SCHEDULER_CONTEXT=json.dumps(context),OMP_NUM_THREADS=str(cores),MKL_NUM_THREADS=str(cores),OPENBLAS_NUM_THREADS=str(cores))
                        command=[sys.executable,'-B',str(root/'benchmark/compression_framework/runner.py'),'--root',str(root),'--settings',str(settings),'--output',str(folder),'--codecs',name,'--scheduler-worker']
                        if args.validate_only:command.append('--validate-only')
                        if args.cpu_only:command.append('--cpu-only')
                        log=(folder/'worker.log').open('a')
                        try:process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
                        finally:log.close()
                        record=dict(codec=name,execution_path=route.mode,pid=process.pid,context=context,status='running',started=time.time(),output=str(folder.relative_to(out)))
                        state['jobs'].append(record);active.append((process,(gpu,slot),record));save()
                        print('SCHEDULE_START',name,process.pid,device or 'CPU',affinity,flush=True)
                finished=False
                for item in list(active):
                    process,resource,record=item;gpu,slot=resource;code=process.poll()
                    if code is None:continue
                    active.remove(item);slots[gpu].append(slot);record.update(status='complete' if code==0 else 'failed',returncode=code,finished=time.time());save();finished=True
                    if code:raise RuntimeError('Codec worker failed: '+record['codec']+'; see '+record['output']+'/worker.log')
                if finished and not active and not any(pending.values()):
                    # Merge only workers that have exited; active journals remain private.
                    done=[out/x['output'] for x in state['jobs'] if x['status']=='complete']
                    state['rows']=merge_results(root,out,done,config);save()
                if active:time.sleep(.25)
                elif pending[True]:time.sleep(2)
        if not state.get('rows'):raise RuntimeError('No completed eligible configurations')
        state.update(status='complete',finished=time.time());save()
        print('SCHEDULER_COMPLETE',state.get('rows',0),out,flush=True)
    except BaseException as error:
        # Only terminate children created by this scheduler.
        for process,_,record in active:
            if process.poll() is None:process.terminate()
        for process,_,record in active:
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=15)
            record.update(status='interrupted',returncode=process.returncode)
        state.update(status='failed',error=str(error));save();raise
    finally:lock.unlink()
