"""Build the viewer and selected public results from show/."""
import argparse
import json
from pathlib import Path
import shutil
import sys
ROOT = Path(__file__).resolve().parents[1]


def showcase_files(source):
    source = Path(source)
    if source.is_symlink():
        raise ValueError('show must not be a symlink')
    entries = []
    if not source.exists():
        return entries
    for path in sorted(source.rglob('*')):
        if path.is_symlink():
            raise ValueError('Symlinks are not allowed in show: '+str(path))
        if not path.resolve().is_relative_to(source.resolve()):
            raise ValueError('Show path escapes show directory: '+str(path))
        if not path.is_file() or path.name != 'results.json':
            continue
        if path.stat().st_size > 100*1024*1024:
            raise ValueError('Show result exceeds 100 MiB: '+str(path))
        report = json.loads(path.read_text(encoding='utf-8-sig'))
        if (not isinstance(report, dict) or report.get('schema') != 'kvcompbench.results.v1'
                or report.get('mode') not in ('raw', 'preprocessing')
                or any(not isinstance(report.get(k), list) for k in
                       ('groups', 'datasets', 'configs', 'native_records', 'tables'))
                or report.get('raw_only') is not (report['mode'] == 'raw')):
            raise ValueError('Invalid benchmark result: '+str(path))
        if not any(isinstance(group, dict) and any(
                isinstance(point, dict) and point.get('scope') == 'full'
                for point in group.get('points', [])) for group in report['groups']):
            raise ValueError('Show requires complete performance results: '+str(path))
        relative = path.relative_to(source)
        entry = dict(title=relative.parent.as_posix() if relative.parent != Path('.') else 'Benchmark',
                     file=relative.as_posix(), mode=report['mode'],
                     datasets=len(report['datasets']), groups=len(report['groups']))
        entries.append((path, relative, entry))
    return entries


def build(output):
    output = Path(output).resolve()
    if output == ROOT or output.is_relative_to(ROOT/'show') or output.is_relative_to(ROOT/'viewer'):
        raise ValueError('Site output must not overwrite source directories')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Site output must be empty: '+str(output))
    entries = showcase_files(ROOT/'show')
    config = ROOT/'show/default.txt'
    if config.is_file():
        preferred = config.read_text(encoding='utf-8-sig').strip()
        for _, relative, entry in entries:
            if relative.parent.as_posix() == preferred:
                entry['default'] = True
    shutil.copytree(ROOT/'viewer', output, dirs_exist_ok=True)
    if (ROOT/'blog').is_dir():
        shutil.copytree(ROOT/'blog', output/'blog', dirs_exist_ok=True)
    # One report template for browser imports and published runs.
    template = (ROOT/'benchmark/autoselection/report_template.html').read_text(encoding='utf-8')
    library = (ROOT/'benchmark/autoselection/plotly.min.js').read_text(encoding='utf-8')
    (output/'template.html').write_text(template.replace('<script src="plotly.min.js"></script>',
        '<script>'+library+'</script>'), encoding='utf-8')
    sys.path.insert(0, str(ROOT/'benchmark/compression_framework'))
    from input_collection import apply_manifest
    for path, relative, entry in entries:
        target = output/'show'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if (path.parent/'manifest.csv').is_file():
            report = json.loads(path.read_text(encoding='utf-8-sig'))
            if not apply_manifest(report, path.parent):
                raise ValueError('No manifest paths matched '+str(path))
            target.write_text(json.dumps(report, ensure_ascii=False), encoding='utf-8')
        else:
            shutil.copyfile(path, target)
    (output/'show').mkdir(exist_ok=True)
    (output/'show/index.json').write_text(json.dumps(dict(schema='kvcompbench.show.v1',
        results=[entry for _, _, entry in entries]), ensure_ascii=False, indent=2), encoding='utf-8')
    (output/'.nojekyll').touch()
    print('Built result viewer:', output, '; showcased experiments:', len(entries))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'_site')
    build(parser.parse_args().output)
