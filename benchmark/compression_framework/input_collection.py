"""Portable input collection identity and README snapshots."""
import csv
import hashlib
from pathlib import Path, PurePosixPath
from urllib.parse import quote, unquote


def relative_input(filename):
    name = str(filename).replace('\\', '/')
    path = PurePosixPath(name)
    if path.is_absolute() or ':' in name or '..' in path.parts or not path.name:
        raise ValueError('Input must be a relative path within input: ' + name)
    return path


def dataset_id(filename):
    path = relative_input(filename)
    if (path.suffix.lower() in {'.pth', '.npy', '.npz', '.safetensors', '.bin', '.raw'}
            or (path.suffix.lower() == '.pt' and path.suffix != '.pt')
            or str(path.with_suffix('')).startswith('~file~')):
        return '~file~' + quote(str(path), safe='_-.' )
    return quote(str(path.with_suffix('') if path.suffix == '.pt' else path), safe='_-.' )


def read_manifest(directory):
    path = Path(directory) / 'manifest.csv'
    if path.is_symlink():
        raise ValueError('Manifest must not be a symlink')
    rows = {}
    if not path.is_file():
        return rows
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if not {'input_file', 'path'}.intersection(reader.fieldnames or []):
            return rows  # unrelated inventory
        for row in reader:
            key = str(relative_input(row.get('input_file') or row.get('path') or ''))
            if key in rows:
                raise ValueError(f'Duplicate input in {path}: {key}')
            # Never publish source paths, notes or arbitrary inventory columns.
            fields = ('model', 'dataset', 'category', 'sample_id', 'sample',
                      'precision', 'quantization', 'component', 'encoding', 'platform')
            rows[key] = {k: row[k].strip() for k in fields if (row.get(k) or '').strip()}
    return rows


def apply_manifest(report, directory):
    rows = read_manifest(directory)
    matched = 0
    for item in report['datasets']:
        key = item.get('input_file') or item.get('input_collection', {}).get('file')
        if key and key.replace('\\', '/') in rows:
            item.setdefault('comparison', {}).update(rows[key.replace('\\', '/')])
            matched += 1
    return matched


def collection_snapshot(input_dir, filename):
    root = Path(input_dir).resolve()
    relative = relative_input(filename)
    source = (root / str(relative)).resolve()
    if not source.is_relative_to(root):
        raise ValueError('Input resolves outside input directory')
    folder = relative.parts[0] if len(relative.parts) > 1 else ''
    directory = root / folder if folder else root
    readme = directory / 'README.md'
    result = dict(name=folder or 'input', directory=folder, file=str(relative), readme=None)
    rows = read_manifest(directory)
    metadata = rows.get(str(relative)) or rows.get(str(relative.relative_to(folder)))
    if metadata:
        result['comparison'] = metadata
    if readme.is_file():
        if not readme.resolve().is_relative_to(directory.resolve()):
            raise ValueError('README resolves outside its collection')
        content = readme.read_bytes()
        result['readme'] = dict(path=str(readme.relative_to(root)).replace('\\', '/'),
                                text=content.decode('utf-8-sig'), sha256=hashlib.sha256(content).hexdigest(),
                                source='input README; author-provided collection description')
    return result


def dataset_filename(identifier):
    if identifier.startswith('~file~'):
        return str(relative_input(unquote(identifier[6:])))
    return str(relative_input(unquote(identifier) + ".pt"))
