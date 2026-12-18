"""Download and verify the versioned public KV inputs without optional dependencies."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
RELEASE = Path(__file__).with_name('dataset_release.json')


def load_release(path=RELEASE):
    release = json.loads(Path(path).read_text(encoding='utf-8'))
    if release.get('schema_version') != 1 or not re.fullmatch(r'[0-9a-f]{40}', release['revision']):
        raise ValueError('Invalid dataset release revision')
    if release['repo'] != 'AF936/KVCompBench-KV':
        raise ValueError('Invalid dataset repository')
    names = set()
    for item in release['files']:
        name = item['name']
        parts = item['path'].split('/')
        if any(not re.fullmatch(r'[\w.-]+', part) or part in ('.', '..') for part in parts):
            raise ValueError('Invalid dataset remote path')
        expected = item['path']
        if parts[0] == 'KVCompBench-input':
            expected = 'DATASET_README.md' if parts[-1] == 'README.md' else parts[-1]
        if name != expected or name in names:
            raise ValueError('Invalid or duplicate dataset filename')
        if not re.fullmatch(r'[0-9a-f]{64}', item['sha256']) or not isinstance(item['bytes'], int) or item['bytes'] < 0:
            raise ValueError('Invalid dataset checksum or size')
        if item['kind'] not in ('tensor', 'metadata'):
            raise ValueError('Invalid dataset file kind')
        names.add(name)
    return release


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def matches(path, item):
    path = Path(path)
    return path.is_file() and path.stat().st_size == item['bytes'] and checksum(path) == item['sha256']


def transfer(url, partial, size, opener=urllib.request.urlopen):
    """Append only a validated range; restart safely if the server ignores Range."""
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > size:
        raise ValueError('Partial file exceeds expected size: ' + str(partial))
    request = urllib.request.Request(url, headers={'User-Agent': 'KVCompBench-dataset/1'})
    if offset:
        request.add_header('Range', 'bytes=' + str(offset) + '-')
    with opener(request, timeout=30) as response:
        status = response.status
        if status == 206:
            content_range = response.headers.get('Content-Range', '')
            if not re.fullmatch(r'bytes ' + str(offset) + r'-' + str(size - 1) + '/' + str(size), content_range):
                raise ValueError('Unexpected HTTP Content-Range')
        elif status == 200:
            offset = 0
        else:
            raise ValueError('Unexpected HTTP status: ' + str(status))
        mode = 'ab' if offset else 'wb'
        downloaded = offset
        last = time.monotonic()
        with partial.open(mode) as stream:
            while True:
                data = response.read(4 * 1024 * 1024)
                if not data:
                    break
                if downloaded + len(data) > size:
                    raise ValueError('Server returned more bytes than expected')
                stream.write(data)
                downloaded += len(data)
                if time.monotonic() - last >= 10:
                    print(f'  {downloaded:,} / {size:,} bytes', flush=True)
                    last = time.monotonic()
        if downloaded != size:
            raise OSError(f'Incomplete download: {downloaded} / {size} bytes')


def destination(output, item):
    target = output / item['name']
    if not target.parent.resolve().is_relative_to(output.resolve()):
        raise ValueError('Destination escapes output directory')
    return target


def download_file(release, item, output, force=False, opener=urllib.request.urlopen,
                  endpoint='https://huggingface.co'):
    target = destination(output, item)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = output / (item['name'] + '.part')
    if target.is_symlink() or partial.is_symlink():
        raise ValueError('Refusing a symbolic-link destination: ' + item['name'])
    if matches(target, item):
        print('VERIFIED (already present):', item['name'], flush=True)
        return
    if target.exists() and not force:
        raise ValueError('Existing file differs: ' + str(target) + '. Choose another --output or explicitly use --force.')
    url = f"{endpoint}/datasets/{release['repo']}/resolve/{release['revision']}/{item['path']}"
    print('DOWNLOAD:', item['name'], flush=True)
    # A complete .part left by an interrupted rename can be verified without network access.
    if not matches(partial, item):
        if partial.exists() and partial.stat().st_size >= item['bytes']:
            raise ValueError('Invalid complete partial file: ' + str(partial) + '. Move it aside before retrying.')
        for attempt in range(3):
            try:
                transfer(url, partial, item['bytes'], opener)
                break
            except (OSError, urllib.error.URLError) as error:
                if attempt == 2:
                    raise RuntimeError('Download failed for ' + item['name'] + '; partial data retained. Check network access and retry.') from error
                time.sleep(attempt + 1)
        if not matches(partial, item):
            raise ValueError('SHA-256 mismatch for ' + item['name'] + '; partial retained, final file unchanged.')
    # Preserve a file that appeared while the download was in flight.
    if target.exists() and not force:
        raise ValueError('Destination appeared during download: ' + str(target))
    partial.replace(target)
    print('VERIFIED:', item['name'], flush=True)


def selected_files(release, selection=None, hf_path=None, listing=False):
    files = release['files']
    if hf_path is not None:
        exact = [item for item in files if item['path'] == hf_path]
        if exact:
            return exact
        directory = hf_path.removesuffix('/')
        matches = [item for item in files if item['path'].startswith(directory + '/')]
        if not matches:
            raise ValueError('Unknown dataset path: ' + hf_path)
        if '/' in directory:
            parent = directory.split('/')[0]
            matches.extend(item for item in files if item['path'].rpartition('/')[0] == parent
                           and item['kind'] == 'metadata')
        return matches
    if selection is None and listing:
        return files
    original = [item for item in files if item['path'].startswith('KVCompBench-input/')]
    if selection is None:
        return [item for item in original if item.get('default') or item['kind'] == 'metadata']
    requested = {name.strip().removesuffix('.pt') for name in selection.split(',') if name.strip()}
    known = {item['name'].removesuffix('.pt') for item in original if item['kind'] == 'tensor'}
    if not requested or requested - known:
        raise ValueError('Unknown dataset selection: ' + ', '.join(sorted(requested - known)))
    return [item for item in original if item['kind'] == 'metadata' or item['name'].removesuffix('.pt') in requested]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('list', 'download', 'verify'))
    paths = parser.add_mutually_exclusive_group()
    paths.add_argument('--hf-path', help='Repository-relative directory or file. Download and verify default to both BF16 tensors.')
    paths.add_argument('--datasets', help='Legacy comma-separated KVCompBench-input filenames, with or without .pt')
    parser.add_argument('--output', type=Path, default=ROOT / 'benchmark/input', help='Input directory (default: project benchmark/input)')
    parser.add_argument('--force', action='store_true', help='Replace an existing mismatched file only after the new download passes verification')
    parser.add_argument('--mirror', action='store_true', help='Download via https://hf-mirror.com instead of Hugging Face')
    args = parser.parse_args(argv)
    if args.mirror and args.action != 'download':
        parser.error('--mirror applies only to download')
    if args.force and args.action != 'download':
        parser.error('--force applies only to download')
    release = load_release()
    try:
        files = selected_files(release, args.datasets, args.hf_path, args.action == 'list')
    except ValueError as error:
        parser.error(str(error))
    print('Dataset:', release['repo'], 'revision:', release['revision'])
    if args.action == 'list':
        directories = {}
        for item in files:
            directory = item['path'].rpartition('/')[0]
            directories.setdefault(directory, []).append(item)
        for directory, group in directories.items():
            print(directory, len(group), 'files,', sum(i['bytes'] for i in group), 'bytes')
            for item in group:
                marker = ' [default]' if item.get('default') else ''
                print(f"{item['path']}{marker}\t{item['bytes']:,} bytes\t{item['sha256']}")
    print('Total:', len(files), 'files,', f"{sum(item['bytes'] for item in files):,}", 'bytes', flush=True)
    if args.action == 'list':
        return 0
    output = args.output.expanduser().absolute()
    if args.action == 'verify':
        failures = []
        for item in files:
            path = destination(output, item)
            valid = not path.is_symlink() and matches(path, item)
            print('VERIFIED:' if valid else 'MISSING OR MISMATCHED:', item['name'])
            if not valid:
                failures.append(item['name'])
        return 1 if failures else 0
    endpoint = 'https://hf-mirror.com' if args.mirror else 'https://huggingface.co'
    print('Download source:', endpoint, flush=True)
    output.mkdir(parents=True, exist_ok=True)
    for item in files:
        download_file(release, item, output, args.force, endpoint=endpoint)
    print('All selected files verified:', output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
