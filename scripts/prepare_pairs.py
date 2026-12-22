r"""Build PixRM preference-pair files from the preference Parquet shards.

Pipeline
--------
1. Stream the 68 Parquet shards, verify that each vote type agrees with the
   left/right overall-score gap, and extract source/candidate images by content
   hash.
2. Group by the annotation ``key``.  A key binds one source image and one edit
   instruction; a group is kept entirely in train or validation so image pairs
   from one edit task never cross the split.
3. Use ``seed=42`` to sample 407 keys for validation and isolate all human ties
   into ``ties.json``; ties never enter the strong-preference Bradley-Terry
   training loss.

Outputs under ``--output`` (default ``data/pairs4b``): ``train.json``,
``valid.json``, ``valid_1000.json``, ``ties.json``, ``manifest.json``, and ``images/``.
The script is resumable: a matching manifest skips extraction.

Run from the repository root::

    python scripts/prepare_pairs.py --source data/EditReward-Data/data \
        --output data/pairs4b --workers 6 --reserve-gib 120
"""

import argparse
import ctypes
import hashlib
import io
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

# Dataset-specific integrity checks from the released preparation.  Update these
# constants if you prepare a different upstream snapshot.
EXPECTED_SHARDS = 68
EXPECTED_ROWS = 170772
EXPECTED_KEYS = 8132
VALID_GROUPS = 407
VALID_SEED = 42


def write_atomic(path, data):
    """Write bytes via a per-process temporary file, then atomically replace."""
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path, obj):
    write_atomic(path, json.dumps(obj, ensure_ascii=False, separators=(',', ':')).encode())


def ensure_valid_subset(directory: Path) -> None:
    """Sample Valid-1000 without replacement from ordered valid.json using an isolated RNG."""
    rows = json.loads((directory / 'valid.json').read_bytes())
    subset = random.Random(VALID_SEED).sample(rows, 1000)
    path = directory / 'valid_1000.json'
    if path.exists():
        if json.loads(path.read_bytes()) != subset:
            raise ValueError(f"Unexpected validation subset, refusing to overwrite {path}")
    else:
        save_json(path, subset)


def finish(files):
    # Retain only the verification manifest after the merged splits are written, freeing per-shard JSON space.
    manifest = dict(inputs={p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in files},
                    cwd=str(Path.cwd()), outputs={}, images={})
    for name in ('train.json', 'valid.json', 'ties.json'):
        manifest['outputs'][name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    for f in files:
        manifest['images'].update(json.loads((root / 'parts' / (f.stem + '.json')).read_bytes())['sizes'])
    save_json(root / 'manifest.json', manifest)
    for f in files:
        (root / 'parts' / (f.stem + '.json')).unlink()
    if not any((root / 'parts').iterdir()):
        (root / 'parts').rmdir()


def complete(files):
    if not (root / 'manifest.json').exists():
        return False
    m = json.loads((root / 'manifest.json').read_bytes())
    return (m['cwd'] == str(Path.cwd())
            and m['inputs'] == {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in files}
            and all((root / p).is_file() and hashlib.sha256((root / p).read_bytes()).hexdigest() == h
                    for p, h in m['outputs'].items())
            and all((root / p).is_file() and (root / p).stat().st_size == n
                    for p, n in m['images'].items()))


def convert(file):
    # The same edit task can span shards; use thread-local temp filenames for concurrent content-addressed writes.
    import threading
    part = root / 'parts' / (file.stem + '.json')
    stamp = [file.stat().st_size, file.stat().st_mtime_ns]
    if part.exists():
        old = json.loads(part.read_bytes())
        if old['stamp'] == stamp and all((root / p).stat().st_size == n
                                        for p, n in old['sizes'].items() if (root / p).exists()) and all(
                                            (root / p).is_file() for p in old['sizes']):
            return file.name
    seen, sizes, rows = {}, {}, []
    for batch in pq.ParquetFile(file).iter_batches(batch_size=16, use_threads=False):
        if shutil.disk_usage(root).free < reserve:
            raise RuntimeError('Free disk space dropped below the reserved threshold')
        for r in batch.to_pylist():
            key = r['key']
            if Path(key).name != key or key in ('', '.', '..'):
                raise ValueError(key)

            def extract(field, ident):
                data = r[field]['bytes']
                digest = hashlib.sha256(data).hexdigest()
                ref = (key, ident)
                if ref in seen:
                    if seen[ref][0] != digest:
                        raise ValueError((ref, 'Image identifier maps to different byte content'))
                    return seen[ref][1]
                with Image.open(io.BytesIO(data)) as im:
                    im.load()
                    suffix = {'JPEG': 'jpg', 'PNG': 'png', 'WEBP': 'webp'}[im.format]
                rel = f'images/{key}/{digest}.{suffix}'
                dest = root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists() or hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
                    tmp = dest.with_suffix(f'.{threading.get_ident()}.tmp')
                    try:
                        tmp.write_bytes(data)
                        tmp.replace(dest)
                    finally:
                        tmp.unlink(missing_ok=True)
                seen[ref] = digest, rel
                sizes[rel] = len(data)
                return rel

            vote = r['vote_type']
            gap = r['left_overall_score'] - r['right_overall_score']
            if vote != ('leftvote' if gap > 0 else 'rightvote' if gap < 0 else 'tie'):
                raise ValueError(r['unique_key'])
            out = dict(key=key, unique_key=r['unique_key'], prompt=r['instruction'],
                       path_src=extract('source_img', 'source'), tie_case=vote == 'tie',
                       vote_type=vote, confidence=1.0, choice_dist=None)
            sides = ('right', 'left') if vote == 'rightvote' else ('left', 'right')
            for i, side in enumerate(sides, 1):
                ident = r[side + '_img_rel']
                out[f'path{i}'] = extract(side + '_output_image', ident)
                out[f'id{i}'] = ident
                out[f'model{i}'] = r[side + '_model']
                for short, name in [('dim1', 'instruction_following'), ('dim2', 'quality_aesthetic'),
                                    ('overall', 'overall')]:
                    out[f'model{i}_{short}_score'] = r[f'{side}_{name}_score']
            rows.append(out)
    save_json(part, dict(stamp=stamp, sizes=sizes, rows=rows))
    return file.name


def merge(files):
    """Split by (source image, instruction) key and isolate ties -> 128,669 train, 6,780 valid, 35,323 ties."""
    # Preserve original preference direction; isolate ties so they never enter the strong-preference BT loss.
    keys, ids, sources, images = defaultdict(set), set(), {}, {}
    for f in files:
        for r in json.loads((root / 'parts' / (f.stem + '.json')).read_bytes())['rows']:
            k = r['key']
            if sources.setdefault(k, r['path_src']) != r['path_src'] or r['unique_key'] in ids:
                raise ValueError(r['unique_key'])
            ids.add(r['unique_key'])
            keys[k].add(tuple(sorted((r['id1'], r['id2']))))
            for i in (1, 2):
                ref = k, r[f'id{i}']
                if images.setdefault(ref, r[f'path{i}']) != r[f'path{i}']:
                    raise ValueError(ref)
    print(len(ids), len(keys), len(images), Counter(map(len, keys.values())), flush=True)
    if (len(ids), len(keys)) != (EXPECTED_ROWS, EXPECTED_KEYS):
        raise ValueError('Incomplete upstream data')
    # Group-level split: every preference pair of a key stays on one side.
    valid = set(random.Random(VALID_SEED).sample(sorted(keys), VALID_GROUPS))
    splits = {'train': [], 'valid': [], 'ties': []}
    for f in files:
        for r in json.loads((root / 'parts' / (f.stem + '.json')).read_bytes())['rows']:
            split = 'valid' if r['key'] in valid else 'train'
            r['split'] = split
            for p in ('path_src', 'path1', 'path2'):
                r[p] = os.path.relpath(root / r[p])
            splits['ties' if r['tie_case'] else split].append(r)
    for name, rows in splits.items():
        print(name, len(rows), flush=True)
        save_json(root / (name + '.json'), rows)


if __name__ == '__main__':
    # Disable transparent huge pages only for this process; this avoids memory
    # fragmentation on long shared-server packing jobs.
    if os.uname().sysname == "Linux":
        ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=Path('data/EditReward-Data/data'),
                        help='Directory containing the 68 upstream Parquet shards.')
    parser.add_argument('--output', type=Path, default=Path('data/pairs4b'),
                        help='Output root for train/valid/ties JSON and images/.')
    parser.add_argument('--workers', type=int, default=6,
                        help='Parallel Parquet shard workers.')
    parser.add_argument('--reserve-gib', type=int, default=120,
                        help='Abort if free disk space drops below this many GiB.')
    args = parser.parse_args()
    root, reserve = args.output, args.reserve_gib * 2**30
    files = sorted(args.source.glob('*.parquet'))
    if len(files) != EXPECTED_SHARDS:
        raise ValueError(f'Expected {EXPECTED_SHARDS} shards, found {len(files)}')
    if complete(files):
        ensure_valid_subset(root)
        print('Manifest matches current inputs; reusing existing indices and images.')
        raise SystemExit
    (root / 'parts').mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool:
        for i, name in enumerate(pool.map(convert, files), 1):
            print(i, name, flush=True)
    merge(files)
    ensure_valid_subset(root)
    finish(files)
