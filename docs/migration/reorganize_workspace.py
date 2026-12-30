"""One-time, same-filesystem directory migration with a saved path map.

Run --check before --apply. Raw outputs and model files are only renamed.
Mechanical source/doc/venv path edits are backed up before being applied.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit


ROOT = Path('/data1/workspace/jingzhe/LLM')
PROJECT = ROOT / 'LLM-Inference'
HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / 'MAPPING.json').read_text())
MOVES = [(ROOT / old, ROOT / new) for old, new in CONFIG['moves']]
PREFIXES = sorted(MOVES, key=lambda pair: len(str(pair[0])), reverse=True)
EXCLUDED = {'.git', '__pycache__', 'upstream', '.venv-vllm030', '.cache-vllm030',
            'training', 'teacher', 'activations', 'node_modules', 'migration', 'code_snapshot'}
VENDOR = {ROOT / 'LLM-view/llm-modules', ROOT / 'LLM_mem/inferworkframe/vllm'}
TEXT_SUFFIXES = {'.py', '.sh', '.md', '.yaml', '.yml', '.toml', '.code-workspace'}


def relocate(path):
    path = Path(os.path.normpath(path))
    for old, new in PREFIXES:
        if path == old or old in path.parents:
            return new / path.relative_to(old)
    return path


def git_status(path):
    return subprocess.check_output(['git', '-C', str(path), 'status', '--porcelain'], text=True)


def inventory(path):
    files = size = 0
    for current, dirs, names in os.walk(path):
        for name in names:
            entry = Path(current) / name
            if not entry.is_symlink():
                files += 1
                size += entry.stat().st_size
    return dict(files=files, bytes=size)


def candidates():
    for current, dirs, names in os.walk(ROOT):
        parent = Path(current)
        dirs[:] = [name for name in dirs if name not in EXCLUDED and parent / name not in VENDOR]
        for name in names:
            path = parent / name
            if path.is_symlink() or path.suffix not in TEXT_SUFFIXES:
                continue
            # Preserve machine-readable run artifacts; Markdown reports can have links repaired.
            if 'results' in path.parts and path.suffix != '.md':
                continue
            if path.stat().st_size <= 2_000_000:
                yield path


def rewrite_link(match, old_file, new_file):
    label, ref = match.group(1), match.group(2)
    parts = urlsplit(ref)
    if parts.scheme or parts.netloc or ref.startswith('#'):
        return match.group(0)
    raw, sep, anchor = ref.partition('#')
    decoded = unquote(raw)
    if decoded.startswith('/'):
        target = relocate(Path(decoded))
        changed = str(target)
    else:
        target = relocate(old_file.parent / decoded)
        changed = os.path.relpath(target, new_file.parent)
        if raw.endswith('/'):
            changed += '/'
    return f'[{label}]({changed}{sep}{anchor})'


def replacements():
    pairs = []
    for old, new in PREFIXES:
        pairs.append((str(old), str(new)))
        rel = old.relative_to(ROOT)
        if rel.parts[0] in {'LLM-view', 'LLM_mem'}:
            pairs.append((str(ROOT.parent / rel), str(new)))
    return sorted(pairs, key=lambda pair: len(pair[0]), reverse=True)


def rewrite_text(original, old_file, new_file):
    text = original
    if old_file.suffix == '.md':
        text = re.sub(r'\[([^\]]*)\]\(([^\s)]+)\)',
                      lambda match: rewrite_link(match, old_file, new_file), text)
    # Full paths first, then Python paths relative to the project root.
    for old, new in replacements():
        text = text.replace(old, new)
    relative = [
        ('LLM_mem/work/inference1', 'experiments/dual_gpu_pipeline'),
        ('LLM_mem/work/rate', 'early_exploration/parallel_framework'),
        ('LLM_mem/inferworkframe/vllm', 'references/vllm'),
    ]
    for old, new in relative:
        text = text.replace(old, new)
    names = {
        'task_neuron_specialization_20261001': 'category_neuron_selection',
        'task_neuron_recovery_20261001': 'speculative_correctness',
        'verification_efficiency_20261002': 'verifier_optimization',
        'task_neuron_recovery_pilot_20261003': 'category_draft_recovery',
        'moe_module_probe_20261012': 'moe_neuron_modules',
        'moe_order_binding_probe_20261012': 'moe_order_binding',
        'sparse_draft_probe': 'sparse_self_draft',
    }
    for old, new in names.items():
        text = text.replace(old, new)
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if PROJECT.exists():
        raise SystemExit('Destination exists; this one-time migration will not replay or overwrite it.')
    sources = [path for path, _ in MOVES]
    for old, new in MOVES:
        if not old.exists() or new.exists():
            raise SystemExit(f'Invalid source or occupied target: {old} -> {new}')
        if old.stat().st_dev != ROOT.stat().st_dev:
            raise SystemExit(f'Cross-filesystem move refused: {old}')
    for old in sources:
        if any(other != old and other in old.parents for other in sources):
            raise SystemExit(f'Overlapping move sources: {old}')
    own = list(candidates())
    snapshots = {str(path.relative_to(ROOT)): inventory(path) for path in VENDOR}
    before_git = {str(path.relative_to(ROOT)): git_status(path)
                  for path in (ROOT / 'LLM-view/llm-modules', ROOT / 'LLM-view/sparse_draft_probe')}
    protected = {}
    for old, _ in MOVES:
        # Inode + size confirms that large assets and raw records are moved, not re-created.
        if old.is_dir() and ('LLM-view' in old.parts or old.name == 'inference1' or old.name == 'test0'):
            for current, dirs, names in os.walk(old):
                dirs[:] = [name for name in dirs if name not in {'.git', '__pycache__', 'upstream', '.venv-vllm030', '.cache-vllm030'}]
                for name in names:
                    path = Path(current) / name
                    if path.is_symlink():
                        continue
                    if path.suffix in {'.pt', '.pth', '.jsonl', '.arrow', '.parquet', '.npz', '.npy'} or ('results' in path.parts and path.suffix == '.json'):
                        st = path.stat()
                        protected[str(path.relative_to(ROOT))] = [st.st_ino, st.st_size]
    summary = dict(move_count=len(MOVES), source_text_files=len(own),
                   protected_assets=len(protected), vendor_inventory=snapshots)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not args.apply:
        return
    log = PROJECT / 'docs/migration'
    for old, new in MOVES:
        new.parent.mkdir(parents=True, exist_ok=True)
        old.rename(new)
    edits = []

    def save_edit(path, before, after, original_path):
        if before == after:
            return
        backup = log / 'original_backup' / original_path.relative_to(ROOT)
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_bytes(before)
        path.write_bytes(after)
        edits.append(dict(old=str(original_path.relative_to(ROOT)), new=str(path.relative_to(ROOT))))

    for old_file in own:
        new_file = relocate(old_file)
        before = new_file.read_bytes()
        try:
            text = before.decode('utf-8')
        except UnicodeDecodeError:
            continue
        after = rewrite_text(text, old_file, new_file).encode('utf-8')
        save_edit(new_file, before, after, old_file)
    old_env = ROOT / 'LLM_mem/work/inference1/.venv-vllm030'
    env = relocate(old_env)
    for path in [env / 'pyvenv.cfg', *sorted((env / 'bin').iterdir())]:
        if path.is_symlink() or not path.is_file():
            continue
        before = path.read_bytes()
        try:
            text = before.decode('utf-8')
        except UnicodeDecodeError:
            continue
        for old, new in replacements():
            text = text.replace(old, new)
        save_edit(path, before, text.encode('utf-8'), old_env / path.relative_to(env))
    verified = 0
    for old, expected in protected.items():
        st = relocate(ROOT / old).stat()
        if [st.st_ino, st.st_size] != expected:
            raise RuntimeError(f'Protected asset identity changed: {old}')
        verified += 1
    for path, expected in snapshots.items():
        if inventory(relocate(ROOT / path)) != expected:
            raise RuntimeError(f'Vendor contents changed: {path}')
    # Only empty old containers are removed. Nonempty leftovers stop the migration.
    for rel in ('LLM-view', 'LLM_mem/work', 'LLM_mem/inferworkframe', 'LLM_mem'):
        path = ROOT / rel
        path.rmdir()
    report = dict(summary, completed=True, moves=CONFIG['moves'],
                  verified_asset_identity=verified, mechanical_edits=edits,
                  git_status_before=before_git,
                  raw_results_rewritten=False, legacy_symlinks_created=False)
    (log / 'RESULT.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(completed=True, moved=len(MOVES), path_edits=len(edits),
                          assets_verified=verified), ensure_ascii=False))


if __name__ == '__main__':
    main()
