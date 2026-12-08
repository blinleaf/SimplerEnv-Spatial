"""Copy two reference assets into the incremental checkout, with source hashes.

No downloads, no changes to the reference repository or original asset store.
Refuses to overwrite nonidentical files. Asset redistribution licenses must be
reviewed separately before publishing the imported binary data.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--reference-root', type=Path, required=True)
    args = p.parse_args()
    subprocess.run([str(ROOT/'tools/assert_incremental_workspace.sh')], cwd=ROOT, check=True)
    dest = ROOT/'ManiSkill2_real2sim/data/custom/incremental/google_diversity'
    source = args.reference_root/'data/custom'
    metadata = json.loads((source/'info_pick_custom_v1.json').read_text())
    selected = {key: metadata[key] for key in ('custom_lemon', 'custom_pear')}
    records = []
    for model_id in selected:
        model_dir = source/'models'/model_id
        for src in sorted(model_dir.iterdir()):
            if not src.is_file():
                continue
            out = dest/'models'/model_id/src.name
            digest = hashlib.sha256(src.read_bytes()).hexdigest()
            if out.exists() and hashlib.sha256(out.read_bytes()).hexdigest() != digest:
                raise ValueError(f'Refusing asset overwrite: {out}')
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.exists():
                shutil.copy2(src, out)
            records.append(dict(path=str(out.relative_to(dest)), sha256=digest))
    commit = subprocess.check_output(['git', '-C', str(args.reference_root), 'rev-parse', 'HEAD'], text=True).strip()
    manifest = dict(source='https://github.com/YangS03/my_maniskill', source_commit=commit,
                    license_status='review_required_before_redistribution', files=records)
    for name, data in [('model_metadata.json', selected), ('provenance.json', manifest)]:
        content = json.dumps(data, indent=2)+'\n'
        out = dest/name
        if out.exists() and out.read_text() != content:
            raise ValueError(f'Refusing metadata overwrite: {out}')
        out.write_text(content)
    print(f'Prepared {len(records)} asset files: {dest}')


if __name__ == '__main__':
    main()
