"""Package current V2 artifacts and originals with byte-size/SHA256 manifests."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT).decode('utf-8',errors='replace')


def write_archive(target, paths, metadata, missing, external=None):
    rows=[{'path':p.relative_to(ROOT).as_posix(),'size_bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(paths)]
    rows += [{'path':name,'size_bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()} for name,data in sorted(metadata.items())]
    rows.append({'path':'audit/MANIFEST.json','size_bytes':0,'sha256':None,'note':'Self checksum omitted to avoid circular hash.'})
    manifest={'included_files':rows,'required_files_not_included':missing,'external_archive':external,'excluded':'Dependencies, caches, virtual environments, credentials, Git internals, model checkpoints, saved forecasts and unrelated binary documents.'}
    for _ in range(20):
        encoded=(json.dumps(manifest,indent=2)+'\n').encode()
        if rows[-1]['size_bytes']==len(encoded):break
        rows[-1]['size_bytes']=len(encoded)
    else:raise RuntimeError('Manifest size did not stabilize')
    metadata['audit/MANIFEST.json']=encoded
    temporary=target.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for p in sorted(paths):z.write(p,p.relative_to(ROOT).as_posix())
        for name,data in sorted(metadata.items()):z.writestr(name,data)
    with zipfile.ZipFile(temporary) as z:
        assert z.testzip() is None
        assert set(z.namelist())=={item['path'] for item in rows}
        for item in rows:
            assert z.getinfo(item['path']).file_size==item['size_bytes']
            if item['sha256']:
                h=hashlib.sha256()
                with z.open(item['path']) as f:
                    for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
                assert h.hexdigest()==item['sha256'],item['path']
    for p in paths:
        row=next(v for v in rows if v['path']==p.relative_to(ROOT).as_posix())
        assert digest(p)==row['sha256'],'Source changed during packaging: '+str(p)
    if target.exists():
        backup=target.with_name(target.stem+'_previous_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.zip')
        target.rename(backup)
    temporary.rename(target)
    return {'path':str(target),'size_bytes':target.stat().st_size,'sha256':digest(target),'members':len(rows),'integrity':'passed'}


def main():
    paths=set()
    for base,exts in [('src',{'.py','.json'}),('tests',{'.py'}),('config',{'.json'}),('docs',{'.md','.csv','.txt'}),('notebooks',{'.ipynb'}),('reports/lifecycle_v2',None),('reports/data_quality',None),('reports/feature_engineering',None),('reports/figures',{'.png'}),('data/processed',{'.gz','.csv','.json','.parquet'})]:
        for p in (ROOT/base).rglob('*'):
            if p.is_file() and not (set(p.parts)&{'__pycache__','.ipynb_checkpoints','.pytest_cache','.venv','venv','node_modules','.audit_deps'}) and (exts is None or p.suffix in exts) and p.suffix not in {'.tmp','.zip'}:
                paths.add(p)
    for name in ['README.md','requirements.txt','requirements-full.txt','reproduce.py','app.py','.gitignore','.gitattributes','.github/workflows/tests.yml','data/README.md']:
        if (ROOT/name).is_file():paths.add(ROOT/name)
    manifests=[json.loads((ROOT/name).read_text()) for name in ['config/input_manifest.json','config/v2_auxiliary_manifest.json']]
    raw=[ROOT/'data/raw'/m['file'] for records in manifests for m in records]
    missing=[{'path':p.relative_to(ROOT).as_posix(),'reason':'Required source absent'} for p in raw if not p.is_file()]
    raw=[p for p in raw if p.is_file()]
    raw_info=write_archive(ROOT/'chargecast_raw_data.zip',raw,{'audit/README.txt':b'Original monthly source files, unchanged. See MANIFEST.json for hashes and sizes.\n'},missing)
    provenance={'packaged_utc':datetime.now(timezone.utc).isoformat(),'head_commit':git('rev-parse','HEAD').strip(),'branch':git('branch','--show-current').strip(),'working_tree_status':git('status','--short'),'note':'Includes uncommitted implementation files; HEAD alone does not identify this snapshot.','raw_archive':raw_info}
    tree=[]
    excluded={'.git','.audit_deps','.venv','venv','env','node_modules','__pycache__','.pytest_cache','.ipynb_checkpoints','.aws','.codex','.agents'}
    # Prune excluded directories during traversal, avoiding credential contents.
    import os
    for directory,dirs,names in os.walk(ROOT):
        dirs[:]=sorted(d for d in dirs if d not in excluded)
        for name in sorted(names):
            if name.startswith('.env') or name.endswith(('.pyc','.tmp')):continue
            p=Path(directory)/name
            tree.append(('* ' if p in paths else '  ')+p.relative_to(ROOT).as_posix())
    commands=(ROOT/'reports/lifecycle_v2/regeneration_commands.txt').read_bytes()
    readme=b'''# Independent audit snapshot: four-source Dataset V2

Original repository paths and file bytes are preserved. Only audit/ entries are
packaging metadata. MANIFEST.json lists every included file with byte size and
SHA256. Raw files are in chargecast_raw_data.zip; its size and hash are recorded
in GIT_PROVENANCE.json. No original source files are omitted when all 52 exist.
Start with docs/lifecycle_v2.md, docs/lifecycle_v2_dictionary.csv,
reports/lifecycle_v2/implementation_report.md, comparison.md, ticket_audit.json,
network_reconciliation.csv, validation.md and artifact_validation.json.
The real V1 and V2 datasets, profiles, features, all V2 row-level audits and PNGs
are included. Historical V1 figures remain labelled V1. Earlier validation log
attempts may contain superseded failures; validation.md names the final results.
No forecasting models were retrained. Dependencies, caches, credentials, model
checkpoints and unrelated saved forecasts are excluded. This contains the current
uncommitted working tree; file hashes identify it more precisely than HEAD.
'''
    metadata={'audit/README.md':readme,'audit/GIT_PROVENANCE.json':(json.dumps(provenance,indent=2)+'\n').encode(),'audit/REPOSITORY_TREE.txt':('Included paths marked with *; dependencies/caches/secrets pruned.\n'+'\n'.join(sorted(tree))+'\n').encode(),'audit/COMMANDS.txt':commands,'audit/TRACKED_WORKTREE_DIFF.patch':git('diff','--no-ext-diff','--binary','HEAD','--','.gitignore','README.md','src','tests','docs','config').encode()}
    expected=['daily_panel_v2.csv.gz','device_profiles_v2.csv','registry_monthly_v2.csv','features_30d.csv.gz','features_90d.csv.gz','auxiliary_features_v2.csv.gz','tickets_normalized_v2.csv.gz','network_summary_v2.csv']
    absent=[{'path':'data/processed/lifecycle_v2/'+name,'reason':'Expected V2 output absent'} for name in expected if not (ROOT/'data/processed/lifecycle_v2'/name).is_file()]
    audit_info=write_archive(ROOT/'chargecast_v2_audit.zip',paths,metadata,absent,raw_info)
    result={'audit_archive':audit_info,'raw_archive':raw_info,'total_size_bytes':audit_info['size_bytes']+raw_info['size_bytes']}
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
