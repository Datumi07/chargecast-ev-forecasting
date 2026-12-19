"""Seal an accepted V2.1 dataset and package all audit files; no fitting."""
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import zipfile
from src.package_v2_audit import digest,write_archive

ROOT=Path(__file__).resolve().parents[1]


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=ROOT/'data/processed/lifecycle_v2_1');parser.add_argument('--archive',type=Path,default=ROOT/'chargecast_v2_1_final_audit.zip');args=parser.parse_args()
    folder=args.output;audit=ROOT/'reports'/folder.name
    validation=json.loads((audit/'artifact_validation.json').read_text())
    tests=json.loads((audit/'test_results.json').read_text())
    issues=json.loads((audit/'remaining_issues.json').read_text())
    if validation['status']!='passed' or tests['failures'] or tests['errors'] or any(x['severity']=='BLOCKER' for x in issues):raise ValueError('BLOCKER: critical validation failed; dataset cannot be accepted')
    if not any('test_exact_backdated_boundary_leak' in name for name in tests['test_ids']):raise ValueError('BLOCKER: exact audit regression was not executed')
    baseline=json.loads((audit/'baseline_preservation.json').read_text())
    for name,value in baseline.items():
        if digest(ROOT/name)!=value:raise ValueError('BLOCKER: preserved baseline changed: '+name)
    summary=json.loads((audit/'reconstruction.json').read_text())
    for record in summary['raw_fingerprints']:
        if digest(ROOT/'data/raw'/record['file'])!=record['sha256']:raise ValueError('BLOCKER: raw source changed')
    summary['status']='READY_FOR_CONTROLLED_BENCHMARK'
    (audit/'reconstruction.json').write_text(json.dumps(summary,indent=2)+'\n')
    artifacts={p.relative_to(folder).as_posix():{'size_bytes':p.stat().st_size,'sha256':digest(p)} for p in folder.rglob('*') if p.is_file() and p.name!='FREEZE.json'}
    code=set()
    for base in ['src','tests','config','docs']:
        for p in (ROOT/base).rglob('*'):
            if p.is_file() and p.suffix in {'.py','.json','.md','.csv','.txt'} and '__pycache__' not in p.parts:code.add(p)
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip()
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT).decode().strip()
    if branch=='main':raise ValueError('BLOCKER: freeze must remain on the lifecycle feature branch')
    freeze={'version':'2.1','status':'READY_FOR_CONTROLLED_BENCHMARK','frozen_utc':datetime.now(timezone.utc).isoformat(),'git_head':head,'branch':branch,'note':'Uncommitted working-tree code is identified by the source hashes; no forecasting accuracy benchmark performed.','artifacts':artifacts,'source_files':{p.relative_to(ROOT).as_posix():digest(p) for p in sorted(code)},'policy':summary['policy'],'raw_fingerprints':summary['raw_fingerprints'],'issues':issues,'validation_sha256':digest(audit/'artifact_validation.json'),'tests_sha256':digest(audit/'test_results.json')}
    frozen_path=folder/'FREEZE.json'
    if frozen_path.exists():
        old=json.loads(frozen_path.read_text())
        if old['artifacts']!=artifacts or old['source_files']!=freeze['source_files']:raise ValueError('Frozen artifact/source changed; do not reseal it')
        freeze=old
    else:frozen_path.write_text(json.dumps(freeze,indent=2)+'\n')
    raw_zip=ROOT/'chargecast_raw_data.zip'
    with zipfile.ZipFile(raw_zip) as z:
        if z.testzip() is not None:raise ValueError('Raw archive failed integrity')
    raw_info={'path':raw_zip.name,'size_bytes':raw_zip.stat().st_size,'sha256':digest(raw_zip),'contains':'All 52 original data/raw files; extract alongside this audit package'}
    paths=set(code)
    for base in ['data/processed','reports/lifecycle_v2',audit.relative_to(ROOT).as_posix(),'reports/data_quality','reports/feature_engineering','notebooks']:
        for p in (ROOT/base).rglob('*'):
            if p.is_file() and p.suffix not in {'.tmp','.zip','.pyc','.pkl','.pickle','.joblib'} and not (set(p.parts)&{'__pycache__','.ipynb_checkpoints','.pytest_cache'}):paths.add(p)
    for name in ['README.md','requirements.txt','requirements-full.txt','.gitignore','.gitattributes','data/README.md','reproduce.py','app.py','.github/workflows/tests.yml','.streamlit/config.toml','docs/network.png','reports/ridge/forecasts.csv.gz','reports/poisson/forecasts.csv','reports/lightgbm/data/forecasts_september.csv.gz']:
        paths.add(ROOT/name)
    # Repository tree is an inventory of source/data/report files only, pruning
    # credentials and dependencies rather than recursively inspecting them.
    import os
    tree=[]
    excluded={'.git','.audit_deps','.venv','venv','env','__pycache__','.pytest_cache','.ipynb_checkpoints','node_modules','.aws','.codex','.agents'}
    for directory,dirs,names in os.walk(ROOT):
        dirs[:]=sorted(d for d in dirs if d not in excluded)
        for name in sorted(names):
            if name.startswith('.env') or name.endswith(('.pyc','.tmp')):continue
            p=Path(directory)/name;tree.append(('* ' if p in paths else '  ')+p.relative_to(ROOT).as_posix())
    metadata={'audit/README.md':b'''# ChargeCast V2.1 final frozen audit

Dataset acceptance is READY_FOR_CONTROLLED_BENCHMARK under declared scenario and
source assumptions, not a claim of deployment readiness or accuracy improvement.
See docs/lifecycle_v2_1.md; reports/lifecycle_v2_1/implementation_report.md,
validation_report.md, model_readiness.md and remaining_issues.json.
FREEZE.json inside data/processed/lifecycle_v2_1 records data/source/raw hashes.
The model loader verifies frozen feature and manifest hashes on load.
Original relative paths and bytes are preserved. V1 and V2 baselines are included.
Only use V2.1 scenario exports and model_data_v21 for a new benchmark. Do not mix
scenario A with B or reuse the legacy V2 masked history. No models were trained.
Original sources are in the separate chargecast_raw_data.zip identified in Git
provenance and the top manifest. The old V2 audit ZIP remains an unchanged baseline.
MANIFEST.json lists every member size and SHA256 (self checksum omitted).
Virtual environments, dependencies, caches, credentials, Git internals, model
checkpoints are excluded. Existing saved forecasts are validation fixtures for
the unchanged dashboard/legacy tests; they are not V2.1 model outputs.
''','audit/GIT_PROVENANCE.json':(json.dumps({'head':head,'branch':branch,'status':subprocess.check_output(['git','status','--short'],cwd=ROOT).decode(),'raw_archive':raw_info,'freeze_sha256':digest(frozen_path)},indent=2)+'\n').encode(),'audit/REPOSITORY_TREE.txt':('\n'.join(sorted(tree))+'\n').encode(),'audit/COMMANDS.txt':(audit/'regeneration_commands.txt').read_bytes()}
    result=write_archive(args.archive,paths,metadata,[],raw_info)
    print(json.dumps({'dataset_status':freeze['status'],'archive':result,'raw_archive':raw_info,'implementation_report':str(audit/'implementation_report.md'),'validation_report':str(audit/'validation_report.md')},indent=2))

if __name__=='__main__':main()
