"""Shared file checksums and verified archive writer for dataset reconstruction."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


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
