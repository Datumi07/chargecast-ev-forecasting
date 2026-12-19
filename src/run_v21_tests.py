"""Run the existing and V2.1 tests, recording reproducible acceptance metadata."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'data/processed/lifecycle_v2_1')
    parser.add_argument('--extra-packages',type=Path)
    args=parser.parse_args()
    sys.path.insert(0,str(ROOT))
    if args.extra_packages:sys.path.append(str(args.extra_packages.resolve()))
    audit=ROOT/'reports'/args.output.name;audit.mkdir(parents=True,exist_ok=True)
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
    def ids(items):
        for item in items:
            if isinstance(item,unittest.TestSuite):yield from ids(item)
            else:yield item.id()
    names=list(ids(suite))
    with (audit/'full_tests.log').open('w',encoding='utf-8') as log:
        result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    report={'tests_run':result.testsRun,'passed':result.testsRun-len(result.failures)-len(result.errors)-len(result.skipped),'failures':len(result.failures),'errors':len(result.errors),'skipped':[{'test':test.id(),'reason':reason} for test,reason in result.skipped],'test_ids':names,'success':result.wasSuccessful()}
    (audit/'test_results.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    versions={}
    for name in ['pandas','numpy','openpyxl','matplotlib','streamlit']:
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]='not installed'
    (audit/'environment.json').write_text(json.dumps({'python':platform.python_version(),'packages':versions},indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='test_ids'},indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)

if __name__=='__main__':main()
