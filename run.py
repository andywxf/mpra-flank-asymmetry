"""Offline reproduction entry point. Run with python run.py [--quick]."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick',action='store_true',help='Skip the prediction refit and figure rendering')
    args=parser.parse_args()
    if not __debug__ or sys.flags.optimize:
        raise SystemExit('Checks require normal Python, without -O or PYTHONOPTIMIZE.')
    base=Path(__file__).resolve().parent
    for name,expected in json.loads((base/'checksums.json').read_text()).items():
        if hashlib.sha256((base/name).read_bytes()).hexdigest()!=expected:
            raise SystemExit('Unexpected input checksum: '+name)
    tasks=['agreement','tert','audit']
    if not args.quick:
        tasks+=['predict','figures']
    for task in tasks:
        print('Running',task,flush=True)
        subprocess.run([sys.executable,'-B','-X','utf8',str(base/(task+'.py'))],cwd=base,check=True)
    print('All requested checks passed. See outputs/.')

if __name__=='__main__':
    main()
