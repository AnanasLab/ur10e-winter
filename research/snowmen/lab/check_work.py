"""Run validation scripts with project imports redirected to a frozen source directory."""
import sys,os,runpy
from pathlib import Path
D=Path(os.environ['S']); sub=sys.argv[1];sys.path.insert(0,str(D/sub))
import arm,vision,plan,agent
print('source',arm.__file__,vision.__file__,plan.__file__,agent.__file__)
for test in sys.argv[2:]:runpy.run_path(str(D/'lab'/f'{test}.py'),run_name='__main__')
