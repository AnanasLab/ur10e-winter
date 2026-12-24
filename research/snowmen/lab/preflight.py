import sys,os,zipfile,json,pathlib,tempfile
from service.projects import validate
from service.worker import Project
P=pathlib.Path
s=P(os.environ['S'])
with tempfile.TemporaryDirectory(dir=s) as d:
 root=P(d)/'project'; meta=validate(P(sys.argv[1]).read_bytes(),root)
 with Project(root) as proc:print('ready',meta['entry'])
