"""Regression scene for the ring screenshot, using the actual 4-camera renderer."""
from pathlib import Path
import sys
from PIL import Image
from sorbonne_control import Env
from sorbonne_control.gifts import Gifts
from sorbonne.paper import wrap_texture
from sorbonne.paths import ROOT
import hashlib

out=Path(sys.argv[1])
out.mkdir(parents=True,exist_ok=True)
with Env() as env:
    g=Gifts("ring",3)
    for s in g.props()[:-1]:
        p=ROOT/'paper'/wrap_texture(s)
        print(s['form'],p.name,hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
    obs=env.reset(g.props())
    for k,v in obs['images'].items():
        Image.fromarray(v).save(out/(k+'.jpg'),quality=95,subsampling=0)
    print('saved',out,flush=True)
