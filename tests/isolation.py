from sorbonne_control.isolated import Isolated
import numpy as np
from sorbonne.model import Q0
with Isolated('examples/observe.py') as p:
    print(p.decide(dict(images={},image=None,q=Q0,dq=Q0,q_image=None,image_age=None,time=0.),.25))
