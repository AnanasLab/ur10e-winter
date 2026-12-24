from pathlib import Path
f=Path("code/vision.py")
s=f.read_text().replace("from sorbonne.model import table_pose","from sorbonne.model import table_pose, RIG\nfrom functools import lru_cache\n\n@lru_cache(maxsize=8)\ndef rectify(name, shape, params):\n    k=np.array(params).reshape(3,3)\n    return cv2.initUndistortRectifyMap(k,np.array(RIG[name][\"D\"]),None,k,shape,cv2.CV_16SC2)\n").replace("        self.time =", "        if any(RIG[name][\"D\"]):\n            maps=rectify(name,self.rgb.shape[:2][::-1],tuple(self.K.ravel()))\n            self.rgb=cv2.remap(self.rgb,*maps,cv2.INTER_LINEAR)\n        self.time =").replace("v[...,2:3] - .5","v[...,2:3]").replace("uv+.5-self.K","uv-self.K")
f.write_text(s)
f=Path("code/spheres.py");f.write_text(f.read_text().replace("uv[use]+.5-c.K","uv[use]-c.K"))
