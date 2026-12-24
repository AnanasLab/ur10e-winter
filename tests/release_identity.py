"""Check actual imports and hashes against this extracted release."""
import hashlib,sys,math
from pathlib import Path
import sdk,runtime.episode,service.dispatch,rig,video.winter_video
import sorbonne.model,sorbonne.winter_fir,sorbonne.winter
import sorbonne_control.gifts,sorbonne_control.winter,sorbonne_control.control
from sorbonne_control.control import PROFILE
from sorbonne.winter import STAR_MAX_TILT_DEG, PIN_HEIGHT_MM
root=Path(__file__).resolve().parents[1]
for manifest,folder in [('winter.sha256',root),('assets.sha256',root/'scene')]:
    rows=(root/manifest).read_text().splitlines()
    for line in rows:
        digest,f=line.split('  ',1)
        p=folder/f
        assert p.resolve().is_relative_to(root) and not p.is_symlink(),p
        with p.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==digest,p
    print(manifest,len(rows),hashlib.sha256((root/manifest).read_bytes()).hexdigest())
for name,module in sorted(sys.modules.copy().items()):
    if name.split('.')[0] in ('sorbonne','sorbonne_control','sdk','rig','service','runtime','backends','scenarios','evaluators','video') and getattr(module,'__file__',None):
        p=Path(module.__file__).resolve()
        assert p.is_relative_to(root),p
        print(name,p.relative_to(root))
spec=sdk.specification()
assert spec['rules']['gift_radius_m']==sorbonne_control.gifts.TREE_SCORE_RADIUS
assert spec['rules']['star_tilt_deg']==STAR_MAX_TILT_DEG
assert spec['cad']['snowmen']['pin_height_m']==PIN_HEIGHT_MM*.001
assert abs(spec['clock']['controller_hz']*PROFILE.dt-1)<1e-10
assert spec['cad']['snowmen']['bore_depth_m']==sorbonne.winter.BORE_END_MM/1000
assert spec['rules']['snow_pin_test_depth_m']==sorbonne.winter.BORE_DEPTH_MM/1000
assert spec['home'][4]==math.pi/2
assert len(sorbonne.winter_fir.BRANCHES)==29
diameters = sorbonne.winter.DIAMETERS
assert spec["variable"]["ornament_diameter_m"] == [min(diameters)/1000, max(diameters)/1000]
assert all(b-a == 1000*spec["variable"]["ornament_step_m"] for a,b in zip(diameters, diameters[1:]))
print('OK')
