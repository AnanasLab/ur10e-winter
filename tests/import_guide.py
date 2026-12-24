"""Convert the Guide v3 STL archive to compact metre-scale indexed meshes."""

import trimesh, io, numpy as np, zipfile, sys

with zipfile.ZipFile(sys.argv[1]) as z:
    for n in z.namelist():
        if n.endswith(".stl"):
            m = trimesh.load(io.BytesIO(z.read(n)), file_type="stl")
            p = n[7:-4]
            assert m.is_watertight
            print(p, m.bounds, len(m.faces))
            np.savez_compressed(
                "scene/winter/" + p,
                v=np.asarray(m.vertices * 0.001, "f"),
                f=np.asarray(m.faces, "i"),
            )
