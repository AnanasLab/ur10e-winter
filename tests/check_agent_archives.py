"""Validate the exact project archives and source trees without executing policies."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from service.projects import validate

def check():
    agents = root / "agents"
    archives = sorted(agents.glob("*/*.zip"))
    assert len(archives) == 12, len(archives)
    historical = {"FirLane.zip", "Snowmen.zip"}
    for archive in archives:
        src = archive.with_suffix("") if archive.parent.name == "gym" else archive.parent / "src"
        with zipfile.ZipFile(archive) as z:
            meta = json.loads(z.read("winter.json"))
            assert set(z.namelist()) == set(meta["files"]) | {"winter.json"}
            for name in z.namelist():
                data = z.read(name)
                assert (src / name).read_bytes() == data, (archive, name)
                if name != "winter.json":
                    assert hashlib.sha256(data).hexdigest() == meta["files"][name]
        if archive.name in historical:
            assert meta["mode"] == "async"
            print("archive only", archive.name)
        else:
            validate(archive.read_bytes())
            print("validated", archive.name)

if __name__ == "__main__":
    check()
