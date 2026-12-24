"""Optional, once on a private Winter-30 installation. Preserve the worker sandbox."""

import hashlib
import sys
from pathlib import Path

base = Path(sys.argv[1])
file = base / "sorbonne_control/isolated.py"
text = file.read_text()
if "WINTER_DESK_LOG" in text:
    sys.exit(0)
if (
    hashlib.sha256(file.read_bytes()).hexdigest()
    != "656b46c7edf4ea765c78d70fa8ff74c1dc536a309e12ce2ec825e82eecb32693"
):
    sys.exit("Expected pristine Winter-30 isolated.py")
assert (
    text.count("stderr=subprocess.DEVNULL,") == 1
    and text.count("self.pool = ThreadPoolExecutor(1)") == 1
)
text = text.replace(
    "stderr=subprocess.DEVNULL,",
    'stderr=subprocess.PIPE if os.getenv("WINTER_DESK_LOG") or Path(path).name=="project" else subprocess.DEVNULL,',
)
text = text.replace(
    "self.pool = ThreadPoolExecutor(1)",
    """if self.p.stderr is not None:
            from threading import Thread
            logfile = Path(os.getenv("WINTER_DESK_LOG") or Path(path).parent.parent / (Path(path).parent.name + ".txt"))
            def drain():
                remaining = 1024*1024
                with self.p.stderr as pipe, logfile.open('xb',buffering=0) as writer:
                    while data := pipe.read1(8192):
                        if remaining:
                            remaining -= writer.write(data[:remaining])
            self.log_thread = Thread(target=drain, daemon=True)
            self.log_thread.start()
        self.pool = ThreadPoolExecutor(1)""",
).replace(
    "self.p.stdout.close()",
    'self.p.stdout.close()\n        if hasattr(self,"log_thread"):self.log_thread.join()',
)
compile(text, str(file), "exec")
file.write_text(text)
print(
    "WinterDesk stderr enabled in private installation",
    hashlib.sha256(file.read_bytes()).hexdigest(),
)
