"""Paired comparison within a single initialized instance of the simulator."""
from pathlib import Path
import runpy, json, sys
from sdk import make
run=runpy.run_path(str(Path(__file__).parent/'virtual/gym/agent.py'))['run']
with make('snowmen',limit=15) as session:
    class Client:
        def reset(self):
            return session.reset(seed=6)
        def step(self,action):
            return session.step(action)
    for record in (False,True):
        session.recording=Path(sys.argv[1]) if record else None
        run(Client())
        print(json.dumps(dict(recording=record,**session.result['diagnostics'])),flush=True)
