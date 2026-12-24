"""The same single-owner real-time loop runs trusted Gym code and isolated ZIPs."""

from runtime.episode import Simulation
from service.worker import Project

def run(root,meta,seed,folder,limit,*,log_path=None,record_session=False):
    folder.mkdir()
    with Project(root,log_path=log_path) as proc, Simulation(meta['task'],limit=limit,
              views=meta['cameras'],recording=folder/'session' if record_session else None) as env:
        obs,_=env.reset(seed=seed)
        transition=pending=None
        while not env.done:
            if meta['mode']=='gym' and transition:
                obs=dict(obs,_transition=transition)
            pending=proc.pool.submit(proc.infer,obs)
            with env.condition:
                def wake(_):
                    with env.condition:env.condition.notify_all()
                pending.add_done_callback(wake)
                env.condition.wait_for(lambda:pending.done() or env.done)
            if env.done:break
            try:
                cmd=pending.result()
                # Project.infer returns a validated wire packet. The public
                # simulation API accepts joint/width pairs and explicit finish.
                action = cmd if 'finish' in cmd else (cmd['q_target'], cmd['gripper_width'])
                obs,reward,term,trunc,info=env.step(action)
            except (RuntimeError, ValueError, OSError) as exc:
                env.status='policy_error: '+str(exc)[:300]
                break
            transition=(reward,term,trunc,{k:v for k,v in info.items() if k in
                ('accepted','reason','latency','motion_blocked','status','score','maximum')})
            if term or trunc:break
        result=env.close()
        if meta['mode']=='gym' and not result['status'].startswith('policy_error'):
            if not transition or not (transition[1] or transition[2]):
                transition=(float(result['score']),result['status']!='time_limit',
                            result['status']=='time_limit',dict(status=result['status']))
            if pending is not None and pending.done():proc.terminal(env.obs,transition)
        return result
