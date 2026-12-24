"""Virtual only. Check arrival after full-distance moves, including TCP-bound motion."""
origin = None
n = 0


def policy(obs):
    global origin,n
    if origin is None:
        origin=obs['q'].copy()
    while n<4:
        q=origin.copy()
        q[5 if n<2 else 0] += 0. if n%2 else (.55 if n==0 else .30)
        if max(abs(q-obs['q']))<.001 and max(abs(obs['dq']))<.001:
            n+=1
        else:
            return q,0.
    return {'finish':True}
