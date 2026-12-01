"""Run selected test episodes for the paper's trajectory figures and save positions.
Usage: python scripts/figures/run_traj.py <method> <env> <task> <trial>
method: oe (OE-CLBF, GAT 0.5, exploration) | oe_noexp | unison (frozen) | unison_noplan
"""
import sys, json, yaml, numpy as np
from unison.paths import CONFIG, FROZEN, GAT, RAW, ROOT, run_path
FIG = ROOT / 'results' / 'figures'; FIGDATA = FIG / 'data'
FIG.mkdir(parents=True, exist_ok=True); FIGDATA.mkdir(parents=True, exist_ok=True)
from unison.benchmark.evaluate import episodes
method, e, k, tr = sys.argv[1], *map(int, sys.argv[2:5])
cfg = yaml.safe_load(open(CONFIG))
ep = [x for x in episodes(cfg) if (x['env'], x['task'], x['trial']) == (e, k, tr)][0]
frozen = json.load(open(FROZEN))['params']
s = np.array([cfg['world']['width'], cfg['world']['height']])
if method.startswith('oe'):
    import copy
    from unison.oeclbf.attention import make_attention
    from unison.oeclbf.sim import run_episode
    c = copy.deepcopy(cfg); c['exploration']['enabled'] = (method == 'oe')
    att = make_attention('gat', c, str(GAT))
    out = run_episode(ep['world'], ep['S'], ep['G'], ep['L'], c, att, 0.5, seed=ep['seed'], record=True)
    X = out['record']['X']; P = X[:, :, :2] * s; act = out['record']['active']
    T = int(out['end_step'].max()) if 'end_step' in out else int(out['steps'].max())
    P = P[:T + 1]; act = act[:T + 1]
else:
    from unison.unison import run_episode_unison
    prm = dict(frozen, record_traj=True)
    if method == 'unison_noplan': prm['planner'] = 'none'
    out = run_episode_unison(ep['world'], ep['S'], ep['G'], ep['L'], cfg, seed=ep['seed'], params=prm)
    P = np.array([p for p, st in out['traj']]); act = np.array([st == 0 for p, st in out['traj']])
w = ep['world']
np.savez(FIGDATA / f'{method}_{e}_{k}_{tr}.npz', P=P, active=act, status=out['status'], steps=out['steps'],
         S=ep['S'], G=ep['G'], rects=w.rects, circles=w.circles, kinds=np.array(out['collision_kind']))
print(method, e, k, tr, 'status', out['status'].tolist(), 'steps', out['steps'].tolist())
