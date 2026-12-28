"""Choose the runs for the next Kaggle sessions from the laptop queue, nearest first."""
import json, sys
sys.path.insert(0, '.')
import drive42x as d
# T4 seconds / planned notebook seconds, from the trial of 29 Dec (E01, E10, E9, 09)
RATIO = dict(transolver=.95, meshgraphnet=1.03, meshgraphnet_ar=.93, figconvunet=1.10, geotransolver=1.03)
def plan(need, hours, sessions):
    r = d.lap('look'); assert r['ok']
    lanes = [[[], []] for _ in range(sessions)]; load = [[0, 0] for _ in range(sessions)]; saved = 0
    for x in r['rows']:
        if x['model'] not in RATIO or x['ahead'] < need: continue
        t = x['seconds']*RATIO[x['model']]
        for s in range(sessions):
            g = min((0, 1), key=lambda k: load[s][k])
            if load[s][g]+t <= hours*3600:
                lanes[s][g].append(x['id']); load[s][g] += t; saved += x['seconds']; break
    return r, lanes, load, saved
if __name__ == '__main__':
    need, hours, n = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    r, lanes, load, saved = plan(need, hours, n)
    print(r['current'], r['step'], 'planned left h', r['total']/3600, 'saved h', saved/3600)
    for s in range(n):
        json.dump(lanes[s], open(f'lanes-{s}.json', 'w'))
        print(s, [[i[7:-4] for i in l] for l in lanes[s]], [round(x/3600, 2) for x in load[s]])
    taken = {i for s in lanes for l in s for i in l}
    print('first taken after planned h', min(x['ahead'] for x in r['rows'] if x['id'] in taken)/3600)
