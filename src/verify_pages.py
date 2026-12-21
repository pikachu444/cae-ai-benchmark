from context import *
import collect
batch=sys.argv[1];job=V/'run'/batch
assert batch=='dyn02'
while not (job/'pages/sha.json').exists():time.sleep(60)
while subprocess.run(['tmux','has-session','-t','=cae-v2-d02'],stderr=-3).returncode==0:time.sleep(15)
root=V/'out'/batch
if (root/'verified_all.json').exists():sys.exit(0)
collect.plan=rd(job/'plan.json');d=root/'kaggle'
record(job/'replay',dict(plan=sha(job/'plan.json'),download=sha(job/'pages/sha.json')))
assert rd(next(d.rglob('exit.json')))==[0,0]
done={p.parent.name:collect.verify(p.parent)for p in sorted(d.rglob('done.json'))}
assert len(done)==6 and set(done)=={x.replace(':','_')for a in collect.plan['devices'].values()for x in a}
dump(root/'verified_all.json',done)
(V/'out/status07.md').write_text('### 후속 PhysicsNeMo 실험\n- E04·E08의 Transolver, GeoTransolver, FIGConvUNet 6개 조합 × 3시드 전 페이지 회수·검산 완료.')

