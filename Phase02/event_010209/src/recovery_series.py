from recover import *
queue=[s['label']for s in rows if not done(s['label'])]
while queue:
 for k in queue.copy():
  if done(k):queue.remove(k);continue
  if not ready(k):continue
  try:recover(k)
  except Exception:print('RECOVERY_HOLD',k,flush=True);traceback.print_exc()
  queue.remove(k)
  save('events',[get(P('dyn')/r['label']/'qc.json')for r in rows if done(r['label'])])
 if queue:time.sleep(10)
print('Fields present',len(list(P('dyn').glob('D*/qc.json'))),flush=True)

