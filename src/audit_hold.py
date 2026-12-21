from context import V,rd

def require_release():
 cfg=rd(V/'conf/protocol_v3.json')
 if cfg.get('hold',True) or cfg.get('pending_full_audit',True):
  raise SystemExit('HOLD: neural training and legacy dispatch disabled for fidelity audit')
 raise SystemExit('Superseded pre-audit code. Do not use saved 4800-step plans.')
