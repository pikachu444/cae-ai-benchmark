"""Server side: submit one private kernel folder once, or report its state. Run in Phase01/v2 with env.sh.
    submit42.py submit FOLDER SECONDS | status FOLDER | fetch FOLDER REGEX
"""
import json, sys, time, hashlib, re, os
from pathlib import Path
from operator8 import api, quota, metadata, OWNER
import requests  # noqa: F401  (kaggle dependency, fail early)
KNOWN = {r + '-v10' for r in ('cae-dynamic', 'cae-thermal', 'cae-housing', 'cae-side', 'cae-beam', 'cae-phone')} | {'cae-p1-lr-train-val-v9', 'cae-p1-t4-runtime-v8'}


def main(action, folder, *rest):
    d = Path(folder)
    meta = json.loads((d / 'kernel-metadata.json').read_text())
    ref = meta['id']; slug = ref.split('/')[1]
    assert re.fullmatch('cae-long42-[a-z0-9-]+', slug) and ref == OWNER + '/' + slug
    if action == 'submit':
        assert meta['is_private'] is True and meta['enable_internet'] is False and meta['enable_gpu'] is True
        assert not meta['kernel_sources'] and not meta['competition_sources'] and not meta['model_sources']
        assert {s.split('/')[1] for s in meta['dataset_sources']} <= KNOWN
        mine = {s.ref for p in (1, 2) for s in api.dataset_list(mine=True, page=p) if s.is_private}
        assert set(meta['dataset_sources']) <= mine
        assert not any(k.ref == ref for k in api.kernels_list(mine=True, search='long42', page_size=100))
        q = quota(); left = q['allowed_s'] - q['used_s'] - q['reserved_s']; seconds = int(rest[0]); keep = int(rest[1])
        assert left >= seconds + keep, ('quota', left)
        with (d / 'attempt.json').open('x') as f:
            json.dump(dict(at=time.time(), quota=q, timeout=seconds, sha256=hashlib.sha256((d / 'train.py').read_bytes()).hexdigest()), f)
        r = api.kernels_push(str(d), timeout=str(seconds), acc='NvidiaTeslaT4')
        (d / 'reply.json').write_text(json.dumps(dict(at=time.time(), error=str(r.error or '')[:300], datasets=r.invalid_dataset_sources, version=r.version_number, id=r.kernel_id)))
        print((d / 'reply.json').read_text())
        return
    if action == 'fetch':
        (d / 'received').mkdir(exist_ok=True)
        api.kernels_output(ref, str(d / 'received'), file_pattern=rest[0], force=True, quiet=True, page_size=100)
    m = metadata(slug)
    assert m['is_private'] and not m['enable_internet'] and m['current_version_number'] == 1
    q = quota()
    print('STATE', api.kernels_status(ref).status.name, 'left_s', round(q['allowed_s'] - q['used_s'] - q['reserved_s']))


main(*sys.argv[1:])
