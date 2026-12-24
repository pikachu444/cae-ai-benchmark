import pathlib,hashlib,json,zipfile,csv,collections,re,base64,zlib
from pathlib import Path as P
source=list(csv.DictReader(open('review/sources.csv',encoding='utf-8-sig')))
assert len(source)==16
for s in source:
 p=P('raw')/s['file']
 assert p.stat().st_size==int(s['size'])
 with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==s['sha256']
 if p.suffix=='.zip':
  with zipfile.ZipFile(p) as z:assert z.testzip() is None
for name,signature in [('yaris','f68913788cbe520709323f76214054f16bdbeeb2b7ddd6dad3f4defccb15a2b6e9df62d50146d17809e4155a786082c7'),('camry','ab781414ef68e424b2ccf1560a2ed9d43f558ae98fe0d10c3ea849ff6f4fdedae9716912005b45375bbc2e8bcf0dfc38'),('coarse','4f2b837ba0c85c2ef123a75201ac341c5de6763fb2768b818d41ec4c027af921aabea83f0069bfa8b457a56c44c34ed0')]:
 with open('raw/'+name+'.zip','rb') as fp:assert hashlib.file_digest(fp,'sha384').hexdigest()==signature
rows=list(csv.DictReader(open('review/parts.csv',encoding='utf-8-sig')))
assert len(set((r['model'],r['source_id_or_display_order']) for r in rows))==len(rows)
print('source files and ZIP verified',len(source),'groups',collections.Counter(x['model'] for x in rows))
d=P('review/CAE-02.html').read_text()
assert '@@CATALOG@@' not in d and '<script src=' not in d
for p in P('build').glob('*.b64'):
 s=p.read_text();assert s in d
 b=zlib.decompress(base64.b64decode(s));m=json.loads(p.with_suffix('.json').read_bytes())
 for o in m['parts']:
  assert len(b)>=o['offset']+(o['nv']*6+3)//4*4+(2 if o['nv']<65536 else 4)*(o['nf']*3+o['ne']*2)
pdf=P('review/CAE-02.pdf').read_bytes()
assert len(re.findall(rb'/Type /Page\b',pdf))==15 and pdf.rstrip().endswith(b'%%EOF')
print('PDF OK, viewer data complete')
