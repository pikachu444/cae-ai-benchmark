def begin(k,folder,until='6.05'):
 d=out/folder/k;orig=root/k
 assert not [p for p in psutil.process_iter() if p.name().lower().startswith(('engine_win64','starter_win64'))]
 assert psutil.virtual_memory().available>1.15*2**30 and shutil.disk_usage('C:/').free>18*2**30
 d.mkdir(parents=True,exist_ok=False)
 data=d/(k+'.k')
 shutil.copyfile(orig/data.name,data)
 deck=d/(k+'_0001.rad')
 s=f"""/H3D/DT
0 0.05
/H3D/NODA/DIS
/H3D/NODA/DIS/TMAX
/H3D/NODA/CONT/TMAX
/RUN/{k}/1/
{until}
/TFILE/4
0
/STOP
0 0 0 1 1
/PARITH/OFF
/TH/TITLE
"""
 deck.write_text(s)
 rc=run(d,'starter',['-i',data.name,'-np','1','-nt','4'])
 assert rc==0,(d/'starter.log').read_text('latin1')[-600:]
 rst=d/(k+'_0000_0001.rst')
 print('rst',rst.stat().st_size,(orig/rst.name).stat().st_size,'deck',deck.read_text()[:100])
 shutil.copyfile(deck,d/'after_starter.txt')
 deck.write_text(s)
 (d/'input.json').write_text(json.dumps(dict(k=k,engine=sha(ex/'engine_win64.exe'),starter=sha(ex/'starter_win64.exe'),rst=sha(rst),original=sha(data),deck=sha(deck),at=time.time())))
 return d

