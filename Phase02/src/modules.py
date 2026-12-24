from fetch import *
for tag,path in [('batt','Battery/FWKNAQ9_G01_20210911.stp'),('disp','Display/FW_display_w_cable_bracket.stp'),('hinge','Hinges/13_5_hinge_R_assy.stp')]:
 o=get((tag+'.step','https://raw.githubusercontent.com/FrameworkComputer/Framework-Laptop-13/main/'+path))
 if o:
  pl.Path('raw/'+tag+'.json').write_text(json.dumps(o))
