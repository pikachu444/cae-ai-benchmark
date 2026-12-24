from pathlib import Path
p=Path('src/make.py')
s=p.read_text().replace('459.5,460.5','460.5,465.5').replace('rect(52,89,6)','rect(48,84,8)').replace('(-25,','(-23,').replace('y+27*k','y+25*k')
s=s.replace('(-335,-239','(-325,-239').replace('(-233,-140','(-233,-150').replace('(-342,7,91,106)','(-332,7,79,98)').replace('(-140,6,82,97)','(-150,31,78,97)')
s=s.replace("   part(name+'측 '+['차체", """   if j==2:
    def limit(a):return -131-sign*.40*a
    wedge=prism([[xx,y+yy,z-64] for xx,yy in [(limit(-48),-48),(limit(48),48),(-85,48),(-85,-48)]],Z*128)
    flange=cut(flange,wedge)
   part(name+'측 '+['차체""")
s=s.replace('if num==532:stage=', 'if num in [532,533,537,540,543]:stage=').replace('787+17*u,410','793+12*u,418').replace('u,34)],31','u,34)],22')
s=s.replace('c=V([-822,sign*564,864])','c=V([-816,sign*564,870])').replace('ring(c,Z,62,35,8)','ring(c,Z,50,35,6)').replace('48*math.cos(th),48*math.sin(th)','42*math.cos(th),42*math.sin(th)').replace('u-Z,Z,5,12','u-Z,Z,4,12').replace('u+8*Z,Z,8,9','u+6*Z,Z,6.7,6').replace('u-18*Z,Z,9,5,18','u-8*Z,Z,7,4,8')
s=s.replace('plate(-774,sign*530,872,58,39,21,8)','plate(-774,sign*549,876,33,23,8,3)').replace('plate(-820,sign*515,872,31,26,21,3)','plate(-796,sign*524,876,21,21,8,3)').replace('z=893','z=884').replace('(-805,535),(-766,558),(-602,393),(-602,0),(-650,0),(-650,370)','(-791,542),(-763,558),(-633,393),(-633,0),(-676,0),(-676,377)').replace('prism(poly,Z*29)','prism(poly,Z*16)').replace('pt(-820,518,935),pt(-628,21,935),32,26,3,5','pt(-796,524,906),pt(-654,19,906),24,12,2,3').replace('plate(-820,sign*515,893,31,26,29,2)','plate(-796,sign*524,884,21,21,16,2)').replace('plate(-626,0,883,48,146,10,6)','plate(-654.5,0,876,43,146,8,6)')
p.write_text(s)
