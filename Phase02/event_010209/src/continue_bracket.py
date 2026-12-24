from coast import *
def inspect(i):
 a=np.load('part%d/D01B5/hist.npy'%i)
 c=a[abs(a[:,3])*65>1.e-6,0]
 quiet=a[-1,0]-(c[-1]if len(c)else a[0,0])
 print(time.ctime(),'part',i,a[-1,:4], 'quiet',quiet,'peak/endKE',a[:,8].max(),a[-1,8],'Δdz',np.ptp(a[:,1]),'Δv',np.ptp(a[:,2]),'F',65*a[:,3].min(),65*a[:,3].max(),flush=True)
 return a[-1,2]>0 and quiet>=1
if __name__=='__main__':
 while not (here/'logs/impact').read_text().count('RELEASE D02B5 '):time.sleep(3)
 for i in range(7,10):
  if (here/('part%d'%i)/'D01B5/hist.npy').exists():
   if inspect(i):break
   continue
  print('continuing',i,time.ctime(),flush=True)
  stage('D01B5',str(100+36*(i-6)),'part%d'%(i-1),'part%d'%i,i)
  if inspect(i):
   print('FREE',i,flush=True);break

