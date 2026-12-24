from peaks import *
def collect():
 out=[]
 for r in csv.DictReader(open('report/mesh_test.csv')):
  a=get(P('phone')/r['fixed']/'summary.json')
  b=get(P('../reliability_010209/phone')/r['other']/'summary.json')
  for part in ['FRAME','PANEL','PAD']:
   x,y=[np.array(z[part+'_regions'])for z in (a,b)]
   assert x.shape==y.shape and np.allclose(x[:,:2],y[:,:2])
   j=np.argmax(x[:,2])
   out.append(dict(k=r['case'],part=part,compared_to=r['other'],x_mm=x[j,0],y_mm=x[j,1],averages_max_MPa=x[j,2],other_same_center_MPa=y[j,2],at_hot_pct=100*(y[j,2]/x[j,2]-1),mean_vector_change_pct=100*np.linalg.norm(y[:,2]-x[:,2])/np.linalg.norm(x[:,2]),raw_peak_MPa=a[part],raw_other_MPa=b[part],raw_delta_pct=100*(b[part]/a[part]-1)))
 save('stress_mesh',out)
 for part in ['FRAME','PANEL','PAD']:
  print(part,*(max((round(abs(row[k]),3),row['k'])for row in out if row['part']==part)for k in ['mean_vector_change_pct','at_hot_pct','raw_delta_pct']))
if __name__=='__main__':collect()
