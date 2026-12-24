from fetch import get
import json,pathlib
base='https://help.altair.com/hwsolvers/os/images/solvers/simlab_frequency_response_analysis_'
for key in ['select_face','select_fixed_constraint_faces']:
 result=get((key+'.png',base+key+'.png'))
 pathlib.Path('raw/'+key+'.json').write_text(json.dumps(result))
