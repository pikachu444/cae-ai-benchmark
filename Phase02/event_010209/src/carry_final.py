from continue_bracket import inspect,stage
from captured import diagnostic,which
if __name__=='__main__':
 assert which('D01B5')[-1]=='part9'
 if not inspect(9):
  _,cycles=diagnostic()
  if len(cycles)<3:
   stage('D01B5','244','part9','part10',10)
   inspect(10)
   diagnostic()
