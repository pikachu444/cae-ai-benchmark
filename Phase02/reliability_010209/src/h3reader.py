import ctypes as C,numpy as np,hashlib
P0=C.c_void_p;U=C.c_uint32;I=C.c_int;S=C.c_char_p;F=C.c_float;B=C.c_bool;D=C.c_double
dll=oc/'extlib/h3d/lib/win64/h3dreader.dll'
assert hashlib.sha256(dll.read_bytes()).hexdigest()=='b3de1e636d2c290a8c2e95f50a6dff7036af03cb8dfae62522f986d994e01836'
os.add_dll_directory(str(dll.parent.resolve()))
lib=C.CDLL(str(dll))
def invoke(name,args,params,rt=B):
 f=getattr(lib,name);f.argtypes=args;f.restype=rt
 ret=f(*params)
 if not ret:raise RuntimeError(name)
 return ret
def api(name,*argv):
 return invoke('Hyper3D'+name,[P0]+[U]*len(argv),[f,*argv])
CB=[]
def cb(i,types):
 def start(fn):
  def call(*args):fn(*args[1:]);return True
  fun=C.CFUNCTYPE(B,P0,*types)(call);CB.append(fun)
  table[i]=C.cast(fun,P0)
 return start
def start(k,folder='cycle'):
 global f,table,kinds,sc,ds,models,sims,CB,times
 sc=[];ds=[];models=[];sims=[];kinds={};CB=[];times=[]
 path,=(root.parent/'reliability_010209'/folder/k).glob('*.h3d')
 f=invoke('Hyper3DImportOpen',[S,P0,P0],[str(path).encode(),None,None],P0)
 table=C.POINTER(P0)()
 invoke('CreateH3DReaderFunctionTable',[P0,C.POINTER(C.POINTER(P0))],[f,C.byref(table)])
 @cb(4,[S,U,I,I,D])
 def onmod(name,idx,*a):models.append(idx)
 @cb(53,[S,U,I,I,U,P0,U,P0,P0,P0])
 def onsub(name,idx,*a):sc.append(idx)
 @cb(57,[I,U,S,F,I,I])
 def onsim(idx,sub,name,t,*a):sims.append(idx);times.append(t)
 @cb(59,[S,U,S,I,I,I,U])
 def ont(name,i,descr,*a):kinds[i]=name.decode()
 @cb(61,[I,U,I,I,I,U,U,U,U,I,I,F,U,U,U,U,U])
 def onds(*a):ds.append(a)
 invoke('Hyper3DSetReaderFuncTable',[P0,C.POINTER(P0)],[f,table])
 api('ReadModels');api('SetModelToRead',models[0]);api('ReadSubcases');api('ReadDatatypes');api('ReadSimulations',sc[0])
def callback():
 global arrays
 arrays=[]
 @cb(63,[U,U,U,C.POINTER(U),C.POINTER(C.POINTER(F)),P0,P0,P0,P0])
 def ondata(n,pool,dim,ids,data,*a):
  assert dim<=12
  nums=np.ctypeslib.as_array(ids,(n,)).copy() if ids else None
  t=np.stack([np.ctypeslib.as_array(data[i],(n,)) for i in range(dim)],axis=1)
  arrays.append((nums,t))

