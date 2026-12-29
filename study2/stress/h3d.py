"""Read OpenCourant H3D results through the reader library shipped with the solver."""

import ctypes as C
import os
from pathlib import Path

import numpy as np

PTR, UINT, INT, STR, FLOAT, BOOL, DOUBLE = (
    C.c_void_p,
    C.c_uint32,
    C.c_int,
    C.c_char_p,
    C.c_float,
    C.c_bool,
    C.c_double,
)
# Slots of the callback table and the arguments after the file handle.
MODEL = 4, [STR, UINT, INT, INT, DOUBLE]
SUBCASE = 53, [STR, UINT, INT, INT, UINT, PTR, UINT, PTR, PTR, PTR]
SIMULATION = 57, [INT, UINT, STR, FLOAT, INT, INT]
DATATYPE = 59, [STR, UINT, STR, INT, INT, INT, UINT]
DATASET = 61, [INT, UINT, INT, INT, INT, UINT, UINT, UINT, UINT, INT, INT, FLOAT] + [UINT] * 5
VALUES = 63, [UINT, UINT, UINT, C.POINTER(UINT), C.POINTER(C.POINTER(FLOAT))] + [PTR] * 4


class H3D:
    def __init__(self, path):
        root = Path(os.environ["OPENCOURANT"])
        self.lib = C.CDLL(str(root / "extlib/h3d/lib/linux64/libh3dreader.so"))
        self.file = self._invoke("Hyper3DImportOpen", [STR, PTR, PTR], [str(path).encode(), None, None], PTR)
        self.keep = []
        self.table = C.POINTER(PTR)()
        self._invoke(
            "CreateH3DReaderFunctionTable", [PTR, C.POINTER(C.POINTER(PTR))], [self.file, C.byref(self.table)]
        )
        models, subcases, self.steps, self.kinds, self.sets, self.values = [], [], [], {}, [], []
        self._on(MODEL, lambda name, i, *_: models.append(i))
        self._on(SUBCASE, lambda name, i, *_: subcases.append(i))
        self._on(SIMULATION, lambda i, sub, name, t, *_: self.steps.append((i, t)))
        self._on(DATATYPE, lambda name, i, *_: self.kinds.__setitem__(i, name.decode().strip()))
        self._on(DATASET, lambda *a: self.sets.append(a))
        self._on(VALUES, self._store)
        self._invoke("Hyper3DSetReaderFuncTable", [PTR, C.POINTER(PTR)], [self.file, self.table])
        self._call("ReadModels")
        self._call("SetModelToRead", models[0])
        self._call("ReadSubcases")
        self._call("ReadDatatypes")
        self.subcase = subcases[0]
        self._call("ReadSimulations", self.subcase)
        self.times = np.array([t for _, t in self.steps])

    def _invoke(self, name, types, args, result=BOOL):
        function = getattr(self.lib, name)
        function.argtypes, function.restype = types, result
        value = function(*args)
        if not value:
            raise RuntimeError(name)
        return value

    def _call(self, name, *args):
        return self._invoke("Hyper3D" + name, [PTR] + [UINT] * len(args), [self.file, *args])

    def _on(self, slot, function):
        index, types = slot

        def call(_, *args):
            function(*args)
            return True

        callback = C.CFUNCTYPE(BOOL, PTR, *types)(call)
        self.keep.append(callback)
        self.table[index] = C.cast(callback, PTR)

    def _store(self, count, pool, size, ids, data, *_):
        ids = np.ctypeslib.as_array(ids, (count,)).astype(int) if ids else None
        self.values.append(
            (ids, np.stack([np.ctypeslib.as_array(data[i], (count,)).copy() for i in range(size)], 1))
        )

    def frame(self, step):
        """All data sets of one step as (type name, raw descriptor, blocks of (ids, values))."""
        self.sets.clear()
        self._call("ReadDatasets", self.steps[step][0], self.subcase)
        found = []
        for descriptor in list(self.sets):
            self.values.clear()
            self._invoke(
                "Hyper3DReadDatasetData", [PTR, UINT, UINT, UINT, PTR], [self.file, *descriptor[-3:], None]
            )
            found.append((self.kinds[descriptor[8]], descriptor, list(self.values)))
        return found

    def close(self):
        self._call("ImportClose")
