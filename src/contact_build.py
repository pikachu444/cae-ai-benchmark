"""Lock the installed, corrected C-HiDeNN source against the original design definitions."""

import ctypes as ct
import subprocess
from context import V, record, rd, sha, dump, now
from hidennbench.solvers.contact import SRC, compile_contact, probes, check_contact
from model_deps import revisions

DEST = V / "out/review6/contact"
ORIGINAL = V / "conf/unseen.json"


def solver_files():
    return [
        SRC / "impact_assembly.cpp",
        SRC / "impact_shell.cpp",
        SRC.parent / "common_impact.py",
        SRC.parent / "common_assembly.py",
        SRC.parent / "impact_data.py",
        SRC.parent / "shell_patch.py",
        V / "src/unseen_eval.py",
    ]


def main():
    old = rd(ORIGINAL)
    settings = old["settings"]
    flags = settings["compiler"]
    version = subprocess.check_output([flags[0], "--version"], text=True).splitlines()[
        0
    ]
    if version != settings["compiler_version"]:
        raise ValueError("compiler changed")
    source = SRC / "impact_assembly.cpp"
    if sha(SRC / "impact_shell.cpp") != settings["solver_src"]["impact_shell.cpp"]:
        raise ValueError("shell integration changed")
    settings["solver_src"] = {path.name: sha(path) for path in solver_files()}
    config = dict(
        original=sha(ORIGINAL),
        compiler=version,
        settings=settings,
        probe=sha(SRC / "probe.cpp"),
        dependencies=revisions(),
    )
    record(DEST, config)
    binary = DEST / "after_probe.so"
    compile_contact(source, binary, flags, True)
    after = probes(binary)
    check_contact(after)
    library = DEST / "v6.so"
    compile_contact(source, library, flags)
    getattr(ct.CDLL(str(library)), "assembly")
    dump(DEST / "synthetic.json", {"after": after})
    dump(
        DEST / "lock.json",
        dict(
            locked=now(),
            original=sha(ORIGINAL),
            lib=sha(library),
            settings=settings,
            designs=old["designs"],
            run=sha(DEST / "run.json"),
            probes=sha(DEST / "synthetic.json"),
        ),
    )
    print("verified", sha(library), after)


if __name__ == "__main__":
    main()
