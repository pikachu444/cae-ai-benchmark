"""Single private runtime attachment for the approved T4 probe. No public flag, edits or version update."""

from context import V, sha, rd, dump, record, now
import subprocess, zipfile

ROOT = V / "out/review8"
DS = "cae-p1-t4-runtime-v8"
REF = "pikachu444/" + DS


def package():
    pack = ROOT / "bundle"
    data = pack / "files"
    data.mkdir(parents=True, exist_ok=False)
    wheels = sorted((ROOT / "offline").glob("*.whl"))
    source = ROOT / "nemo_inputs"
    manifest = rd(source / "prepared.json")
    files = {f.name: sha(f) for f in wheels}
    assert (
        files["nvidia_physicsnemo-2.3.0-py3-none-any.whl"]
        == "1b57e57506d215efeaa36d74300235092432168edcb0824512bbe237f866b914"
    )
    assert set(manifest) == {"E03", "E07", "E10"}
    record(pack, dict(private=True, ref=REF, wheels=files, train_only=manifest))
    blob = data / "nemo8_runtime.bin"
    with zipfile.ZipFile(blob, "x", allowZip64=True) as z:
        for f in wheels:
            z.write(f, "wheels/" + f.name)
        for ex, entry in manifest.items():
            f = source / (ex + "_ref.pt")
            assert sha(f) == entry["sha"]
            z.write(f, f.name)
    dump(pack / "receipt.json", dict(sha256=sha(blob), length=blob.stat().st_size, ref=REF))
    dump(data / "dataset-metadata.json", dict(id=REF, title=DS, licenses=[dict(name="other")]))
    assert {p.name for p in data.iterdir()} == {"dataset-metadata.json", "nemo8_runtime.bin"}
    with (pack / "attempt.json").open("x") as log:
        print(now(), file=log)
    subprocess.run(
        ["kaggle", "datasets", "create", "--path", str(data), "--quiet"], check=True, timeout=1700
    )


if __name__ == "__main__":
    package()
