"""Assemble the self-hosted CPython, PyTorch and simulator WebAssembly worker."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PYJS = {
    "url": "https://registry.npmjs.org/@derthorsten/pyjs/-/pyjs-6.1.0.tgz",
    "sha256": "a59b6d8d8762ffd80c31e317ca52fffe39dd9552a80472b041a44da17f5f801b",
}


def download(record, cache):
    path = cache / record["url"].rsplit("/", 1)[1]
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]:
        return path
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as target:
        tmp = Path(target.name)
    try:
        request = urllib.request.Request(record["url"], headers={"User-Agent": "cuEChem-sim browser build"})
        with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Checksum mismatch for {record['url']}")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def unpack_pyjs(archive, output):
    # Publish the wasm32 build, its embedded Python environment, licenses and ESM loader.
    with tarfile.open(archive) as bundle:
        for member in bundle.getmembers():
            rel = Path(member.name).relative_to("package")
            if not (rel.parts[:2] == ("assets", "wasm32") or rel.parts[:1] == ("dist",)
                    or rel == Path("LICENSE")):
                continue
            if ".." in rel.parts or rel.is_absolute() or not member.isfile():
                continue
            dest = output / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            with bundle.extractfile(member) as inp, dest.open("wb") as out:
                shutil.copyfileobj(inp, out)


def repack_runtime(source, output):
    """Pre-expand conda's bzip2 at build time. Browser archives install at /."""
    package = source.name.removesuffix(".tar.bz2")
    with tempfile.NamedTemporaryFile(dir=output, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        with (
            tarfile.open(source, "r|bz2") as src,
            staged.open("wb") as raw,
            gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0, compresslevel=6) as gz,
            tarfile.open(fileobj=gz, mode="w|") as dest,
        ):
            for member in src:
                path = Path(member.name)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Unexpected archive path: {member.name}")
                if path.parts[:2] == ("info", "licenses"):
                    path = Path("share/licenses", package) / path.relative_to("info/licenses")
                elif path.parts[:1] not in (("lib",), ("share",)):
                    continue
                # The eager prebuilt solver does not run TorchInductor's JIT
                # compiler. Keep its Python modules and the shipped license notices.
                if ("/torch/_inductor/wasm/sysroot/" in member.name or
                        member.name.endswith("/torch/_inductor/wasm/torch_inductor_compiler.so")):
                    continue
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ValueError(f"Unsupported runtime archive entry: {member.name}")
                info = tarfile.TarInfo(path.as_posix())
                info.mode, info.size = member.mode, member.size
                dest.addfile(info, src.extractfile(member))
        digest = hashlib.sha256(staged.read_bytes()).hexdigest()
        filename = f"{package}-{digest[:20]}.tar.gz"
        staged.chmod(0o644)
        staged.replace(output / filename)
        return {"file": filename, "sha256": digest}
    finally:
        staged.unlink(missing_ok=True)


def write_application(engine, output):
    # A content-addressed archive lets browsers cache the application across scans
    # and immediately pick up changed Python sources or a rebuilt native module.
    files = [(p.relative_to(ROOT).as_posix(), p) for p in sorted((ROOT / "cuechem").rglob("*.py"))]
    files.extend([
        ("LICENSE", ROOT / "LICENSE"),
        ("cuechem_browser.py", HERE / "cuechem_browser.py"),
        ("cuEChem_native_cpu.so", engine),
    ])
    with tempfile.NamedTemporaryFile(dir=output, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        with name.open("wb") as raw, gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w") as tar:
                for rel, path in files:
                    data = path.read_bytes()
                    info = tarfile.TarInfo(rel)
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
        checksum = hashlib.sha256(name.read_bytes()).hexdigest()
        filename = f"cuechem-{checksum[:20]}.tar.gz"
        name.chmod(0o644)
        name.replace(output / filename)
        return {"file": filename, "sha256": checksum}
    finally:
        name.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="static simulator/runtime directory")
    parser.add_argument("--cache", type=Path, default=ROOT / "build" / "web-cache")
    parser.add_argument("--engine", type=Path, help="precompiled cuEChem_native_cpu.so")
    args = parser.parse_args()
    cache = args.cache.resolve()
    output = args.output.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    engine = args.engine
    if engine is None:
        engine = cache / "cuEChem_native_cpu.so"
        subprocess.run([sys.executable, str(ROOT / "web/engine/build.py"),
                        "--cache", str(cache / "engine"), "--output", str(engine)], check=True)
    with engine.open("rb") as stream:
        if stream.read(8) != b"\0asm\1\0\0\0":
            raise ValueError(f"{engine} is not a WebAssembly module")

    packages = json.loads((HERE / "packages.lock.json").read_text())["wasm32"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        runtime, *archives = pool.map(lambda item: download(item, cache), [PYJS, *packages])

    # The worker imports this versioned directory, so the loader and all its wasm
    # and stdlib assets always come from the same npm release after an update.
    unpack_pyjs(runtime, output / runtime.stem)
    package_dir = output / "packages"
    package_dir.mkdir(exist_ok=True)
    manifest = {
        "pyjs": runtime.stem, "application": write_application(engine, output),
        "archives": [], "packages": [],
    }
    for path, record in zip(archives, packages, strict=True):
        if path.name.endswith(".tar.bz2"):
            manifest["archives"].append(repack_runtime(path, package_dir))
        else:
            # PyJS handles the site-packages layout of conda's noarch packages.
            shutil.copyfile(path, package_dir / path.name)
            manifest["packages"].append({"file": path.name, "sha256": record["sha256"]})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    shutil.copyfile(HERE / "worker.js", output / "worker.js")


if __name__ == "__main__":
    main()
