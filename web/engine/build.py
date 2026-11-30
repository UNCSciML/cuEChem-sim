"""Build the simulator's existing C++ CPU extension for a wasm32 Python worker."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request


CHANNEL = "https://repo.prefix.dev/emscripten-forge/6x/emscripten-wasm32"
# All three ABI-matched archives are from this channel's repodata.json.
PACKAGES = {
    "libtorch-2.15.0a0-np25py314hb6793ed_1.tar.bz2":
        "b246833a1ad7f46dbe6db5600fa2b30e51a1d80dacef515991f60ff6fc915a00",
    "pytorch-2.15.0a0-np25py314h4184aa2_1.tar.bz2":
        "8776c0311dd0c2754cdbc00283e88947f785b121ccb8acd54c1d95c0f5a0e3c1",
    "libpython-static-3.14.3-h_5161e14_8_cp314.tar.bz2":
        "ad3d9886c74ba26e114ab1a420be6dd75bdb911b3e17a20398c8f08aa065cb81",
}
TORCH_LIB = "lib/python3.14/site-packages/torch/lib"
NATIVE = Path(__file__).resolve().parents[2] / "cuEChem/sim/native"
MODULE = "cuEChem_native_cpu"


def fetch(package, digest, cache):
    path = cache / package
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return path

    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as temporary:
        partial = Path(temporary.name)
        try:
            request = urllib.request.Request(
                f"{CHANNEL}/{package}", headers={"User-Agent": "cuEChem-sim browser build"}
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                shutil.copyfileobj(response, temporary)
            temporary.flush()
            if hashlib.sha256(partial.read_bytes()).hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch for {package}")
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    return path


def install_build_inputs(cache, root):
    for package, digest in PACKAGES.items():
        archive = fetch(package, digest, cache)
        # Extract only C++ and Python headers and link-time shared libraries.
        # Runtime dependencies (including OpenBLAS) are provided by the worker.
        with tarfile.open(archive) as source:
            for member in source:
                if member.isfile() and (
                    member.name.startswith("include/")
                    or member.name in {
                        "lib/libtorch.so", "lib/libtorch_cpu.so", "lib/libc10.so",
                        f"{TORCH_LIB}/libtorch_python.so",
                    }
                ):
                    source.extract(member, root, filter="data")


def build(compiler, cache, output, jobs):
    version = subprocess.check_output([compiler, "--version"], text=True)
    if not re.search(r"\b6\.0\.8\b", version.splitlines()[0]):
        raise SystemExit("The browser runtime requires Emscripten 6.0.8.")
    cache.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cuechem-wasm-build-") as temp:
        work = Path(temp)
        install_build_inputs(cache, work)
        # Match the wasm exception, SIMD and longjmp ABI of emscripten-forge's
        # LibTorch. Every target compiles the same numerical sources as Python.
        flags = ["-O2", "-fPIC", "-fwasm-exceptions", "-msimd128", "-mno-tail-call",
                 "-sSUPPORT_LONGJMP=wasm"]
        includes = [
            work / "include", work / "include/torch/csrc/api/include",
            work / "include/python3.14", NATIVE / "include",
        ]
        sources = sorted((NATIVE / "cpu").glob("*.cpp"))
        if not sources:
            raise FileNotFoundError(f"No native CPU sources under {NATIVE}")

        def compile_source(source):
            target = work / (source.stem + ".o")
            print(f"Compiling {source.name}", flush=True)
            subprocess.run(
                [compiler, *flags, "-std=c++20", f"-DTORCH_EXTENSION_NAME={MODULE}",
                 f"-ffile-prefix-map={work}=wasm-sdk",
                 f"-ffile-prefix-map={NATIVE}=cuEChem/sim/native",
                 *(f"-I{path}" for path in includes), "-c", source, "-o", target],
                check=True,
            )
            return target

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            objects = list(pool.map(compile_source, sources))

        # Importing torch first initializes its Python tensor caster. Record
        # DT_NEEDED entries so CPython's Wasm loader can resolve the dependencies.
        result = work / (MODULE + ".so")
        subprocess.run(
            [compiler, *flags, "-sSIDE_MODULE=2", f"-Wl,--export=PyInit_{MODULE}",
             *objects, f"-L{work / TORCH_LIB}", f"-L{work / 'lib'}",
             "-ltorch_python", "-ltorch_cpu", "-ltorch", "-lc10",
             "-Wl,-rpath,/lib", f"-Wl,-rpath,/{TORCH_LIB}", "-o", result],
            check=True,
        )
        # Stage on the output filesystem for atomic replacement across devices.
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as temporary:
            staged = Path(temporary.name)
            try:
                with result.open("rb") as library:
                    shutil.copyfileobj(library, temporary)
                temporary.flush()
                staged.chmod(0o644)
                staged.replace(output)
            finally:
                staged.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path, help="Verified target package cache")
    parser.add_argument("--output", required=True, type=Path, help="Output module path")
    parser.add_argument("--emxx", default="em++", help="Emscripten 6.0.8 C++ compiler")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    build(args.emxx, args.cache, args.output, args.jobs)


if __name__ == "__main__":
    main()
