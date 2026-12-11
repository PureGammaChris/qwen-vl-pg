"""Check candidate release archives without extracting any members."""

import argparse
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
import tarfile
import zipfile


def verify_members(names):
    for name in names:
        parts = PurePosixPath(name).parts
        if (
            not parts
            or name.startswith("/")
            or ".." in parts
            or any(part in {".git", "__pycache__", ".env"} for part in parts)
            or name.lower().endswith((".safetensors", ".gguf", ".onnx", ".pt", ".pth", ".pyc"))
        ):
            raise ValueError(f"Unexpected release member {name!r}")


def verify_metadata(raw, name, version):
    meta = BytesParser().parsebytes(raw, headersonly=True)
    if meta["Name"] != name or meta["Version"] != version:
        raise ValueError(f"Unexpected distribution name/version {meta['Name']!r} {meta['Version']!r}")


def verify(directory, name, version):
    stem = f"{name.replace('-', '_')}-{version}"
    wheel, = sorted(directory.glob("*.whl"))
    sdist, = sorted(directory.glob("*.tar.gz"))
    if wheel.name != f"{stem}-py3-none-any.whl" or sdist.name != f"{stem}.tar.gz":
        raise ValueError("Unexpected wheel or source distribution filename")
    licenses = ("LICENSE", "NOTICE")
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        verify_members(names)
        if archive.testzip() is not None:
            raise ValueError("Invalid wheel ZIP entries")
        marker = f"{stem}.dist-info"
        verify_metadata(archive.read(f"{marker}/METADATA"), name, version)
        for required in ("WHEEL", "RECORD", *(f"licenses/{name}" for name in licenses)):
            if f"{marker}/{required}" not in names:
                raise ValueError(f"Wheel is missing {required}")
    with tarfile.open(sdist, "r:gz") as archive:
        names = archive.getnames()
        verify_members(names)
        if any(
            not entry.name.startswith(f"{stem}/") and entry.name != stem
            or not (entry.isfile() or entry.isdir())
            for entry in archive
        ):
            raise ValueError("Unexpected source distribution member type or root")
        for required in (*licenses, "pyproject.toml"):
            if f"{stem}/{required}" not in names:
                raise ValueError(f"Source distribution is missing {required}")
        metadata = archive.extractfile(f"{stem}/PKG-INFO")
        if metadata is None:
            raise ValueError("Source distribution has no package metadata")
        verify_metadata(metadata.read(), name, version)
    print(f"Verified {wheel.name} and {sdist.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("name")
    parser.add_argument("version")
    args = parser.parse_args()
    verify(args.directory, args.name, args.version)
