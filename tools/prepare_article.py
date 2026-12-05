"""Check literal LaTeX inputs and package the article without research dependencies."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
INPUT = re.compile(r"\\(?:input|include)\s*\{([^{}]+)\}")
GRAPHIC = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\s*\{([^{}]+)\}")


def collect_sources():
    """Follow this article's explicit paths, resolved from the compiler's root."""
    files = {ROOT / "misisarticle.cls", ROOT / "LICENSE"}
    pending = [ROOT / "article.tex"]
    visited = set()
    while pending:
        path = pending.pop()
        if path in visited:
            continue
        if not path.resolve().is_relative_to(ROOT):
            raise ValueError(f"Article input lies outside the repository: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"Missing article input: {path.relative_to(ROOT)}")
        visited.add(path)
        files.add(path)
        text = re.sub(r"(?<!\\)%.*$", "", path.read_text(encoding="utf-8"), flags=re.M)
        for name in INPUT.findall(text):
            child = ROOT / name
            if not child.suffix:
                child = child.with_suffix(".tex")
            pending.append(child)
        for name in GRAPHIC.findall(text):
            graphic = ROOT / name
            choices = [graphic] if graphic.suffix else [graphic.with_suffix(s) for s in (".pdf", ".png", ".jpg", ".jpeg")]
            chosen = next((p for p in choices if p.is_file()), None)
            if chosen is None:
                raise FileNotFoundError(f"Missing article figure: {name}")
            files.add(chosen)
    for path in files:
        if not path.resolve().is_relative_to(ROOT) or not path.is_file():
            raise ValueError(f"Invalid article source: {path}")
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write a self-contained Overleaf ZIP")
    args = parser.parse_args()
    files = collect_sources()
    manifest = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    print(f"Article sources: {len(files)} files; all referenced inputs and figures present")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(args.output, "w", ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, path.relative_to(ROOT).as_posix())
            archive.writestr("SOURCE_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
            archive.writestr("README.txt", "Compile article.tex with XeLaTeX in Overleaf, or tectonic locally.\n"
                              "This ZIP contains the article and all its LaTeX inputs and figures.\n"
                              "The research data and saved models are distributed separately; see the repository README.\n")
        with ZipFile(args.output) as archive:
            if archive.testzip() is not None:
                raise ValueError("Invalid source archive")
            for name, digest in manifest.items():
                if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                    raise ValueError(f"Source archive hash mismatch: {name}")
        print(f"Source archive: {args.output}")


if __name__ == "__main__":
    main()
