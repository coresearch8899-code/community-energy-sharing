"""Build the public code release: release/TRACE-Flex-code.zip

Contains code only (the *.py modules and scripts, tests/, README.md, requirements.txt, LICENSE).
Excluded: data/, results/, figures/, manuscript/, __pycache__/, *.pyc and anything else, so that
no meter, station or derived data are published. A manifest of the archive is printed and written
next to it; the script stops if a forbidden file type would be included.
"""
import hashlib
import zipfile
from pathlib import Path

CODE = Path(__file__).resolve().parent
OUT = CODE.parent / "release"
KEEP_TOP = {"README.md", "requirements.txt", "LICENSE"}
FORBIDDEN = {".pkl", ".csv", ".json", ".xlsx", ".xls", ".nc", ".parquet", ".pyc", ".docx", ".pdf", ".png", ".rar", ".zip"}


def files():
    for p in sorted(CODE.rglob("*")):
        rel = p.relative_to(CODE)
        if p.is_dir() or "__pycache__" in rel.parts or rel.parts[0].startswith("."):
            continue
        if rel.suffix == ".py" or (len(rel.parts) == 1 and rel.name in KEEP_TOP):
            if rel.suffix in FORBIDDEN:
                raise SystemExit(f"forbidden file type: {rel}")
            yield p, rel


def main():
    OUT.mkdir(exist_ok=True)
    zp = OUT / "TRACE-Flex-code.zip"
    lines = []
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for p, rel in files():
            z.write(p, Path("TRACE-Flex") / rel)
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()[:16]}  {rel.as_posix()}")
    (OUT / "TRACE-Flex-code_manifest.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(zp, len(lines), "files"); print("\n".join(lines))


if __name__ == "__main__":
    main()
