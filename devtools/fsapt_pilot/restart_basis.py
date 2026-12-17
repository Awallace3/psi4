"""Reproduce the label-aware GRAC restart alias from the installed orbital bases."""
import hashlib
from pathlib import Path
import re
import sys


def blocks(path, digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    text = path.read_text()
    assert re.search(r"^\s*spherical\s*$", text, re.I | re.M)
    result = {}
    for section in text.split("****"):
        lines = [s for s in section.splitlines() if s.strip() and not s.lstrip().startswith("!")
                 and s.strip().lower() != "spherical"]
        if lines and re.fullmatch(r"\s*[A-Za-z]{1,2}\s+0\s*", lines[0]):
            result[lines[0].split()[0].capitalize()] = lines[1:]
    return result


def generate(lib):
    plain = blocks(lib/"cc-pvdz.gbs", "9fe1562f050bc7290c98e765a4bf86dcbc1dbe6380a75d49cc835b89fd34a0e8")
    aug = blocks(lib/"aug-cc-pvdz.gbs", "81fa01ed2e3b3cf88ad5ba36887df84ec8a263a0d24c44b57362a878afc3889f")
    assert set("H C N O S F Cl Br".split()) <= plain.keys() & aug.keys()
    lines = ["! anion-aug: cc-pVDZ, with aug-cc-pVDZ on _AN labels", "spherical", "****"]
    for element, data in sorted(plain.items()):
        lines.extend([f"{element} 0", *data, "****"])
        if element in aug:
            lines.extend([f"{element}_AN 0", *aug[element], "****"])
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    text = generate(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("x") as stream:
        stream.write(text)
    print(hashlib.sha256(text.encode()).hexdigest())
