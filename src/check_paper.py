"""Consistency checks for the LaTeX paper: citations vs. bib, number macros, included tables/figures."""
import os
import pathlib
import re

P = pathlib.Path(__file__).resolve().parents[1] / "paper"
tex = (P / "main.tex").read_text(encoding="utf-8")
bib = (P / "refs.bib").read_text(encoding="utf-8")
cites = {k.strip() for g in re.findall(r"\\cite[pt]?\{([^}]*)\}", tex) for k in g.split(",")}
keys = set(re.findall(r"@\w+\{([^,]+),", bib))
print("missing bib keys:", sorted(cites - keys) or "none")
print("uncited bib keys:", len(keys - cites))
macros = set(re.findall(r"\\newcommand\{\\(\w+)\}", (P / "numbers.tex").read_text()))
used = set(re.findall(r"\\([a-zA-Z]+)", tex))
prefixes = ("sonnet", "opus", "games", "mc", "pilot", "ROne", "RThree", "RFour", "digits", "defense", "maxFP")
print("undefined number macros:", sorted(u for u in used if u.startswith(prefixes) and u not in macros) or "none")
for f in re.findall(r"\\input\{([^}]*)\}", tex) + re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]*)\}", tex):
    print(f, "OK" if (P / f).exists() or (P / (f + ".tex")).exists() else "MISSING")
