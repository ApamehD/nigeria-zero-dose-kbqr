"""Flatten the manuscript into one .tex file for submission.

Every \\input{...} and \\tabin{...} is replaced by the file's text, so the journal
gets a single source file plus the figures and jsm.sty.
Usage: python 07_flatten.py OUTDIR
"""
import os, re, sys, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
MS = os.path.join(ROOT, "manuscript")
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "submission")
os.makedirs(out, exist_ok=True)
PAT = re.compile(r"\\(?:input|tabin)\{([^}]+)\}")


def expand(text, depth=0):
    def rep(m):
        name = m.group(1)
        fn = os.path.join(MS, name if name.endswith(".tex") else name + ".tex")
        body = open(fn, encoding="utf-8").read().rstrip("\n")
        return expand(body, depth + 1)
    assert depth < 10
    return PAT.sub(rep, text)


src = open(os.path.join(MS, "manuscript.tex"), encoding="utf-8").read()
# drop the \tabin helper definition: it is no longer needed once tables are inlined
src = re.sub(r"\\makeatletter\n\\newcommand\{\\tabin\}\[1\]\{\\@@input #1 \}\n\\makeatother\n", "", src)
flat = expand(src)
assert "\\input{" not in flat and "\\tabin{" not in flat
open(os.path.join(out, "manuscript.tex"), "w", encoding="utf-8").write(flat)
shutil.copy(os.path.join(ROOT, "template_jsm", "jsm.sty"), out)
for f in sorted(os.listdir(os.path.join(ROOT, "figures"))):
    if f.endswith(".png"):
        shutil.copy(os.path.join(ROOT, "figures", f), out)
print("wrote", out, sorted(os.listdir(out)))
