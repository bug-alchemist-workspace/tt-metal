#!/usr/bin/env python3
"""Scratch, not for merge. shiftchk.py <out> <arms...>: for each shift arm X_s<k>, the median FUNC-symbol address delta (_start excluded) of every trisc kernel ELF in cache_X_s<k>
must be k against the same kernel in cache_X (paired by kernels/<name>/*/<proc>; firmware excluded). Prints CIFL SHIFT lines."""
import glob, os, re, struct, sys
def km(p):  # {name: value} of FUNC symbols except _start
    b = open(p, "rb").read()
    if b[:4] != b"\x7fELF" or b[4] != 1: return None
    shoff, = struct.unpack_from("<I", b, 0x20); es, nsec = struct.unpack_from("<HH", b, 0x2E)
    sh = [struct.unpack_from("<IIIIIIIIII", b, shoff + i * es) for i in range(nsec)]; r = {}
    for s in sh:
        if s[1] == 2:  # SYMTAB
            st = sh[s[6]]
            for i in range(0, s[5], 16):
                nm, val, _, info = struct.unpack_from("<IIIB", b, s[4] + i)
                if info & 0xf != 2: continue
                name = b[st[4] + nm:b.index(b"\0", st[4] + nm)]
                if name and name != b"_start": r[name] = val
    return r
def load(c):
    d = {}
    for p in glob.glob(f"{c}/*/kernels/*/*/trisc*/*.elf"):
        if p.endswith(".xip.elf"): continue
        q = os.path.relpath(p, c).split("/"); d.setdefault((q[2], q[4]), []).append(km(p))
    return d
o, arms = sys.argv[1], sys.argv[2:]; bad = 0
for a in arms:
    m = re.match(r"(.+)_s(\d+)$", a)
    if not m: continue
    base, k = m.group(1), int(m.group(2)); B, X = load(f"{o}/cache_{base}"), load(f"{o}/cache_{a}"); n = ok = 0
    for key in set(B) & set(X):
        if len(B[key]) != 1 or len(X[key]) != 1 or not B[key][0] or not X[key][0]: continue
        ds = [X[key][0][s] - B[key][0][s] for s in set(B[key][0]) & set(X[key][0])]
        if not ds: continue
        n += 1; ok += (sorted(ds)[len(ds) // 2] == k)
    print(f"CIFL SHIFT {a} vs {base} kernels {n} median_func_delta_ok {ok}"); bad |= (n == 0 or ok != n)
print(f"CIFL SHIFT {'ok' if not bad else 'FAIL'}")
