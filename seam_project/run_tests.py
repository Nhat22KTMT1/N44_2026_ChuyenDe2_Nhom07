"""Chấm tự động như hệ thống nộp bài.
   python run_tests.py                    # chấm mọi tests/*.in với --algo flow
   python run_tests.py --algo disjoint    # xem greedy sai ở test nào
   python run_tests.py --random 200       # 200 test ngẫu nhiên nhỏ, đối chiếu với vét cạn

Vì đáp án không duy nhất (nhiều bộ seam cùng tổng), bộ chấm KHÔNG so khớp từng ký tự mà:
  (1) so giá trị T với file .out;  (2) kiểm tra các seam in ra có hợp lệ và cộng đúng bằng T.
"""
import sys, glob, os, subprocess, argparse
import numpy as np


def run(inp, algo):
    r = subprocess.run([sys.executable, "solve.py", "--algo", algo], input=inp, capture_output=True, text=True)
    return r.stdout.split("\n"), r.stderr


def validate(inp, out_lines):
    """Trả về (ok, thông_báo)."""
    tok = inp.split()
    H, W, k = int(tok[0]), int(tok[1]), int(tok[2])
    e = np.array([float(v) for v in tok[3:3 + H * W]]).reshape(H, W)
    if out_lines[0].strip() == "NO":
        return True, "NO"
    T = float(out_lines[0])
    seams = [list(map(int, l.split())) for l in out_lines[1:1 + k]]
    if len(seams) != k:
        return False, f"cần {k} seam, chỉ có {len(seams)}"
    used, total = set(), 0.0
    for s in seams:
        if len(s) != H:
            return False, "seam sai độ dài"
        for i, c in enumerate(s):
            if not 1 <= c <= W:
                return False, "cột ngoài phạm vi"
            if i and abs(c - s[i - 1]) > 1:
                return False, "seam không liên thông"
            if (i, c) in used:
                return False, "hai seam chung pixel"
            used.add((i, c)); total += e[i, c - 1]
    if abs(total - T) > 1e-4:
        return False, f"tổng các seam = {total:g} nhưng in T = {T:g}"
    return True, f"T={T:g}"


def run_files(algo):
    files = sorted(glob.glob("tests/*.in"))
    npass = 0
    for f in files:
        inp = open(f).read()
        exp = open(f[:-3] + ".out").read().split("\n")
        got, err = run(inp, algo)
        ok, msg = validate(inp, got)
        same_T = got[0].strip() == exp[0].strip() or (
            got[0].strip() not in ("NO", "") and exp[0].strip() not in ("NO", "")
            and abs(float(got[0]) - float(exp[0])) < 1e-4)
        status = "PASS" if ok and same_T else "FAIL"
        npass += status == "PASS"
        extra = "" if same_T else f"  (T in ra = {got[0].strip() or err.strip()[-60:]}, đáp án = {exp[0].strip()})"
        print(f"{status}  {os.path.basename(f):12s} {msg if ok else 'KHÔNG HỢP LỆ: ' + msg}{extra}")
    print(f"\n{npass}/{len(files)} test đạt  (thuật toán: {algo})")


def run_random(n, algo):
    from seam.bruteforce import brute_force_k
    rng = np.random.default_rng(123)
    bad = 0
    for t in range(n):
        H, W = int(rng.integers(3, 6)), int(rng.integers(4, 7))
        k = int(rng.integers(1, min(3, W - 1) + 1))
        e = rng.integers(0, 10, (H, W))
        inp = f"{H} {W} {k}\n" + "\n".join(" ".join(map(str, r)) for r in e) + "\n"
        got, _ = run(inp, algo)
        ok, msg = validate(inp, got)
        ref = brute_force_k(e.astype(float), k)
        same = got[0].strip() != "NO" and abs(float(got[0]) - ref) < 1e-6
        if not (ok and same):
            bad += 1
            if bad <= 3:
                print(f"SAI ở test {t}: ra {got[0]!r}, vét cạn = {ref:g}\n{inp}")
    print(f"{n - bad}/{n} test ngẫu nhiên khớp vét cạn  (thuật toán: {algo})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="flow", choices=["flow", "greedy", "disjoint"])
    ap.add_argument("--random", type=int, default=0)
    a = ap.parse_args()
    run_random(a.random, a.algo) if a.random else run_files(a.algo)
