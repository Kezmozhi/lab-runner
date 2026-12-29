"""The auditor's own builders against the lab's builders on invented bars (no market data). Needs LAB_CODE for the comparison; without it only self-checks."""
import os, sys, math, importlib.util
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import own


def invented(seed, T=330, thin=False):
    r = np.random.default_rng(seed)
    c = np.exp(np.cumsum(r.normal(0, 0.07, T))) * r.uniform(0.2, 5)
    o = c * np.exp(r.normal(0, 0.03, T)); h = np.maximum(o, c) * np.exp(np.abs(r.normal(0, 0.06, T))); l = np.minimum(o, c) * np.exp(-np.abs(r.normal(0, 0.04, T)))
    v = np.exp(r.normal(11, 1.5, T)).round(); n = r.integers(1, 500, T).astype(float)
    if thin:
        z = r.random(T) < 0.1; v[z] = 0; n[z] = 0
    dv = v * c * r.uniform(0.9, 1.1, T)
    return o, h, l, c, v, n, dv


def close(a, b):
    if (a is None or (isinstance(a, float) and math.isnan(a))) and (b is None or (isinstance(b, float) and math.isnan(b))):
        return True
    try:
        return abs(float(a) - float(b)) <= 1e-5 * max(1.0, abs(float(b)))
    except Exception:
        return False


def main():
    lab = os.environ.get("LAB_CODE")
    bad = 0; n = 0
    if lab:
        def load(p, name):
            s = importlib.util.spec_from_file_location(name, os.path.join(lab, p)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
        wf, dt = load("code/lab/a72_w_rows/wfeat.py", "wf"), load("code/lab/a72_inputs/dt.py", "dt")
        for seed in range(12):
            for T in (330, 40, 12, 7):
                o, h, l, c, v, nn, dv = invented(seed, T, thin=seed % 2 == 1)
                P = pd.DataFrame({"sid": "a", "date": pd.bdate_range("2024-01-02", periods=T), "o": o, "h": h, "l": l, "c": c, "v": v, "n": nn, "dv": dv, "raw_c": c})
                F = wf.price_features(P.copy()).iloc[-1]
                R = own.last_row(*map(list, (o, h, l, c, v, nn, dv)))
                for k in own.W40[:32]:
                    n += 1
                    if not close(R[k], float(F[k])):
                        bad += 1; print("W", seed, T, k, R[k], float(F[k]))
                if not close(R["hist_raw"], float(F["hist_raw"])) or not close(R["dv20_own"], float(F["dv20_own"])):
                    bad += 1; print("W extra", seed, T)
                G = dt.t1_features(P[["sid", "date", "o", "h", "l", "c", "v", "dv"]]).iloc[-1]
                R2 = own.last_row(*map(list, (o, h, l, c, v, nn, dv)), t16=True)
                for k in own.T16:
                    n += 1
                    if not close(R2[k], float(G[k])):
                        bad += 1; print("T", seed, T, k, R2[k], float(G[k]))
    o, h, l, c, v, nn, dv = invented(1, 30)
    R = own.last_row(*map(list, (o, h, l, c, v, nn, dv)))
    assert close(R["ret1"], c[-1] / c[-2] - 1) and close(R["ret5"], c[-1] / c[-6] - 1) and R["hist_raw"] == 30
    print("own builders: %d values compared, %d differ" % (n, bad))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
