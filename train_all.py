"""
train_all.py -- five Gaussian-NLL members per generator (nets.py).
Output: models_w2/<gen>_m<i>.pt ; log: train_all.log
"""
import os, sys, time
import numpy as np
import nets

GENS = sys.argv[1:] or ["D_thin", "D_thick", "T_thin", "T_thick"]
N_MEMBERS, EPOCHS = 5, 12


def log(s):
    print(s); sys.stdout.flush()


if __name__ == "__main__":
    os.makedirs("models_w2", exist_ok=True)
    for g in GENS:
        path = os.path.join("data", g + ".npz")
        while not os.path.exists(path):
            time.sleep(30)
        time.sleep(5)
        fam, thick = g[0], g.endswith("thick")
        d = np.load(path)
        X, Xv = nets.prep(d["X_train"]), nets.prep(d["X_val"])
        Z, Zv = nets.targets(d["Y_train"], fam, thick), nets.targets(d["Y_val"], fam, thick)
        for m in range(N_MEMBERS):
            out = os.path.join("models_w2", "%s_m%d.pt" % (g, m))
            if os.path.exists(out):
                continue
            log("%s member %d" % (g, m))
            ck = out + ".ckpt"
            net, mu0, sd0 = nets.train(X, Z, Xv, Zv, epochs=EPOCHS, seed=100 + m,
                                       log=log, ckpt=ck)
            nets.save(out, net, mu0, sd0)
            if os.path.exists(ck):
                os.remove(ck)
        members = [nets.load(os.path.join("models_w2", "%s_m%d.pt" % (g, m)))
                   for m in range(N_MEMBERS)]
        Xt = nets.prep(d["X_test"]); Zt = nets.targets(d["Y_test"], fam, thick)
        E = nets.ensemble(members, Xt)
        for k, (mu, sg) in E.items():
            z = (mu - Zt) / sg
            log("  %s %-6s rmse %s | cover68 %s" % (
                g, k, " ".join("%.3g" % x for x in np.sqrt(((mu - Zt) ** 2).mean(0))),
                " ".join("%.2f" % x for x in (np.abs(z) < 1).mean(0))))
