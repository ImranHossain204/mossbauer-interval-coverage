import numpy as np, sys
from calib_conditional import load as cload, kappas, bin_of
for ab in ("thin","thick"):
    ec, sc, tc = cload("results/T_calib_%s__%s__fold.npz" % (ab, ab))
    e, s_, t_ = cload("results/T_%s__%s__fold.npz" % (ab, ab))
    K = kappas(ec, sc, tc)
    for byname, bvec in (("true", bin_of(t_[:,8])), ("est", bin_of(e[:,8]))):
        be = bin_of(e[:,8])
        print(ab, "by", byname, "n_test", len(e))
        for k in range(4):
            m = bvec==k; n=m.sum(); row=[f"bin{k} n={n}"]
            for j,nm in ((5,"B2"),(8,"f2")):
                kb,kg = K[(0.95,j)]
                for mode,fac in (("none",np.ones(len(e))),("glob",np.full(len(e),kg)),("bin",kb[be])):
                    cov = (np.abs(e[:,j]-t_[:,j]) <= fac*1.96*s_[:,j])[m]
                    p=cov.mean(); row.append(f"{nm}-{mode} {p:.2f}±{np.sqrt(p*(1-p)/n):.2f}")
                wg=np.median(2*kg*1.96*s_[m,j]); wb=np.median(2*kb[be[m]]*1.96*s_[m,j]); w0=np.median(2*1.96*s_[m,j])
                row.append(f"{nm}-w {w0:.2f}/{wg:.2f}/{wb:.2f}")
            print("  "," | ".join(row))
        print("kappa95 B2 bins", np.round(K[(0.95,5)][0],2), "glob", round(K[(0.95,5)][1],2), " f2 bins", np.round(K[(0.95,8)][0],2), "glob", round(K[(0.95,8)][1],2))
