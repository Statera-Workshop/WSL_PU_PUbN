"""b11.py - Phase 3 B wave 11 (UNSUP seg, UDA pixel-level / universal, PU with biased negatives), check (S).

    python p3/b11.py --model stego
stego, picie (unsupervised semantic segmentation): KITTI-STEP 96 x 320 (data/kstep.npz), frozen ImageNet
  ResNet-18 (input 2x, layer2 + layer3 at 1/8 of the input = 24 x 80 grid, 384-d); a trained 1x1 head, then
  k-means (19) on the head output; metric val mIoU after Hungarian matching of the 19 clusters to the 19 classes.
  Reference: the same k-means directly on the frozen features.
pixelda, cycada, dance: Crop36 -> Crop36-C (uda.py); reference a source-only model of the same network and budget.
pubn: PU as wsl_b.py (positive = most frequent class, half labelled) + biased negatives: labelled crops of 10 fixed
  negative classes; reference the biased PN classifier (unlabelled + biased negatives as negative).
Pass: training loss decreased and metric above the reference.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import DATA, common, finish, loss_decreased, make_run, seed  # noqa: E402

NOTES = {
    "stego": "STEGO (Hamilton et al. 2022): frozen backbone, segmentation head (1x1 conv, 64-d) trained with the "
             "correspondence-distillation loss on feature correlations - self pairs (b 0.2), kNN pairs (b 0.2, "
             "top-7 neighbour frames) and random pairs (b 0.4), weights 1 / 1 / 1; Workshop: ImageNet ResNet-18 "
             "replaces DINO ViT, no CRF",
    "picie": "PiCIE (Cho et al. 2021): head (2-layer 1x1 conv, 64-d) on the frozen features; every 300 steps k-means "
             "(19) on the head output of 20 frames; cross-view loss: photometric jitter view and flipped view "
             "(equivariance by flipping back) each classified by cosine to the other view's centroids (T 0.1)",
    "pixelda": "PixelDA (Bousmalis et al. 2017): generator (residual conv, noise 10 channels) maps source crops to "
               "the target style, discriminator target-vs-generated, task classifier on generated (+ source) "
               "crops; content-similarity L2 0.1; GAN weight 0.1",
    "cycada": "CyCADA (Hoffman et al. 2018) reduced: two generators S->T and T->S with cycle loss (weight 10) and "
              "GAN losses, semantic consistency (classifier on S->T crops keeps the source classifier's label, "
              "weight 1), then the task classifier on translated crops + feature-level DANN (lambda schedule)",
    "dance": "DANCE (Saito et al. 2020): normalised features, cosine classifier (T 0.05), memory bank of target "
             "features, neighbourhood clustering (entropy of the similarity distribution to prototypes and "
             "memory, weight 0.05) + entropy separation (|H - log(K)/2| pushed away beyond margin 0.5, weight 0.5)",
    "pubn": "PUbN (Hsieh et al. 2019): sigma(x) = P(labelled | x) estimated by a PN classifier (P + bN vs U), then "
            "the PUbN risk: pi x positive risk + rho x biased-negative risk + the remaining negative risk "
            "(U with sigma <= eta weighted 1 - sigma, P and bN with sigma > eta weighted (1 - sigma) / sigma), "
            "eta = 0.7 quantile of sigma on U; sigmoid loss",
}
PREFIX = {"stego": "unsb_", "picie": "unsb_", "pixelda": "uab_", "cycada": "uab_", "dance": "uab_", "pubn": "wslb_"}


def logger(run):
    def lg(step, loss, **kw):
        if step % 25 == 0:
            run.log(step, loss=float(loss), **kw)
    return lg


# ================================================================== unsupervised segmentation
class RGBBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.l1, self.l2, self.l3 = r.layer1, r.layer2, r.layer3
        self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, u8):
        x = (u8.permute(0, 3, 1, 2).float() / 255 - self.m) / self.s
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        h2 = self.l2(self.l1(self.stem(x)))
        h3 = F.interpolate(self.l3(h2), size=h2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([h2, h3], 1)                                           # [B, 384, 24, 80]


def kmeans_t(X, k, iters=30, g=None):
    idx = torch.randperm(len(X), generator=g, device="cpu")[:k].to(X.device)
    C = X[idx].clone()
    for _ in range(iters):
        a = torch.cdist(X, C).argmin(1)
        for j in range(k):
            sel = a == j
            if sel.any():
                C[j] = X[sel].mean(0)
    return C


def hungarian_miou(pred, gt, k=19):
    from scipy.optimize import linear_sum_assignment
    conf = torch.zeros(k * k, dtype=torch.long, device=gt.device)
    for i in range(0, len(gt), 64):                                # chunked: no full-size int64 copies
        p, t = pred[i:i + 64].long(), gt[i:i + 64].long()
        v = t != 255
        conf += torch.bincount(p[v] * k + t[v], minlength=k * k)
    conf = conf.view(k, k).cpu().numpy()                           # rows = clusters, cols = classes
    r, c = linear_sum_assignment(-conf)
    ious = []
    for ri, ci in zip(r, c):
        tp = conf[ri, ci]
        union = conf[ri, :].sum() + conf[:, ci].sum() - tp
        if conf[:, ci].sum() > 0:
            ious.append(tp / max(union, 1))
    return float(np.mean(ious))


def run_useg(m, a, run, dev, rng, s):
    z = np.load(DATA / "kstep.npz")
    xtr = torch.from_numpy(z["x_train"]).to(dev)
    xva, yva = torch.from_numpy(z["x_val"]).to(dev), torch.from_numpy(z["y_val"].astype(np.int64)).to(dev)
    bb = RGBBackbone().to(dev)
    g = torch.Generator().manual_seed(s)

    def feats(x):
        return torch.cat([bb(x[i:i + 16]) for i in range(0, len(x), 16)])

    def cluster_eval(fn, C):                                   # batch-wise (12-30: whole-val features ran OOM)
        preds = []
        with torch.no_grad():
            for i in range(0, len(xva), 16):
                fv = fn(bb(xva[i:i + 16]))
                N, D, H, W = fv.shape
                a_ = torch.cdist(F.normalize(fv.permute(0, 2, 3, 1).reshape(-1, D), dim=1), C).argmin(1)
                up = F.interpolate(a_.view(N, 1, H, W).float(), size=yva.shape[-2:], mode="nearest")[:, 0]
                preds.append(up.to(torch.uint8))
        return hungarian_miou(torch.cat(preds), yva)

    def fit_centroids(fn, n_frames=200):
        sub = torch.from_numpy(rng.choice(len(xtr), min(n_frames, len(xtr)), replace=False)).to(dev)
        with torch.no_grad():
            f = torch.cat([fn(bb(xtr[sub[i:i + 16]])) for i in range(0, len(sub), 16)])
        X = F.normalize(f.permute(0, 2, 3, 1).reshape(-1, f.shape[1]), dim=1)
        X = X[torch.from_numpy(rng.choice(len(X), min(60000, len(X)), replace=False)).to(dev)]
        return F.normalize(kmeans_t(X, 19, g=g), dim=1)
    ident = lambda f: f  # noqa: E731
    ref = cluster_eval(ident, fit_centroids(ident))
    lg = logger(run)
    step = 0
    if m == "stego":
        head = nn.Conv2d(384, 64, 1).to(dev)
        opt = torch.optim.Adam(head.parameters(), 5e-4)
        with torch.no_grad():                                                    # kNN frames by pooled features
            pooled = F.normalize(torch.cat([bb(xtr[i:i + 16]).mean((2, 3)) for i in range(0, len(xtr), 16)]), dim=1)
            knn = (pooled @ pooled.T).topk(min(8, len(pooled)), 1).indices[:, 1:]

        def corr(a_, b_):
            a_, b_ = F.normalize(a_.flatten(2), dim=1), F.normalize(b_.flatten(2), dim=1)
            return torch.einsum("bdi,bdj->bij", a_, b_)

        def cd_loss(fa, fb, sa, sb, shift):
            Fc = corr(fa, fb)
            Fc = Fc - Fc.mean((1, 2), keepdim=True)                               # spatial centring
            Sc = corr(sa, sb)
            return -((Fc - shift) * Sc.clamp(min=0)).mean()
        for step in range(a.steps):
            i = torch.from_numpy(rng.choice(len(xtr), 8)).to(dev)
            j = knn[i, torch.from_numpy(rng.integers(0, knn.shape[1], 8)).to(dev)]
            r_ = torch.from_numpy(rng.choice(len(xtr), 8)).to(dev)
            fi, fj, fr = bb(xtr[i]), bb(xtr[j]), bb(xtr[r_])
            # 8 x 8 random crops of the 24 x 80 grids keep the correlation matrices small
            y0, x0 = int(rng.integers(0, 24 - 12 + 1)), int(rng.integers(0, 80 - 24 + 1))
            cr = lambda t: t[:, :, y0:y0 + 12, x0:x0 + 24]  # noqa: E731
            fi, fj, fr = cr(fi), cr(fj), cr(fr)
            si, sj, sr = head(fi), head(fj), head(fr)
            loss = cd_loss(fi, fi, si, si, 0.2) + cd_loss(fi, fj, si, sj, 0.2) + cd_loss(fi, fr, si, sr, 0.4)
            opt.zero_grad()
            loss.backward()
            opt.step()
            lg(step, loss)
            if run.out_of_time():
                break
        fn = lambda f: head(f)  # noqa: E731
    else:                                                                         # picie
        head = nn.Sequential(nn.Conv2d(384, 128, 1), nn.ReLU(), nn.Conv2d(128, 64, 1)).to(dev)
        opt = torch.optim.Adam(head.parameters(), 5e-4)
        C = None
        for step in range(a.steps):
            if step % 300 == 0:
                head.eval()
                C = fit_centroids(lambda f: head(f), 20)
                head.train()
            i = torch.from_numpy(rng.choice(len(xtr), 8)).to(dev)
            x = xtr[i]
            xj = (x.float() * torch.empty(len(x), 1, 1, 3, device=dev).uniform_(0.7, 1.3)
                  + torch.empty(len(x), 1, 1, 1, device=dev).uniform_(-25, 25)).clamp(0, 255).to(torch.uint8)
            z1 = F.normalize(head(bb(xj)), dim=1)
            z2 = F.normalize(head(bb(x.flip(2))), dim=1).flip(3)                 # equivariance: flip back
            l1 = torch.einsum("bdhw,kd->bkhw", z1, C) / 0.1
            l2 = torch.einsum("bdhw,kd->bkhw", z2, C) / 0.1
            loss = F.cross_entropy(l1, l2.argmax(1).detach()) + F.cross_entropy(l2, l1.argmax(1).detach())
            opt.zero_grad()
            loss.backward()
            opt.step()
            lg(step, loss)
            if run.out_of_time():
                break
        fn = lambda f: head(f)  # noqa: E731
    head.eval()
    val = cluster_eval(fn, fit_centroids(fn))
    return val, ref, "val mIoU (19 clusters, Hungarian-matched)", \
        f"; {len(xtr)} train / {len(xva)} val frames; reference = k-means on the frozen features; {step + 1} steps"


# ================================================================== UDA
def run_uda(m, a, run, dev, rng, s):
    from uda import GRL, K, Feat, accuracy, corrupt, sample, train_source
    data, _ = common.load_crops(dev)
    xs, ys = data["train"]
    xt = corrupt(xs)
    xte, yte = corrupt(data["test"][0]), data["test"][1]
    fs, hs = train_source(xs, ys, a.steps, 128, np.random.default_rng(s + 1), dev)
    ref = accuracy(fs, hs, xte, yte)
    lg = logger(run)
    step = 0

    def gen(cin):
        return nn.Sequential(nn.Conv2d(cin, 32, 3, 1, 1), nn.ReLU(),
                             *[m_ for _ in range(3) for m_ in (nn.Conv2d(32, 32, 3, 1, 1), nn.BatchNorm2d(32),
                                                              nn.ReLU())],
                             nn.Conv2d(32, 1, 3, 1, 1), nn.Tanh()).to(dev)

    def disc():
        return nn.Sequential(nn.Conv2d(1, 32, 4, 2, 1), nn.LeakyReLU(0.2), nn.Conv2d(32, 64, 4, 2, 1),
                             nn.BatchNorm2d(64), nn.LeakyReLU(0.2), nn.Conv2d(64, 1, 4, 2, 1)).to(dev)
    bce = F.binary_cross_entropy_with_logits
    if m == "pixelda":
        G, D = gen(11), disc()
        feat, head = Feat().to(dev), nn.Linear(128, K).to(dev)
        og = torch.optim.Adam(list(G.parameters()) + list(feat.parameters()) + list(head.parameters()), 2e-4,
                              betas=(0.5, 0.999))
        od = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
        for step in range(a.steps):
            x, y = sample(xs, 64, rng, ys)
            xtb = sample(xt, 64, rng)
            nz = torch.rand(len(x), 10, 1, 1, device=dev).expand(-1, -1, *x.shape[-2:]) * 2 - 1
            fake = (x + G(torch.cat([x, nz], 1))).clamp(-1, 1)
            dr, df = D(xtb), D(fake.detach())
            dl = bce(dr, torch.ones_like(dr)) + bce(df, torch.zeros_like(df))
            od.zero_grad()
            dl.backward()
            od.step()
            dg = D(fake)
            task = F.cross_entropy(head(feat(fake)), y) + F.cross_entropy(head(feat(x)), y)
            loss = task + 0.1 * bce(dg, torch.ones_like(dg)) + 0.1 * F.mse_loss(fake, x)
            og.zero_grad()
            loss.backward()
            og.step()
            lg(step, task, disc=dl.item())
            if run.out_of_time():
                break
    elif m == "cycada":
        Gst, Gts, Dt, Ds = gen(1), gen(1), disc(), disc()
        tr = lambda Gx, x: (x + Gx(x)).clamp(-1, 1)  # noqa: E731
        og = torch.optim.Adam(list(Gst.parameters()) + list(Gts.parameters()), 2e-4, betas=(0.5, 0.999))
        od = torch.optim.Adam(list(Dt.parameters()) + list(Ds.parameters()), 2e-4, betas=(0.5, 0.999))
        fs.eval()
        hs.eval()
        half = a.steps // 2
        for step in range(half):                                                  # stage 1: translation
            x, y = sample(xs, 64, rng, ys)
            xtb = sample(xt, 64, rng)
            st, ts = tr(Gst, x), tr(Gts, xtb)
            d1, d2, d3, d4 = Dt(xtb), Dt(st.detach()), Ds(x), Ds(ts.detach())
            dl = bce(d1, torch.ones_like(d1)) + bce(d2, torch.zeros_like(d2)) + \
                bce(d3, torch.ones_like(d3)) + bce(d4, torch.zeros_like(d4))
            od.zero_grad()
            dl.backward()
            od.step()
            g1, g2 = Dt(st), Ds(ts)
            cyc = (tr(Gts, st) - x).abs().mean() + (tr(Gst, ts) - xtb).abs().mean()
            with torch.no_grad():
                ps = hs(fs(x)).argmax(1)
                pt = hs(fs(xtb)).argmax(1)
            sem = F.cross_entropy(hs(fs(st)), ps) + F.cross_entropy(hs(fs(ts)), pt)
            loss = bce(g1, torch.ones_like(g1)) + bce(g2, torch.ones_like(g2)) + 10 * cyc + sem
            og.zero_grad()
            loss.backward()
            og.step()
            lg(step, loss, disc=dl.item())
            if run.out_of_time():
                break
        Gst.eval()
        feat, head = Feat().to(dev), nn.Linear(128, K).to(dev)
        dom = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1)).to(dev)
        oc = torch.optim.Adam(list(feat.parameters()) + list(head.parameters()) + list(dom.parameters()), 1e-3)
        for k in range(a.steps - half):                                           # stage 2: task + feature DANN
            step = half + k
            x, y = sample(xs, 64, rng, ys)
            with torch.no_grad():
                st = tr(Gst, x)
            xtb = sample(xt, 64, rng)
            lam = 2 / (1 + np.exp(-10 * k / max(1, a.steps - half))) - 1
            f1, f2 = feat(st), feat(xtb)
            dd = dom(GRL.apply(torch.cat([f1, f2]), lam))
            loss = F.cross_entropy(head(f1), y) + bce(dd, torch.cat([torch.zeros(64, 1), torch.ones(64, 1)]).to(dev))
            oc.zero_grad()
            loss.backward()
            oc.step()
            lg(step, loss)
            if run.out_of_time():
                break
    else:                                                                         # dance
        feat = Feat().to(dev)
        W = nn.Parameter(torch.randn(K, 128, device=dev) * 0.05)
        opt = torch.optim.SGD(list(feat.parameters()) + [W], 0.01, momentum=0.9, weight_decay=5e-4)
        mem = F.normalize(torch.randn(len(xt), 128, device=dev), dim=1)
        for step in range(a.steps):
            x, y = sample(xs, 64, rng, ys)
            it = torch.from_numpy(rng.choice(len(xt), 64, replace=False)).to(dev)
            ft = F.normalize(feat(xt[it]), dim=1)
            Wn = F.normalize(W, dim=1)
            ls = F.cross_entropy(F.normalize(feat(x), dim=1) @ Wn.T / 0.05, y)
            simm = ft @ mem.T
            simm[torch.arange(64, device=dev), it] = -1e4
            sims = torch.cat([simm, ft @ Wn.T], 1) / 0.05
            p = F.softmax(sims, 1)
            nc = -(p * F.log_softmax(sims, 1)).sum(1).mean()
            pt = F.softmax(ft @ Wn.T / 0.05, 1)
            h = -(pt * pt.clamp_min(1e-8).log()).sum(1)
            rho = np.log(K) / 2
            es = -(h - rho).abs()
            es = torch.where((h - rho).abs() > 0.5, es, torch.zeros_like(es)).mean()
            loss = ls + 0.05 * nc + 0.5 * es
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                mem[it] = ft.detach()
            lg(step, ls)
            if run.out_of_time():
                break
        head = nn.Linear(128, K, bias=False).to(dev)
        with torch.no_grad():
            head.weight.copy_(F.normalize(W, dim=1))

        class NormFeat(nn.Module):
            def __init__(self, f):
                super().__init__()
                self.f = f

            def forward(self, x):
                return F.normalize(self.f(x), dim=1)
        feat = NormFeat(feat)
    val = accuracy(feat, head, xte, yte)
    return val, ref, "target test accuracy (Crop36-C)", \
        f"; source {len(xs)} / target {len(xt)} crops; reference = source-only; {step + 1} steps; logged loss = " \
        f"{'classification' if m != 'cycada' else 'translation (stage 1) / task + domain (stage 2)'} loss"


# ================================================================== PUbN
def run_pubn(a, run, dev, rng, s):
    from semisl import ClsNet, weak_img
    data, meta = common.load_crops(dev)
    xtr, ytr = data["train"]
    xte, yte = data["test"]
    fix = np.random.default_rng(777)
    ycpu = ytr.cpu().numpy()
    pos_c = int(np.bincount(ycpu).argmax())
    pidx = np.where(ycpu == pos_c)[0]
    lp = fix.choice(pidx, len(pidx) // 2, replace=False)
    neg_classes = fix.choice(np.setdiff1d(np.arange(36), [pos_c]), 10, replace=False)
    nidx = np.where(np.isin(ycpu, neg_classes))[0]
    lbn = fix.choice(nidx, len(nidx) // 2, replace=False)
    ul = np.setdiff1d(np.arange(len(xtr)), np.concatenate([lp, lbn]))
    xp, xbn, xu = xtr[lp], xtr[lbn], xtr[ul]
    prior = float((ytr[ul] == pos_c).float().mean())
    rho = float(np.isin(ycpu[ul], neg_classes).mean()) * (1 - prior) / max(1e-6, 1 - prior)   # P(bN-type) in U
    yb = (yte == pos_c).long()
    bi = lambda n, k: torch.from_numpy(rng.choice(n, k)).to(dev)  # noqa: E731
    sig = lambda z, t: torch.sigmoid(-t * z)  # noqa: E731

    def scores(net_):
        net_.eval()
        with torch.no_grad():
            z = torch.cat([net_(xte[i:i + 1024])[0][:, 0] for i in range(0, len(xte), 1024)])
        net_.train()
        return z

    def f1_of(pred):
        tp = (pred & (yb == 1)).sum().item()
        return 2 * tp / max(1, pred.sum().item() + (yb == 1).sum().item())
    g = np.random.default_rng(s + 1)
    ref_net = ClsNet(1).to(dev)
    ro = torch.optim.Adam(ref_net.parameters(), 1e-3)
    for _ in range(a.steps):
        zp = ref_net(weak_img(xp[torch.from_numpy(g.choice(len(xp), 32)).to(dev)]))[0][:, 0]
        zn = ref_net(weak_img(torch.cat([xbn[torch.from_numpy(g.choice(len(xbn), 32)).to(dev)],
                                         xu[torch.from_numpy(g.choice(len(xu), 96)).to(dev)]])))[0][:, 0]
        loss = sig(zp, 1).mean() + sig(zn, -1).mean()
        ro.zero_grad()
        loss.backward()
        ro.step()
    ref = f1_of(scores(ref_net) > 0)
    del ref_net
    # sigma(x) = P(labelled | x): P + bN vs U
    snet = ClsNet(1).to(dev)
    so = torch.optim.Adam(snet.parameters(), 1e-3)
    for _ in range(a.steps // 2):
        zl = snet(weak_img(torch.cat([xp[bi(len(xp), 32)], xbn[bi(len(xbn), 32)]])))[0][:, 0]
        zu = snet(weak_img(xu[bi(len(xu), 64)]))[0][:, 0]
        loss = F.binary_cross_entropy_with_logits(torch.cat([zl, zu]), torch.cat([torch.ones_like(zl),
                                                                                  torch.zeros_like(zu)]))
        so.zero_grad()
        loss.backward()
        so.step()
    snet.eval()
    with torch.no_grad():
        sig_u = torch.cat([torch.sigmoid(snet(xu[i:i + 1024])[0][:, 0]) for i in range(0, len(xu), 1024)])
        sig_bn = torch.cat([torch.sigmoid(snet(xbn[i:i + 1024])[0][:, 0]) for i in range(0, len(xbn), 1024)])
        sig_p = torch.cat([torch.sigmoid(snet(xp[i:i + 1024])[0][:, 0]) for i in range(0, len(xp), 1024)])
    eta = float(torch.quantile(sig_u, 0.7))
    net = ClsNet(1).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    lg = logger(run)
    step = 0
    for step in range(a.steps):
        ip, ib, iu = bi(len(xp), 32), bi(len(xbn), 32), bi(len(xu), 128)
        zp = net(weak_img(xp[ip]))[0][:, 0]
        zb = net(weak_img(xbn[ib]))[0][:, 0]
        zu = net(weak_img(xu[iu]))[0][:, 0]
        su, sb, sp = sig_u[iu], sig_bn[ib], sig_p[ip]
        wu = (su <= eta).float() * (1 - su)                                  # unlabelled, low sigma
        wp = (sp > eta).float() * (1 - sp) / sp.clamp_min(1e-3)               # high-sigma part via P and bN
        wb = (sb > eta).float() * (1 - sb) / sb.clamp_min(1e-3)
        r_p = prior * sig(zp, 1).mean()
        r_bn = rho * sig(zb, -1).mean()
        r_un = (sig(zu, -1) * wu).mean() + prior * (sig(zp, -1) * wp).mean() + rho * (sig(zb, -1) * wb).mean()
        loss = r_p + r_bn + torch.clamp(r_un, min=0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        lg(step, loss)
        if run.out_of_time():
            break
    val = f1_of(scores(net) > 0)
    return val, ref, "test F1 (positive class)", \
        f"; positive class {meta['classes'][pos_c]}, prior {prior:.3f}, rho {rho:.3f}, eta {eta:.3f}, " \
        f"biased negatives from 10 classes ({len(xbn)} labelled), {step + 1} steps"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--max-min", type=float, default=120)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    torch.manual_seed(s)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = a.model
    run = make_run(PREFIX[m] + m, "B11", "S-train", a.max_min)
    try:
        if m in ("stego", "picie"):
            val, ref, metric, extra = run_useg(m, a, run, dev, rng, s)
        elif m == "pubn":
            val, ref, metric, extra = run_pubn(a, run, dev, rng, s)
        else:
            val, ref, metric, extra = run_uda(m, a, run, dev, rng, s)
    except (OSError, FileNotFoundError) as e:
        return finish(run, "blocked", f"{type(e).__name__}: {e}"[:200], notes=NOTES[m])
    conv = loss_decreased(run)
    ok = conv and val > ref
    reason = "converged, above the reference" if ok else ("no loss decrease" if not conv else
                                                         "not above the reference")
    finish(run, "pass" if ok else "fail", reason, metric, val, ref, NOTES[m] + extra)


if __name__ == "__main__":
    main()
