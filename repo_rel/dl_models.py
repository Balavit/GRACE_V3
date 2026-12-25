"""Modern deep-learning assessors (GRU, Transformer, graph network) trained per decision instant as margin predictors.
Same inputs (window of centre-of-inertia angle, speed deviation and power change of all generators + pre-fault power), same iteration budget
(700 Adam iterations, batch 128, cosine decay) and the same line partitions as the MLP of the paper.  Output: logit of 'unstable'; margin = -logit."""
import json, numpy as np, torch, torch.nn as nn
torch.set_num_threads(1)
NB = 39; GBUS = np.arange(30, 40) - 1                      # generator i is at bus 30+i (IEEE 39-bus numbering)

def adjacency(path="ieee39.json"):
    j = json.load(open(path)); A = np.eye(NB)
    for l in j["Line"]: a, b = l["bus1"] - 1, l["bus2"] - 1; A[a, b] = A[b, a] = 1
    d = A.sum(1); return torch.tensor(A / np.sqrt(d[:, None] * d[None, :]), dtype=torch.float32)

class GRUNet(nn.Module):
    def __init__(self, W, ng, h=64):
        super().__init__(); self.rnn = nn.GRU(ng * 3 + ng, h, batch_first=True); self.head = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
    def forward(self, x, p):                                # x (B,W,ng,3), p (B,ng)
        B, W = x.shape[:2]; z = torch.cat([x.reshape(B, W, -1), p[:, None, :].expand(B, W, -1)], -1)
        o, hN = self.rnn(z); return self.head(hN[-1]).squeeze(-1)

class TransNet(nn.Module):
    def __init__(self, W, ng, d=48):
        super().__init__(); self.inp = nn.Linear(ng * 3 + ng, d); self.pos = nn.Parameter(torch.zeros(1, W, d))
        layer = nn.TransformerEncoderLayer(d, 4, 96, dropout=0.1, batch_first=True); self.enc = nn.TransformerEncoder(layer, 2)
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
    def forward(self, x, p):
        B, W = x.shape[:2]; z = torch.cat([x.reshape(B, W, -1), p[:, None, :].expand(B, W, -1)], -1)
        h = self.enc(self.inp(z) + self.pos); return self.head(h.mean(1)).squeeze(-1)

class GNNNet(nn.Module):
    """Graph convolution network on the 39-bus network graph; the measurements of generator i are the features of bus 30+i."""
    def __init__(self, W, ng, h=48, A=None):
        super().__init__(); self.register_buffer("A", A if A is not None else adjacency())
        self.l1 = nn.Linear(3 * W + 2, h); self.l2 = nn.Linear(h, h); self.l3 = nn.Linear(h, h); self.head = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Linear(h, 1))
    def forward(self, x, p):
        B, W, ng, _ = x.shape; f = torch.zeros(B, NB, 3 * W + 2)
        f[:, GBUS, :3 * W] = x.permute(0, 2, 1, 3).reshape(B, ng, 3 * W); f[:, GBUS, 3 * W] = p; f[:, GBUS, 3 * W + 1] = 1.0
        h = torch.relu(self.A @ self.l1(f)); h = torch.relu(self.A @ self.l2(h)) + h; h = torch.relu(self.A @ self.l3(h)) + h
        g = h[:, GBUS]; return self.head(torch.cat([g.mean(1), g.max(1).values], -1)).squeeze(-1)

ARCH = dict(gru=GRUNet, transformer=TransNet, gnn=GNNNet)

def fit_predict(arch, Xtr, ptr, ytr, Xall, pall, seed, iters=700, batch=128, lr=2e-3):
    """Xtr (n,W,ng,3) float32; returns logits for all cases (N,) and n_params."""
    torch.manual_seed(seed); rs = np.random.RandomState(seed)
    sc = np.sqrt((Xtr.reshape(-1, 3) ** 2).mean(0)) + 1e-6; pm, ps = ptr.mean(0), ptr.std(0) + 1e-6
    nx = lambda X: torch.tensor(X / sc, dtype=torch.float32); npf = lambda P: torch.tensor((P - pm) / ps, dtype=torch.float32)
    Xt, Pt, Yt = nx(Xtr), npf(ptr), torch.tensor(ytr, dtype=torch.float32)
    net = ARCH[arch](Xtr.shape[1], Xtr.shape[2]); opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters); lossf = nn.BCEWithLogitsLoss(); net.train()
    for it in range(iters):
        i = torch.tensor(rs.randint(0, len(Xt), batch)); loss = lossf(net(Xt[i], Pt[i]), Yt[i]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(Xall), 512): out.append(net(nx(Xall[s:s + 512]), npf(pall[s:s + 512])).numpy())
    return np.concatenate(out), sum(p.numel() for p in net.parameters())
