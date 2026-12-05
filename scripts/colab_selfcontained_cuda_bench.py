# Self-contained MyGe-WAM Real NVIDIA CUDA GPU Benchmark (runs in 1 Colab cell, zero file upload)
import json, math, statistics, subprocess, time
import torch
import torch.nn as nn
import torch.nn.functional as F

assert torch.cuda.is_available(), "CUDA GPU not attached! Switch Runtime -> Change runtime type -> T4/L4/A100 GPU."
dev = torch.device("cuda")
props = torch.cuda.get_device_properties(0)
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
hw = {
    "gpu": torch.cuda.get_device_name(0),
    "vram_gb": round(props.total_memory / (1024**3), 2),
    "cc": f"{props.major}.{props.minor}",
    "dtype": str(dtype),
    "torch": torch.__version__,
}

# --- GPU-EXP-001: Wan2.2-Scale MoT CUDA Latency & Peak VRAM (B0 vs LV1 vs GeMo-FastInfer vs P07 KV-Prefill) ---
L, H, D, A_DIM, STEPS, ITERS = 12, 12, 128, 512, 10, 5
DIM = H * D  # 1536 (scales cleanly to Wan2.2-5B 3072x30)

class _Blk(nn.Module):
    def __init__(self, d_in, d_attn):
        super().__init__()
        self.n1 = nn.LayerNorm(d_in)
        self.qkv = nn.Linear(d_in, d_attn * 3, bias=False)
        self.proj = nn.Linear(d_attn, d_in, bias=False)
        self.n2 = nn.LayerNorm(d_in)
        self.ffn = nn.Sequential(nn.Linear(d_in, d_in * 4), nn.GELU(), nn.Linear(d_in * 4, d_in))
    def pre(self, x):
        return self.qkv(self.n1(x)).chunk(3, dim=-1)
    def post(self, x, a):
        x = x + self.proj(a)
        return x + self.ffn(self.n2(x))

def _sdpa(q, k, v):
    B, Sq, _ = q.shape
    Sk = k.shape[1]
    qh = q.view(B, Sq, H, D).transpose(1, 2)
    kh = k.view(B, Sk, H, D).transpose(1, 2)
    vh = v.view(B, Sk, H, D).transpose(1, 2)
    return F.scaled_dot_product_attention(qh, kh, vh).transpose(1, 2).reshape(B, Sq, DIM)

torch.manual_seed(0)
v_blks = nn.ModuleList([_Blk(DIM, DIM) for _ in range(L)]).to(dev, dtype).eval()
a_blks = nn.ModuleList([_Blk(A_DIM, DIM) for _ in range(L)]).to(dev, dtype).eval()

@torch.no_grad()
def run_full(xv0, xa0):
    xa_c = xa0
    for _ in range(STEPS):
        xv, xa = xv0, xa_c
        for vb, ab in zip(v_blks, a_blks):
            qv, kv, vv = vb.pre(xv)
            qa, ka, va = ab.pre(xa)
            xv = vb.post(xv, _sdpa(qv, kv, vv))
            xa = ab.post(xa, _sdpa(qa, torch.cat([kv, ka], 1), torch.cat([vv, va], 1)))
        xa_c = xa_c - 0.1 * xa
    return xa_c

@torch.no_grad()
def run_p07_kv(xv0, xa0):
    kc, vc = [], []
    xv = xv0
    for vb in v_blks:
        qv, kv, vv = vb.pre(xv)
        kc.append(kv); vc.append(vv)
        xv = vb.post(xv, _sdpa(qv, kv, vv))
    xa_c = xa0
    for _ in range(STEPS):
        xa = xa_c
        for i, ab in enumerate(a_blks):
            qa, ka, va = ab.pre(xa)
            xa = ab.post(xa, _sdpa(qa, torch.cat([kc[i], ka], 1), torch.cat([vc[i], va], 1)))
        xa_c = xa_c - 0.1 * xa
    return xa_c

def bench(fn):
    out = fn(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(ITERS):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = fn(); torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    m = statistics.fmean(ts)
    return {"mean_ms": round(m, 2), "p50_ms": round(statistics.median(ts), 2), "hz": round(1000.0 / m, 2), "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 1)}, out

xa0 = torch.randn(1, 32, A_DIM, device=dev, dtype=dtype)
r_b0, _ = bench(lambda: run_full(torch.randn(1, 1080, DIM, device=dev, dtype=dtype), xa0))
r_lv1, _ = bench(lambda: run_full(torch.randn(1, 1560, DIM, device=dev, dtype=dtype), xa0))
xg = torch.randn(1, 600, DIM, device=dev, dtype=dtype)
r_gemo, o_full = bench(lambda: run_full(xg, xa0))
r_kv, o_kv = bench(lambda: run_p07_kv(xg, xa0))
exp1 = {
    "B0_9f_10step": r_b0,
    "LV1_9f_aux_10step": r_lv1,
    "GeMo_FastInfer_10step": r_gemo,
    "GeMo_P07_KVPrefill_10step": r_kv,
    "speedup_gemo_vs_b0": round(r_b0["mean_ms"] / r_gemo["mean_ms"], 2),
    "speedup_p07_kv_vs_b0": round(r_b0["mean_ms"] / r_kv["mean_ms"], 2),
    "speedup_p07_kv_vs_gemo": round(r_gemo["mean_ms"] / r_kv["mean_ms"], 2),
    "p07_max_abs_diff": round(float((o_full.float() - o_kv.float()).abs().max().item()), 6),
}

# --- GPU-EXP-002: Flamingo-MoT Exact Zero-Shock vs Softmax Dilution on CUDA ---
torch.manual_seed(7)
qa = torch.randn(1, 4, 32, 64, device=dev)
kv, vv = torch.randn(1, 4, 120, 64, device=dev), torch.randn(1, 4, 120, 64, device=dev)
ka, va = torch.randn(1, 4, 32, 64, device=dev), torch.randn(1, 4, 32, 64, device=dev)
k_aux_bias = torch.randn(1, 4, 480, 64, device=dev) * 0.2
v_aux = torch.randn(1, 4, 480, 64, device=dev)
out_b0 = F.scaled_dot_product_attention(qa, torch.cat([kv, ka], 2), torch.cat([vv, va], 2))
out_diluted = F.scaled_dot_product_attention(qa, torch.cat([kv, k_aux_bias, ka], 2), torch.cat([vv, torch.zeros_like(v_aux), va], 2))
beta = torch.zeros(1, device=dev, requires_grad=True)
out_flam = out_b0 + torch.tanh(beta) * F.scaled_dot_product_attention(qa, k_aux_bias, v_aux)
(out_flam.pow(2).mean()).backward()
exp2 = {
    "zero_token_softmax_dilution_l2": round(float((out_diluted - out_b0).norm().item()), 6),
    "flamingo_mot_step0_delta_l2": round(float((out_flam.detach() - out_b0).norm().item()), 7),
    "flamingo_mot_step0_grad_abs": round(float(beta.grad.abs().item()), 6),
}

# --- GPU-EXP-003: Wan2.2 (22,21,21) 3D Spatial RoPE vs 1D RoPE on CUDA ---
def _r1d(pos, d_half, theta=10000.0):
    inv = 1.0 / (theta ** (torch.arange(d_half, dtype=torch.float64) / d_half))
    ang = torch.outer(pos.double(), inv)
    return torch.polar(torch.ones_like(ang), ang)

def _rope_apply(x, fr, nh):
    B, S, _ = x.shape
    xc = torch.view_as_complex(x.float().double().view(B, S, nh, -1, 2))
    return torch.view_as_real(xc * fr).flatten(2).to(x.dtype)

nh, hd = 2, 128
d_r = nh * hd
vh, vw, gh, gw = 6, 5, 12, 10
sv, sa = vh * vw, gh * gw
# Video 3D freqs (22, 21, 21)
ff = _r1d(torch.zeros(sv), 22)
hh = _r1d(torch.arange(vh).repeat_interleave(vw), 21)
ww = _r1d(torch.arange(vw).repeat(vh), 21)
vf = torch.cat([ff, hh, ww], -1).unsqueeze(1)
# 1D query freqs vs P02 continuous 3D query freqs
qf_1d = _r1d(torch.arange(sa), 64).unsqueeze(1)
r_idx = torch.arange(gh).repeat_interleave(gw)
c_idx = torch.arange(gw).repeat(gh)
qf_3d = torch.cat([
    _r1d(torch.ones(sa), 22),
    _r1d((r_idx + 0.5) * (vh / gh) - 0.5, 21),
    _r1d((c_idx + 0.5) * (vw / gw) - 0.5, 21),
], -1).unsqueeze(1)

def run_rope(qf):
    torch.manual_seed(42)
    fr = torch.cat([vf, qf], 0).to(dev)
    qp, kp, vp = nn.Linear(d_r, d_r, False).to(dev), nn.Linear(d_r, d_r, False).to(dev), nn.Linear(d_r, d_r, False).to(dev)
    hd_lin = nn.Linear(d_r, 32).to(dev)
    with torch.no_grad(): nn.init.eye_(qp.weight); nn.init.eye_(kp.weight)
    bq = nn.Parameter(torch.ones(1, 1, d_r, device=dev) * 0.5)
    opt = torch.optim.AdamW(list(qp.parameters()) + list(kp.parameters()) + list(vp.parameters()) + list(hd_lin.parameters()) + [bq], lr=2e-3)
    torch.manual_seed(999); tp = torch.randn(d_r, 32, device=dev) * (d_r ** -0.5)
    m0 = m59 = c59 = 0.0
    for st in range(60):
        torch.manual_seed(7000 + st)
        vt = torch.randn(8, sv, d_r, device=dev)
        tgt = F.interpolate(vt.transpose(1, 2).reshape(8, d_r, vh, vw), size=(gh, gw), mode="nearest").flatten(2).transpose(1, 2) @ tp
        x = torch.cat([vt + 0.5, bq.expand(8, sa, d_r)], 1)
        q = _rope_apply(qp(x), fr, nh).view(8, sv + sa, nh, hd).transpose(1, 2)
        k = _rope_apply(kp(x), fr, nh).view(8, sv + sa, nh, hd).transpose(1, 2)
        v = vp(x).view(8, sv + sa, nh, hd).transpose(1, 2)
        out = F.scaled_dot_product_attention(q[:, :, sv:], k[:, :, :sv], v[:, :, :sv]).transpose(1, 2).reshape(8, sa, d_r)
        pred = hd_lin(out)
        loss = F.mse_loss(pred, tgt)
        opt.zero_grad(); loss.backward(); opt.step()
        if st == 0: m0 = float(loss.item())
        if st == 59:
            m59 = float(loss.item())
            c59 = float(F.cosine_similarity(pred.detach(), tgt, dim=-1).mean().item())
    return {"mse_step0": round(m0, 4), "mse_step59": round(m59, 4), "cos_step59": round(c59, 4)}

exp3 = {"wan_rope_1d": run_rope(qf_1d), "wan_rope_spatial_3d": run_rope(qf_3d)}

print("=== MYGE_WAM_COLAB_CUDA_RESULTS ===")
print(json.dumps({"hardware": hw, "GPU_EXP_001_mot_cuda": exp1, "GPU_EXP_002_flamingo_cuda": exp2, "GPU_EXP_003_wan_rope_cuda": exp3}, indent=2))
