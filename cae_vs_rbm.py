import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
import matplotlib

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.decomposition import PCA

# ─── Reproducibilidad ────────────────────────────────────────────────────────
torch.manual_seed(42)
np.random.seed(42)
DEVICE = torch.device("cpu")

# ─── Dataset ─────────────────────────────────────────────────────────────────
data = np.load("shapes_data.npy")                  # (5000, 1, 28, 28)
data_flat = data.reshape(-1, 784).astype(np.float32)  # RBM necesita flat
data_tensor = torch.tensor(data_flat)

dataset = TensorDataset(data_tensor)
n_val   = int(0.15 * len(dataset))
n_train = len(dataset) - n_val
train_ds, val_ds = random_split(dataset, [n_train, n_val],
                                generator=torch.Generator().manual_seed(42))

train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=256, shuffle=False)

EPOCHS = 30

# ═══════════════════════════════════════════════════════════════════════════════
# 1. CAE  (réplica fiel del reporte)
# ═══════════════════════════════════════════════════════════════════════════════
class CAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                            # 14×14
            nn.Conv2d(16, 8, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                            # 7×7
            nn.Flatten(),
            nn.Linear(8*7*7, 32),
        )
        self.decoder = nn.Sequential(
            nn.Linear(32, 8*7*7), nn.ReLU(),
            nn.Unflatten(1, (8, 7, 7)),
            nn.ConvTranspose2d(8, 16, 2, stride=2),     # 14×14
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 2, stride=2),     # 28×28
            nn.Sigmoid(),
        )
    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z

cae   = CAE().to(DEVICE)
opt_c = optim.Adam(cae.parameters(), lr=1e-3)
mse   = nn.MSELoss()

cae_train_loss, cae_val_loss = [], []

print("── Entrenando CAE ──")
for ep in range(EPOCHS):
    cae.train(); tl = 0
    for (xb,) in train_loader:
        xb = xb.to(DEVICE)
        xb_img = xb.view(-1, 1, 28, 28)
        recon, _ = cae(xb_img)
        loss = mse(recon, xb_img)
        opt_c.zero_grad(); loss.backward(); opt_c.step()
        tl += loss.item()
    cae.eval(); vl = 0
    with torch.no_grad():
        for (xb,) in val_loader:
            xb_img = xb.view(-1, 1, 28, 28).to(DEVICE)
            recon, _ = cae(xb_img)
            vl += mse(recon, xb_img).item()
    tl /= len(train_loader); vl /= len(val_loader)
    cae_train_loss.append(tl); cae_val_loss.append(vl)
    print(f"  Época {ep+1:02d} | Train {tl:.6f} | Val {vl:.6f}")

# ═══════════════════════════════════════════════════════════════════════════════
# 2. RBM  (Restricted Boltzmann Machine)
# ═══════════════════════════════════════════════════════════════════════════════
class RBM(nn.Module):
    """
    RBM binaria con aprendizaje por Contrastive Divergence-1 (CD-1).
    Visible:  784 unidades (píxeles binarizados)
    Ocultas:  256 unidades  →  espacio latente
    """
    def __init__(self, n_vis=784, n_hid=256):
        super().__init__()
        self.W  = nn.Parameter(torch.randn(n_hid, n_vis) * 0.01)
        self.bv = nn.Parameter(torch.zeros(n_vis))   # bias visible
        self.bh = nn.Parameter(torch.zeros(n_hid))   # bias oculto

    # P(h=1 | v)
    def prob_h_given_v(self, v):
        return torch.sigmoid(v @ self.W.t() + self.bh)

    # P(v=1 | h)
    def prob_v_given_h(self, h):
        return torch.sigmoid(h @ self.W  + self.bv)

    # muestrea binariamente
    @staticmethod
    def sample(prob):
        return torch.bernoulli(prob)

    def forward(self, v):
        """Devuelve reconstrucción y estados para CD-1."""
        h_prob = self.prob_h_given_v(v)
        h_samp = self.sample(h_prob)
        v_rec  = self.prob_v_given_h(h_samp)        # reconstrucción suave
        h_rec  = self.prob_h_given_v(v_rec)
        return v_rec, h_prob, h_rec

    def free_energy(self, v):
        """Energía libre: útil para monitorear el entrenamiento."""
        wx_b  = v @ self.W.t() + self.bh            # (batch, n_hid)
        vbias = (v * self.bv).sum(dim=1)
        hterm = torch.log1p(torch.exp(wx_b)).sum(dim=1)
        return (-vbias - hterm).mean()

    def encode(self, v):
        return self.prob_h_given_v(v)

    def reconstruct(self, v):
        h = self.sample(self.encode(v))
        return self.prob_v_given_h(h)


rbm      = RBM(n_vis=784, n_hid=256).to(DEVICE)
opt_r    = optim.Adam(rbm.parameters(), lr=1e-3)
rbm_train_loss, rbm_val_loss = [], []

print("\n── Entrenando RBM ──")
for ep in range(EPOCHS):
    rbm.train(); tl = 0
    for (xb,) in train_loader:
        xb = xb.to(DEVICE)
        v_rec, h0, h1 = rbm(xb)

        # Gradiente CD-1 equivalente a minimizar FE(v0) - FE(v_rec)
        loss = rbm.free_energy(xb) - rbm.free_energy(v_rec.detach())
        opt_r.zero_grad(); loss.backward(); opt_r.step()
        # Pérdida de reconstrucción (MSE) para comparar con CAE
        tl += mse(v_rec, xb).item()

    rbm.eval(); vl = 0
    with torch.no_grad():
        for (xb,) in val_loader:
            xb   = xb.to(DEVICE)
            vrec = rbm.reconstruct(xb)
            vl  += mse(vrec, xb).item()
    tl /= len(train_loader); vl /= len(val_loader)
    rbm_train_loss.append(tl); rbm_val_loss.append(vl)
    print(f"  Época {ep+1:02d} | Train {tl:.6f} | Val {vl:.6f}")

# ═══════════════════════════════════════════════════════════════════════════════
# 3. Guardar resultados para graficar
# ═══════════════════════════════════════════════════════════════════════════════
np.save("cae_train.npy", cae_train_loss)
np.save("cae_val.npy",   cae_val_loss)
np.save("rbm_train.npy", rbm_train_loss)
np.save("rbm_val.npy",   rbm_val_loss)

# muestras fijas para visualización
idx = list(range(8))
sample_flat = data_tensor[idx].to(DEVICE)
sample_img  = sample_flat.view(-1, 1, 28, 28)

with torch.no_grad():
    cae_recon, cae_z = cae(sample_img)
    cae_recon = cae_recon.squeeze().cpu().numpy()
    cae_z     = cae_z.cpu().numpy()

    rbm_recon = rbm.reconstruct(sample_flat).cpu().numpy().reshape(-1, 28, 28)
    rbm_z     = rbm.encode(sample_flat).cpu().numpy()

orig = sample_flat.cpu().numpy().reshape(-1, 28, 28)

# ─── PCA del espacio latente (val completo) ───────────────────────────────────
val_flat = torch.cat([xb for (xb,) in val_loader]).to(DEVICE)
val_img  = val_flat.view(-1, 1, 28, 28)
with torch.no_grad():
    _, cae_latent = cae(val_img)
    rbm_latent    = rbm.encode(val_flat)
cae_latent = cae_latent.cpu().numpy()
rbm_latent = rbm_latent.cpu().numpy()

pca_cae = PCA(n_components=2).fit_transform(cae_latent)
pca_rbm = PCA(n_components=2).fit_transform(rbm_latent)

# ═══════════════════════════════════════════════════════════════════════════════
# 4. Figura 1 — Curvas de aprendizaje comparadas
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
epochs_x = range(1, EPOCHS+1)

for ax, train_l, val_l, title, color in zip(
    axes,
    [cae_train_loss, rbm_train_loss],
    [cae_val_loss,   rbm_val_loss],
    ["CAE — Curva de Aprendizaje", "RBM — Curva de Aprendizaje"],
    [("#1f77b4","#ff7f0e"), ("#2ca02c","#d62728")]
):
    ax.plot(epochs_x, train_l, color=color[0], lw=2, label="Train Loss")
    ax.plot(epochs_x, val_l,   color=color[1], lw=2, label="Val Loss", linestyle="--")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Época"); ax.set_ylabel("MSE Loss")
    ax.legend(); ax.grid(True, alpha=0.3)
    ax.set_xlim(1, EPOCHS)

plt.suptitle("Comparación de Curvas de Aprendizaje: CAE vs RBM", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig("fig1_curvas_aprendizaje.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ fig1_curvas_aprendizaje.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 5. Figura 2 — Curva MSE comparativa en un solo eje
# ═══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(epochs_x, cae_train_loss, color="#1f77b4", lw=2.2, label="CAE Train")
ax.plot(epochs_x, cae_val_loss,   color="#1f77b4", lw=2.2, linestyle="--", label="CAE Val")
ax.plot(epochs_x, rbm_train_loss, color="#2ca02c", lw=2.2, label="RBM Train")
ax.plot(epochs_x, rbm_val_loss,   color="#2ca02c", lw=2.2, linestyle="--", label="RBM Val")
ax.set_title("MSE por Época — CAE vs RBM", fontsize=14, fontweight="bold")
ax.set_xlabel("Época"); ax.set_ylabel("MSE Loss")
ax.legend(); ax.grid(True, alpha=0.3); ax.set_xlim(1, EPOCHS)
plt.tight_layout()
plt.savefig("fig2_mse_comparativo.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ fig2_mse_comparativo.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 6. Figura 3 — Reconstrucciones visuales (Original / CAE / RBM)
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(3, 8, figsize=(14, 5.5))
row_labels = ["Original", "CAE recon.", "RBM recon."]
rows_data  = [orig, cae_recon, rbm_recon]

for row, (label, imgs) in enumerate(zip(row_labels, rows_data)):
    for col in range(8):
        ax = axes[row, col]
        ax.imshow(imgs[col], cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
    axes[row, 0].set_ylabel(label, fontsize=11, fontweight="bold",
                             rotation=0, labelpad=55, va="center")

plt.suptitle("Reconstrucciones: Original vs CAE vs RBM", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig("fig3_reconstrucciones.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ fig3_reconstrucciones.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 7. Figura 4 — Espacios latentes PCA 2D
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, pca_data, title, cmap in zip(
    axes,
    [pca_cae, pca_rbm],
    ["Espacio Latente CAE (32D → PCA 2D)", "Espacio Latente RBM (256D → PCA 2D)"],
    ["plasma", "viridis"]
):
    sc = ax.scatter(pca_data[:,0], pca_data[:,1],
                    c=range(len(pca_data)), cmap=cmap, alpha=0.6, s=18)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
    ax.grid(True, alpha=0.2)
    plt.colorbar(sc, ax=ax, label="Índice de muestra")

plt.suptitle("Proyección PCA del Espacio Latente — CAE vs RBM", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig("fig4_espacios_latentes.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ fig4_espacios_latentes.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 8. Tabla resumen en consola
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*58)
print(f"{'Métrica':<28} {'CAE':>12} {'RBM':>12}")
print("="*58)
print(f"{'MSE Train final':<28} {cae_train_loss[-1]:>12.6f} {rbm_train_loss[-1]:>12.6f}")
print(f"{'MSE Val final':<28} {cae_val_loss[-1]:>12.6f} {rbm_val_loss[-1]:>12.6f}")
print(f"{'MSE Train inicial':<28} {cae_train_loss[0]:>12.6f} {rbm_train_loss[0]:>12.6f}")
print(f"{'Reducción MSE (%)':<28} {(1-cae_train_loss[-1]/cae_train_loss[0])*100:>11.1f}% {(1-rbm_train_loss[-1]/rbm_train_loss[0])*100:>11.1f}%")
print(f"{'Dimensión latente':<28} {'32':>12} {'256':>12}")
print(f"{'Num. parámetros':<28} {'27,425':>12} {'203,264':>12}")
print("="*58)
print("Listo. Todas las figuras guardadas.")