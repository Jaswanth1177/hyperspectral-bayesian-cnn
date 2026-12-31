from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.decomposition import PCA

PATCH, BLOCK, COMPONENTS, SEED = 9, 32, 30, 42
HALF = PATCH // 2

cube = loadmat("data/Salinas/salinas_data.mat")["data"].transpose(1, 2, 0).astype(np.float32)
gt = loadmat("data/Salinas/salinas_gt.mat")["gt"].astype(np.int64)
H, W, B = cube.shape

# 1. give every BLOCK x BLOCK square an id, then assign whole squares to train or test
rows, cols = np.indices(gt.shape)
block = (rows // BLOCK) * (W // BLOCK + 1) + cols // BLOCK

# only keep pixels whose patch stays inside its own square, so train and test never overlap
inside = ((rows % BLOCK >= HALF) & (rows % BLOCK < BLOCK - HALF) &
          (cols % BLOCK >= HALF) & (cols % BLOCK < BLOCK - HALF))
usable = inside & (gt > 0)

rng = np.random.default_rng(SEED)
role = {}  # block id -> "train" or "test"
classes, counts = np.unique(gt[usable], return_counts=True)
for c in classes[np.argsort(counts)]:  # rarest class first
    ids = rng.permutation(np.unique(block[usable & (gt == c)]))
    need = max(1, len(ids) // 2) - sum(role.get(i) == "train" for i in ids)
    for i in ids:
        if i not in role:
            role[i] = "train" if need > 0 else "test"
            need -= 1

train_mask = usable & np.isin(block, [i for i, r in role.items() if r == "train"])
test_mask = usable & ~train_mask

# 2. scale and reduce bands, learning only from training pixels
mean = cube[train_mask].mean(axis=0)
std = cube[train_mask].std(axis=0) + 1e-6
scaled = (cube - mean) / std
pca = PCA(n_components=COMPONENTS, whiten=True, random_state=SEED).fit(scaled[train_mask])
reduced = pca.transform(scaled.reshape(-1, B)).reshape(H, W, COMPONENTS).astype(np.float32)
print(f"PCA keeps {pca.explained_variance_ratio_.sum():.1%} of the variance")

# 3. cut a patch around each pixel
padded = np.pad(reduced, ((HALF, HALF), (HALF, HALF), (0, 0)), mode="reflect")


def patches(mask):
    X = np.stack([padded[r:r + PATCH, c:c + PATCH] for r, c in zip(*np.nonzero(mask))])
    return X.transpose(0, 3, 1, 2), gt[mask] - 1  # (N, bands, h, w), labels start at 0


X_train, y_train = patches(train_mask)
X_test, y_test = patches(test_mask)

Path("data/processed").mkdir(parents=True, exist_ok=True)
np.savez_compressed("data/processed/salinas.npz", X_train=X_train, y_train=y_train,
                    X_test=X_test, y_test=y_test)

print("Train:", X_train.shape, "| Test:", X_test.shape)
for c in range(int(gt.max())):
    print(f"class {c + 1:2d}: train {(y_train == c).sum():5d}  test {(y_test == c).sum():5d}")