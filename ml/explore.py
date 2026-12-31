import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

cube = loadmat("data/Salinas/salinas_data.mat")["data"].transpose(1, 2, 0).astype(np.float32)
gt = loadmat("data/Salinas/salinas_gt.mat")["gt"]

print("Cube:", cube.shape, "| Labels:", gt.shape)
classes, counts = np.unique(gt[gt > 0], return_counts=True)
for c, n in zip(classes, counts):
    print(f"class {c}: {n} pixels")

# a false-colour picture from three bands
rgb = cube[:, :, [50, 27, 17]]
rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min())

fig, ax = plt.subplots(1, 2, figsize=(8, 8))
ax[0].imshow(rgb)
ax[0].set_title("Salinas (false colour)")
ax[1].imshow(gt, cmap="nipy_spectral")
ax[1].set_title("Ground truth")
plt.show()