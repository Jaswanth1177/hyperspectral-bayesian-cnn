from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Tanishq165/HSI_Datasets",
    repo_type="dataset",
    allow_patterns=["Salinas/*", "*avia*/*", "Botswana/*"],
    local_dir="data",
)

from pathlib import Path
from scipy.io import whosmat

for f in sorted(Path("data").rglob("*.mat")):
    try:
        print(f, [(name, shape) for name, shape, _ in whosmat(f)])
    except NotImplementedError:
        print(f, "newer MAT format, we'll read it with h5py")