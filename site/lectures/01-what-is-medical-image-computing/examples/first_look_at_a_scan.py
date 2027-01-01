"""What is in a medical image file? Open a CT scan, read the size of its voxels, measure a liver and show a slice.
Lecture 1, slide "A first look at a scan, in code".

What it shows
    A scan is an array of numbers with a meaning (Hounsfield units) and voxels with a size in mm. Without the voxel size
    the volume is wrong and the picture is squashed. Without a window the organs all look the same gray.

Run
    python first_look_at_a_scan.py           (CPU, a few seconds; no download: the data lie in data/)

Prints
    1. the file: the size of the array, of a voxel and of the whole block
    2. the gray values: the mean Hounsfield units in air, in the liver and in dense bone
    3. the volume of the liver, with the voxel size and with the mistake of forgetting it

Draws (inline in Colab or Jupyter, saved to results/figures/ when run as a script)
    first_look_at_a_scan_slice.png   the same slice three times: raw, with a window, with a window and the voxel size

Writes
    results/first_look_at_a_scan.json   the numbers on the slide

Setup: nothing is trained, and nothing is random.
Data: part of one CT scan of TotalSegmentator (Wasserthal et al. 2023) with its outlined liver, CC BY 4.0,
https://doi.org/10.5281/zenodo.10047263. The outline was made by a network and corrected by people.

Try it: change the window to -1000 and 200. What do you see now, and what has disappeared?
"""
import json
import sys
from pathlib import Path

import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")  # run as a script: save the figure instead of opening a window
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA = HERE / "data"
FIGURES = HERE / "results" / "figures"

# ---- code from the slide ----
scan = nib.load(DATA / "belly_ct.nii.gz")
hu = scan.get_fdata()               # Hounsfield units
mm = scan.header.get_zooms()        # size of a voxel

file = nib.load(DATA / "belly_liver.nii.gz")
liver = file.get_fdata() > 0        # True inside
ml = liver.sum() * np.prod(mm) / 1000

k = hu.shape[1] // 2                # front to back
plt.imshow(hu[:, k].T, cmap="gray", origin="lower",
           vmin=-160, vmax=240,     # the window
           aspect=mm[2] / mm[0])    # the voxel size
# ---- end of the code from the slide ----
plt.close()


def show(fig, name, description):
    """Shows the figure in a notebook. As a script: saves it, with a description for readers who cannot see it."""
    if "ipykernel" in sys.modules:
        plt.show()
        return
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{Path(__file__).stem}_{name}.png", dpi=150, bbox_inches="tight")
    listed = FIGURES / "figures.json"
    known = json.loads(listed.read_text(encoding="utf-8")) if listed.exists() else {}
    known[f"{Path(__file__).stem}_{name}.png"] = description
    listed.write_text(json.dumps(known, indent=1), encoding="utf-8")
    plt.close(fig)


def three_pictures():
    """One coronal slice: every gray value there is, then a window, then a window and the true proportions."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    for ax, limits, height, title in zip(axes, ((hu.min(), hu.max()), (-160, 240), (-160, 240)), (1, 1, mm[2] / mm[0]),
                                         ("all gray values", "a window: -160 to 240", "and the voxel size")):
        ax.imshow(hu[:, k].T, cmap="gray", origin="lower", vmin=limits[0], vmax=limits[1], aspect=height)
        ax.set_title(title)
        ax.axis("off")
    show(fig, "slice", "The same coronal CT slice of the belly three times. With all gray values the organs look alike. With a window liver, "
         "spleen and fat can be told apart, but the picture is half as high as it should be. With the voxel size the proportions are right.")


print("== 1. The file ==")
print(f"array {hu.shape}, one voxel {tuple(round(float(v), 2) for v in mm)} mm, the block {tuple(round(float(n * v / 10), 1) for n, v in zip(hu.shape, mm))} cm")

print("== 2. The gray values mean something ==")
means = {"air (below -900)": hu[hu < -900].mean(), "liver": hu[liver].mean(), "dense bone (above 400)": hu[hu > 400].mean()}
for name, value in means.items():
    print(f"{name:24s}{value:8.0f} HU       (water is 0, air is -1000)")

print("== 3. How large is the liver? ==")
print(f"{int(liver.sum())} voxels. With the voxel size: {ml:.0f} ml. If one takes a voxel for 1 mm in every direction: {liver.sum() / 1000:.0f} ml")

three_pictures()
(HERE / "results").mkdir(exist_ok=True)
(HERE / "results" / "first_look_at_a_scan.json").write_text(json.dumps(
    {"shape": list(hu.shape), "mm": [round(float(v), 3) for v in mm], "voxels": int(liver.sum()), "ml": round(float(ml), 1),
     "ml if 1 mm": round(float(liver.sum() / 1000), 1), "liver HU": round(float(hu[liver].mean()), 1)}, indent=1), encoding="utf-8")
