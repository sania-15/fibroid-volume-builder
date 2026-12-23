# Anatomy picture

Code for the labelled uterus in `docs/anatomy.png`. The shapes are invented, with
sizes close to typical adult anatomy. It contains no patient data and has not been
checked by an anatomy expert.

```bash
pip install bpy pyvista pillow     # bpy is Blender as a Python package
python illustrations/uterus.py 20 1000     # quick test: samples, width
python illustrations/uterus.py 64 1700     # final quality, a few minutes
python illustrations/label.py              # adds the labels
```

Each `bpy` release works with one Python version only (5.3 needs Python 3.13), so
use a separate environment if the install fails.
