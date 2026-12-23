"""Add labels with thin straight lines to the plain render."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

OUT = Path(__file__).parent / "output"
LEFT = [("tube", "Fallopian tube", None), ("intramural", "Intramural fibroid", "inside the muscle wall"),
        ("ovary", "Ovary", None), ("fimbriae", "Fimbriae", "finger-like ends of the tube"),
        ("muscle", "Muscle wall", "myometrium"), ("canal", "Cervical canal", None)]
RIGHT = [("subserosal", "Subserosal fibroid", "bulges outward"), ("cavity", "Uterine cavity", None),
         ("submucosal", "Submucosal fibroid", "pushes into the cavity"),
         ("ovlig", "Ovarian ligament", None), ("broad", "Broad ligament", None),
         ("lining", "Uterine lining", "endometrium"), ("cervix", "Cervix", None), ("vagina", "Vagina", None)]
Y = {"tube": .10, "intramural": .215, "ovary": .335, "fimbriae": .43, "muscle": .555, "canal": .69,
     "subserosal": .10, "cavity": .20, "submucosal": .385, "ovlig": .295, "broad": .495,
     "lining": .59, "cervix": .70, "vagina": .84}

img = Image.open(OUT / "uterus_plain.png").convert("RGB")
pts = json.load(open(OUT / "anchors.json"))
w, h = img.size
pad = round(w * 0.2)
fig = plt.figure(figsize=((w + 2 * pad) / 150, h / 150), dpi=150, facecolor=[v / 255 for v in img.getpixel((4, 4))])
ax = fig.add_axes([0, 0, 1, 1])
ax.axis("off")
ax.imshow(img, extent=(0, w, h, 0))
ax.set_xlim(-pad, w + pad)
ax.set_ylim(h, 0)
f = w / 1600
for side, items in ((-1, LEFT), (1, RIGHT)):
    x = 0.055 * w if side < 0 else 0.945 * w
    for key, name, note in items:
        y, (u, v) = Y[key] * h, pts[key]
        ax.plot([x, u * w], [y, (1 - v) * h], color="white", lw=0.9, solid_capstyle="butt")
        ax.plot(u * w, (1 - v) * h, "o", ms=3, color="white")
        kw = dict(ha="right" if side < 0 else "left", family="DejaVu Sans")
        ax.text(x + side * 10 * f, y, name, size=17.5 * f, color="white", va="center", **kw)
        if note:
            ax.text(x + side * 10 * f, y + 40 * f, note, size=13 * f, color="#a9bcc4", va="center", **kw)
fig.savefig(OUT / "uterus_labelled.png", dpi=150, facecolor=fig.get_facecolor())
