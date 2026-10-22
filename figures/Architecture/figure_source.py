"""Build the recorded frozen-CNN and spatial-correction architecture diagram.

Run from any folder with: python figure_source.py
Requires cairosvg and Pillow. Does not load models or alter experiments.
"""
from pathlib import Path
from html import escape
import io
import cairosvg
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT_SVG = HERE / "model_architecture.svg"
OUT_PDF = HERE / "model_architecture.pdf"
OUT_PNG = HERE / "model_architecture.png"
WIDTH, HEIGHT = 2240, 1120
parts = []

def add(s):
    parts.append(s)

def t(x, y, text, size=21, weight=400, color="#182f47", anchor="middle"):
    add(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, Arial, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(text)}</text>')

def rect(x, y, w, h, fill, stroke, radius=17, sw=2):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

def line(points, color="#506a83", sw=3, arrow=True):
    s=" ".join(f"{x},{y}" for x,y in points)
    suffix=' marker-end="url(#arrow)"' if arrow else ""
    add(f'<polyline points="{s}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"{suffix}/>')

def box(x,y,w,h,fill,stroke,heading,sub,meta=None,heading_size=21):
    rect(x,y,w,h,fill,stroke)
    cx=x+w/2
    if meta is None:
        t(cx,y+42,heading,heading_size,700)
        t(cx,y+76,sub,16,400,"#445f74")
    else:
        t(cx,y+34,heading,20,700)
        t(cx,y+65,sub,15,400,"#425c72")
        t(cx,y+89,meta,15,400,"#425c72")

add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">')
add('<title id="title">Frozen CNN and gated spatial correction architecture</title>')
add('<desc id="desc">One image enters frozen CNN blocks one through three and splits into the original frozen classifier above and a trainable token and spatial readout branch below. Both meet in a gated logit fusion. H1 retains the attention update and A1 suppresses the attention update during training.</desc>')
add('<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="7" refY="5" orient="auto" markerUnits="strokeWidth"><path d="M 0 1 L 8 5 L 0 9 Z" fill="#506a83"/></marker></defs>')
add(f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>')
t(70,71,"Frozen CNN with a gated spatial correction branch",43,700,"#18324b", "start")
t(70,115,"Architecture used for the matched H1 attention and A1 attention-disabled experiments",23,400,"#597084","start")
line([(70,137),(2170,137)],"#d3dfe7",2,False)

# Group surfaces provide visual hierarchy without intersecting connectors.
rect(995,166,665,235,"#f5f8fc","#e1eaf2",22,1.4)
t(1028,203,"FROZEN CLASSIFICATION PATH",17,700,"#4a6381","start")
rect(995,638,1030,235,"#f4fbf8","#d9ebe4",22,1.4)
t(1028,676,"TRAINABLE SPATIAL CORRECTION PATH",17,700,"#2b7668","start")

# Draw all connections first, behind labeled model boxes.
line([(285,508),(350,508)])
line([(610,508),(685,508)])
line([(805,455),(805,288),(1050,288)])
line([(1300,288),(1365,288)])
line([(1615,288),(1840,288),(1840,450)])
line([(805,560),(805,765),(1050,765)])
line([(1305,765),(1365,765)])
line([(1655,765),(1715,765)])
line([(1850,710),(1850,575)])
line([(1980,512),(2040,512)])

# Inputs and frozen CNN trunk.
box(70,455,215,105,"#f7fafd","#9eb5c7","Input image","64 × 64 grayscale")
box(350,455,260,105,"#eaf2f9","#8baac4","Frozen CNN blocks 1–3","Conv / BN / ReLU / pool",heading_size=18)
box(685,455,245,105,"#eaf2f9","#8baac4","Spatial feature map","8 × 8 × 128")

# Upper path preserves the original CNN classifier.
box(1050,234,250,108,"#eaf2f9","#8baac4","Frozen CNN block 4","4 × 4 × 128")
box(1365,234,250,108,"#eaf2f9","#8baac4","Original classifier","Flatten / Dense 256 / logits")

# The lower path includes a trainable attention module and spatial readout.
box(1050,708,255,114,"#e4f5ee","#80b6a5","Spatial tokens","64 tokens × 64 values","Learned positions")
box(1365,708,290,114,"#e4f5ee","#80b6a5","Attention and FFN","H1: 4-head attention ON","A1: attention update OFF")
box(1715,708,270,114,"#e4f5ee","#80b6a5","Spatial readout","2 × 2 pool / Dense 64","3 correction logits")

# Fusion and predictions.
box(1705,449,275,126,"#fff2de","#dcb773","Gated logit fusion","CNN logits + gate × delta","Gate initially 0.1")
box(2040,467,160,94,"#eee9fa","#b3a4d8","Softmax","3 image labels")

# Footer uses separate bands with generous visual gutters.
line([(70,900),(2170,900)],"#d3dfe7",2,False)
t(75,945,"H1",19,700,"#257968","start")
t(128,945,"Adds the learned attention update",19,400,"#3a5266","start")
t(810,945,"A1",19,700,"#257968","start")
t(860,945,"Trains with the attention update set to zero",19,400,"#3a5266","start")
t(75,990,"Both branches share the same CNN checkpoint, original folds, training settings and starting branch weights.",19,400,"#3a5266","start")
t(75,1030,"Reported result: the attention-disabled A1 performed better than H1 across all five seed means.",19,400,"#3a5266","start")
t(75,1072,"Architecture source: src/cnn_reference.py, src/hybrid.py and protocol.json",15,400,"#60768a","start")
add('</svg>')
svg="\n".join(parts)+"\n"
assert all(line == line.rstrip() for line in svg.splitlines())
assert all(ord(c) not in (0x2014,) for c in svg)
OUT_SVG.write_text(svg,encoding="utf-8",newline="\n")
cairosvg.svg2pdf(bytestring=svg.encode(),write_to=str(OUT_PDF))
png_bytes=cairosvg.svg2png(bytestring=svg.encode(),output_width=6720,output_height=3360)
im=Image.open(io.BytesIO(png_bytes)).convert("RGB")
im.save(OUT_PNG,dpi=(600,600),optimize=True)
print('Saved',OUT_SVG,OUT_PDF,OUT_PNG)
