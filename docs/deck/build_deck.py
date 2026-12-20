"""Build docs/deck/vesuvius_224_submission.pptx (python-pptx). Run with a python that has python-pptx."""
import copy
import re
import uuid
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.dml import MSO_THEME_COLOR
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).parent
A = HERE / "assets"
OUT = HERE / "vesuvius_224_submission.pptx"

THEME = dict(name="Vesuvius Papyrus", head="Cambria", body="Calibri",
             dk1="1B2228", lt1="FFFFFF", dk2="2B3A42", lt2="EEF1F2",
             accent1="C8892B", accent2="2F6F73", accent3="B5452F", accent4="5B7C99",
             accent5="8A9BA5", accent6="6E8B3D", hlink="2F6F73", folHlink="5B7C99")
T = MSO_THEME_COLOR
HEX = {k: RGBColor.from_string(v) for k, v in THEME.items() if len(str(v)) == 6 and k not in ("name",)}

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
L_TITLE, L_TITLE_ONLY = prs.slide_layouts[0], prs.slide_layouts[5]


# ------------------------------------------------------------------ theme (colors + fonts) written into theme1.xml
def patch_theme():
    master = prs.slide_masters[0]
    rel = [r for r in master.part.rels.values() if r.reltype.endswith("/theme")][0]
    part = rel.target_part
    xml = part.blob.decode("utf8")
    for k in ("dk1", "lt1", "dk2", "lt2", "accent1", "accent2", "accent3", "accent4", "accent5", "accent6",
              "hlink", "folHlink"):
        xml = re.sub(rf"<a:{k}>.*?</a:{k}>", f'<a:{k}><a:srgbClr val="{THEME[k]}"/></a:{k}>', xml, flags=re.S)
    xml = re.sub(r'(<a:majorFont>\s*<a:latin typeface=")[^"]*"', rf'\g<1>{THEME["head"]}"', xml)
    xml = re.sub(r'(<a:minorFont>\s*<a:latin typeface=")[^"]*"', rf'\g<1>{THEME["body"]}"', xml)
    xml = re.sub(r'(<a:clrScheme name=")[^"]*"', rf'\g<1>{THEME["name"]}"', xml)
    xml = re.sub(r'(<a:theme [^>]*name=")[^"]*"', rf'\g<1>{THEME["name"]}"', xml)
    part._blob = xml.encode("utf8")


patch_theme()


# ------------------------------------------------------------------ layouts: position the placeholders for 16:9
def style_layouts():
    for ph in L_TITLE_ONLY.placeholders:
        if ph.placeholder_format.type == 1:  # title
            ph.left, ph.top, ph.width, ph.height = Inches(0.6), Inches(0.62), Inches(12.1), Inches(0.8)
            tf = ph.text_frame
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            tf.vertical_anchor = MSO_ANCHOR.TOP
            r = p.runs[0] if p.runs else p.add_run()
            r.font.size, r.font.bold = Pt(34), True
            r.font.color.theme_color = T.TEXT_1
    for ph in L_TITLE.placeholders:
        t = ph.placeholder_format.type
        if t in (3, 1):  # center title
            ph.left, ph.top, ph.width, ph.height = Inches(0.8), Inches(2.3), Inches(11.7), Inches(1.5)
        else:
            ph.left, ph.top, ph.width, ph.height = Inches(0.8), Inches(3.9), Inches(11.7), Inches(1.2)


style_layouts()
for sp in list(L_TITLE_ONLY.placeholders):  # drop date/footer/slide-number placeholders from the layout (unused)
    if sp.placeholder_format.type not in (1,):
        sp._element.getparent().remove(sp._element)


# ------------------------------------------------------------------ helpers
def emu(v):
    return Inches(v)


def set_fill(shape, theme=None, hex_=None):
    if theme is None and hex_ is None:
        shape.fill.background()
        return
    shape.fill.solid()
    if theme is not None:
        shape.fill.fore_color.theme_color = theme
    else:
        shape.fill.fore_color.rgb = RGBColor.from_string(hex_)


def set_line(shape, theme=None, width=1.0, dash=None, none=False):
    if none:
        shape.line.fill.background()
        return
    shape.line.width = Pt(width)
    if theme is not None:
        shape.line.color.theme_color = theme
    if dash:
        shape.line.dash_style = dash


def text(slide, x, y, w, h, paras, size=14, color=T.TEXT_1, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         margin=0.0, name=None, italic=False, font=None, space_after=4):
    """paras: str | list of str | list of list of (text, opts) runs. opts: bold, color, size, italic"""
    tb = slide.shapes.add_textbox(emu(x), emu(y), emu(w), emu(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", emu(margin))
    if isinstance(paras, str):
        paras = [paras]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        runs = para if isinstance(para, list) else [(para, {})]
        bullet = False
        for txt, o in runs:
            if o.get("bullet"):
                bullet = True
            r = p.add_run()
            r.text = txt
            f = r.font
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", italic)
            if font or o.get("font"):
                f.name = o.get("font", font)
            c = o.get("color", color)
            if isinstance(c, str):
                f.color.rgb = RGBColor.from_string(c)
            else:
                f.color.theme_color = c
        if bullet:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(Inches(0.22)))
            pPr.set("indent", str(-Inches(0.22)))
            bu = etree.SubElement(pPr, qn("a:buChar"))
            bu.set("char", "•")
    return tb


def card(slide, x, y, w, h, fill=T.BACKGROUND_2, line=None, name=None, radius=0.06):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, emu(x), emu(y), emu(w), emu(h))
    s.adjustments[0] = radius
    set_fill(s, fill)
    if line is None:
        set_line(s, none=True)
    else:
        set_line(s, line, 1.25)
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def dot(slide, x, y, d, fill=T.ACCENT_1, label="", size=14, color=T.BACKGROUND_1, name=None):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, emu(x), emu(y), emu(d), emu(d))
    set_fill(s, fill)
    set_line(s, none=True)
    s.shadow.inherit = False
    if name:
        s.name = name
    if label:
        tf = s.text_frame
        for side in ("left", "right", "top", "bottom"):
            setattr(tf, f"margin_{side}", 0)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = label
        r.font.size, r.font.bold = Pt(size), True
        r.font.color.theme_color = color
    return s


def arrow(slide, x1, y1, x2, y2, color=T.TEXT_2, width=1.75, head=True, dash=None, name=None):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, emu(x1), emu(y1), emu(x2), emu(y2))
    c.line.width = Pt(width)
    c.line.color.theme_color = color
    if dash:
        c.line.dash_style = dash
    if head:
        ln = c.line._get_or_add_ln()
        te = etree.SubElement(ln, qn("a:tailEnd"))
        te.set("type", "triangle")
        te.set("w", "med")
        te.set("len", "med")
    if name:
        c.name = name
    return c


def flow_box(slide, x, y, w, h, head, detail, fill=T.BACKGROUND_2, accent=T.ACCENT_2, name=None):
    b = card(slide, x, y, w, h, fill=fill, line=accent, name=name)
    text(slide, x + 0.1, y + 0.1, w - 0.2, 0.36, head, size=14, bold=True, color=T.TEXT_1)
    text(slide, x + 0.1, y + 0.5, w - 0.2, h - 0.55, detail, size=12, color=T.TEXT_2)
    return b


def new_slide(title, kicker, notes, layout=None):
    s = prs.slides.add_slide(layout or L_TITLE_ONLY)
    if s.shapes.title is not None:
        s.shapes.title.text = title
        s.shapes.title.text_frame.margin_left = 0
        for p in s.shapes.title.text_frame.paragraphs:
            p.alignment = PP_ALIGN.LEFT
            for r in p.runs:
                r.font.size, r.font.bold = Pt(34), True
    if kicker:
        text(s, 0.6, 0.3, 8, 0.3, kicker.upper(), size=12, bold=True, color=T.ACCENT_1, name="Kicker")
    # footer + slide number (composed on each content slide in the same position)
    text(s, 0.6, 7.02, 8, 0.3, "Vesuvius Challenge – Surface Detection  ·  224³ submission", size=10,
         color=T.ACCENT_5 if False else "8A9BA5", name="Footer")
    text(s, 11.9, 7.02, 0.83, 0.3, str(len(prs.slides._sldIdLst)), size=10, color="8A9BA5",
         align=PP_ALIGN.RIGHT, name="Slide number")
    s.notes_slide.notes_text_frame.text = notes
    return s


def picture(slide, path, x, y, w=None, h=None, name=None, alt=None):
    p = slide.shapes.add_picture(str(path), emu(x), emu(y), emu(w) if w else None, emu(h) if h else None)
    if name:
        p.name = name
    if alt:
        p._element.nvPicPr.cNvPr.set("descr", alt)
    return p


def style_chart_text(chart, size=12):
    cs = chart._chartSpace
    spPr = cs.find(qn("c:spPr"))
    if spPr is None:
        spPr = etree.SubElement(cs, qn("c:spPr"))
        txPr = cs.find(qn("c:txPr"))
        if txPr is not None:
            txPr.addprevious(spPr)
    for ch_ in list(spPr):
        spPr.remove(ch_)
    etree.SubElement(spPr, qn("a:noFill"))
    ln = etree.SubElement(spPr, qn("a:ln"))
    etree.SubElement(ln, qn("a:noFill"))
    chart.font.size = Pt(size)
    chart.font.name = THEME["body"]
    chart.font.color.rgb = HEX["dk2"]


SECTIONS = []  # (name, [slide index])


def section(name):
    SECTIONS.append((name, []))


def track(slide):
    SECTIONS[-1][1].append(slide)


# =================================================================== 1. title
section("Introduction")
s = prs.slides.add_slide(L_TITLE)
bg = s.background.fill
bg.solid()
bg.fore_color.theme_color = T.TEXT_1
s.shapes.title.text = "Vesuvius Surface Detection"
st = s.shapes.title.text_frame.paragraphs[0]
st.alignment = PP_ALIGN.LEFT
for r in st.runs:
    r.font.size, r.font.bold = Pt(48), True
    r.font.color.theme_color = T.BACKGROUND_1
sub = s.placeholders[1]
sub.text = "Final approach: 3D residual U-Net on 224³ patches  ·  Kaggle leaderboard ≈ 0.55"
for p in sub.text_frame.paragraphs:
    p.alignment = PP_ALIGN.LEFT
    for r in p.runs:
        r.font.size = Pt(22)
        r.font.color.theme_color = T.ACCENT_1
text(s, 0.8, 5.6, 11, 0.5, "Data · workflow · architecture · experiments · next steps", size=16, color="CADBE0",
     name="Agenda line")
# motif: three amber dots
for i, d in enumerate((0.34, 0.26, 0.18)):
    dot(s, 0.8 + i * 0.5, 1.6 + (0.34 - d) / 2, d, fill=T.ACCENT_1, name=f"Motif dot {i + 1}")
s.notes_slide.notes_text_frame.text = (
    "Task: segment the papyrus surface sheets in 3D micro-CT volumes of carbonised Herculaneum scrolls. "
    "Metric = 0.30 TopoScore + 0.35 SurfaceDice@2 + 0.35 VOI, per volume, unlabeled voxels ignored. "
    "This deck walks through the data, the pipeline, the model, the experiments that led to 224³ patches, and what to try next.")
track(s)

# =================================================================== 2. summary
s = new_slide("224³ patches lifted the LB from 0.52 to 0.55", "Summary",
              "Three changes explain the gain from 0.52 to 0.55. (1) The original fold held out the whole of scroll 34117, "
              "so the first models trained on 410 of 786 volumes; the final model uses all 786. (2) Larger patches at full "
              "resolution: on the held-out scroll 26002, 224³ beat a 128³ control by +0.015 with the same training budget. "
              "(3) Threshold tuning: 0.35 instead of 0.5 (+0.015 on the old model). 4-flip test-time augmentation is used at inference.")
track(s)
stats = [("786", "training volumes used", "(first models: 410)"), ("224³", "patch size, full resolution", "(vs 128³ start)"),
         ("4×", "flip test-time augmentation", "(identity + z, y, x)"), ("0.55", "Kaggle leaderboard", "(baseline 0.52)")]
for i, (big, lab, small) in enumerate(stats):
    x = 0.6 + i * 3.1
    card(s, x, 1.65, 2.85, 2.2, name=f"Stat card {i + 1}")
    text(s, x + 0.2, 1.8, 2.45, 1.0, big, size=48, bold=True, color=T.ACCENT_2 if i < 3 else T.ACCENT_1,
         font=THEME["head"])
    text(s, x + 0.2, 2.85, 2.45, 0.4, lab, size=15, bold=True)
    text(s, x + 0.2, 3.25, 2.45, 0.4, small, size=13, color=T.TEXT_2)
text(s, 0.6, 4.25, 12, 0.4, "What moved the score", size=20, bold=True)
rows = [("All the data", "Final model trained on all 786 volumes instead of 410 (old fold held out the largest scroll)."),
        ("More context", "224³ patches: +0.015 over a 128³ control on the held-out scroll, same training budget."),
        ("Right threshold", "Probability threshold 0.35 instead of 0.5: +0.015 on the held-out scroll.")]
for i, (h, d) in enumerate(rows):
    y = 4.8 + i * 0.68
    dot(s, 0.6, y + 0.04, 0.34, fill=T.ACCENT_1, label=str(i + 1), size=13, name=f"Driver {i + 1}")
    text(s, 1.1, y, 2.4, 0.45, h, size=16, bold=True)
    text(s, 3.4, y + 0.02, 9.3, 0.5, d, size=15, color=T.TEXT_2)

# =================================================================== 3. data at a glance
section("EDA")
s = new_slide("786 volumes from 6 scrolls", "EDA · files",
              "train.csv lists 806 ids; 786 have an image and a label, the other 20 are the deprecated_* volumes. "
              "The single public test volume (1407735, scroll 26002) is byte-identical to a deprecated training volume; "
              "the hidden test set replaces it at scoring time. Data: 25.9 GB of uint8 volumes, 25 G voxels. "
              "Scroll 34117 alone is 48 % of the volumes.")
track(s)
grid = [("806", "ids in train.csv"), ("786", "usable volumes + labels"), ("20", "deprecated volumes"),
        ("6", "scrolls"), ("25 G", "voxels (25.9 GB, uint8)"), ("1", "public test volume*")]
for i, (big, lab) in enumerate(grid):
    x = 0.6 + (i % 2) * 2.95
    y = 1.6 + (i // 2) * 1.62
    card(s, x, y, 2.75, 1.45, name=f"Data stat {i + 1}")
    text(s, x + 0.2, y + 0.12, 2.4, 0.7, big, size=36, bold=True, color=T.ACCENT_2, font=THEME["head"])
    text(s, x + 0.2, y + 0.86, 2.45, 0.45, lab, size=14, color=T.TEXT_1)
text(s, 0.6, 6.5, 5.8, 0.4, "* identical to deprecated training volume 1407735 (scroll 26002)", size=11, color=T.TEXT_2)
cd = CategoryChartData()
cd.categories = ["34117", "35360", "26010", "26002", "44430", "53997"]
cd.add_series("Volumes", (376, 170, 129, 82, 16, 13))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, emu(6.75), emu(1.5), emu(5.95), emu(5.0), cd)
gf.name = "Chart volumes per scroll"
ch = gf.chart
style_chart_text(ch)
ch.has_title = True
ch.chart_title.text_frame.text = "Training volumes per scroll"
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = True
ch.has_legend = False
pl = ch.plots[0]
pl.gap_width = 60
pl.has_data_labels = True
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
pl.data_labels.font.size = Pt(12)
ser = pl.series[0]
ser.format.fill.solid()
ser.format.fill.fore_color.rgb = HEX["accent2"]
pt = ser.points[0]
pt.format.fill.solid()
pt.format.fill.fore_color.rgb = HEX["accent1"]
pt3 = ser.points[3]
pt3.format.fill.solid()
pt3.format.fill.fore_color.rgb = HEX["accent3"]
va = ch.value_axis
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = RGBColor.from_string("DDE3E6")
va.format.line.fill.background()
va.tick_labels.font.size = Pt(11)
ch.category_axis.tick_labels.font.size = Pt(12)
ch.category_axis.has_title = True
ch.category_axis.axis_title.text_frame.text = "scroll_id"
ch.category_axis.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(11)

# =================================================================== 4. scrolls are different
s = new_slide("Scrolls differ more than expected", "EDA · scrolls",
              "Mid-depth CT slices, one typical volume per scroll. Mean intensity ranges from 54 (44430) to 126 (35360), "
              "so every volume is z-scored on its own statistics. Scroll 26002 has the lowest contrast and a narrow "
              "histogram peak around 80; it is also the scroll of the public test volume, which is why it was chosen as the "
              "held-out validation scroll. Sizes: 738 volumes are 320³, 47 are 256³, one is 384³; every 320³ volume has a "
              "3-voxel zero border on two axes. 44430 has large outside-scan (zero) regions.")
track(s)
scr = [("34117", "376 vols · mean 66"), ("35360", "170 · mean 126"), ("26010", "129 · mean 72"),
       ("26002", "82 · mean 87 · low contrast"), ("44430", "16 · mean 54"), ("53997", "13 · mean 95")]
TS, G = 1.92, 0.16
for i, (sid, cap) in enumerate(scr):
    x = 0.6 + (i % 3) * (TS + G)
    y = 1.55 + (i // 3) * (TS + 0.72)
    text(s, x, y, TS, 0.3, f"scroll {sid}", size=13, bold=True, color=T.ACCENT_3 if sid == "26002" else T.TEXT_1)
    text(s, x, y + 0.27, TS + 0.1, 0.3, cap, size=11, color=T.TEXT_2)
    picture(s, A / f"scroll_{sid}.png", x, y + 0.6, w=TS, h=TS, name=f"Scroll {sid} slice",
            alt=f"Mid-depth CT slice of a volume from scroll {sid}")
ins = [("One scroll dominates", "34117 holds 48 % of all volumes; a fold that holds it out trains on half the data."),
       ("Brightness varies 2×", "Mean intensity 54 → 126 between scrolls, so each volume is normalised on its own."),
       ("26002 is the odd one", "Lowest contrast, narrow histogram – and the public test scroll. Used as held-out validation."),
       ("Sizes vary", "738 × 320³, 47 × 256³, 1 × 384³; zero borders and outside-scan regions. Inference must handle any size.")]
for i, (h, d) in enumerate(ins):
    y = 1.55 + i * 1.32
    card(s, 7.15, y, 5.58, 1.17, name=f"Insight {i + 1}")
    dot(s, 7.32, y + 0.2, 0.36, fill=T.ACCENT_3 if i == 2 else T.ACCENT_1, label=str(i + 1), size=13)
    text(s, 7.85, y + 0.12, 4.75, 0.35, h, size=15, bold=True)
    text(s, 7.85, y + 0.47, 4.75, 0.65, d, size=13, color=T.TEXT_2)

# =================================================================== 5. labels
s = new_slide("Labels are sparse, thin sheets", "EDA · labels",
              "Label 1 = papyrus surface (5.3 % of voxels), 0 = background (39 %), 2 = unlabeled (56 %). Only some sheets of "
              "each volume are labelled, so unlabeled is not background: losses and the metric ignore label 2. The labelled "
              "sheets are about 2 voxels thick (distance-transform estimate, median 1.8) and a volume has a median of 7 "
              "separate sheets. Touching sheets in a prediction count as merges in VOI and topology.")
track(s)
cd = CategoryChartData()
cd.categories = ["unlabeled (2)", "background (0)", "surface (1)"]
cd.add_series("Share of voxels", (55.7, 39.0, 5.3))
gf = s.shapes.add_chart(XL_CHART_TYPE.DOUGHNUT, emu(0.5), emu(1.45), emu(4.3), emu(4.3), cd)
gf.name = "Chart label composition"
ch = gf.chart
style_chart_text(ch)
ch.has_title = True
ch.chart_title.text_frame.text = "Share of all voxels (%)"
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = True
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.BOTTOM
ch.legend.include_in_layout = False
ch.legend.font.size = Pt(11)
pl = ch.plots[0]
pl.has_data_labels = True
pl.data_labels.number_format = '0.0"%"'
pl.data_labels.number_format_is_linked = False
pl.data_labels.font.size = Pt(12)
pl.data_labels.font.bold = True
for i, c in enumerate(("8A9BA5", "2B3A42", "C8892B")):
    pt = pl.series[0].points[i]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = RGBColor.from_string(c)
pl.data_labels.font.color.rgb = HEX["lt1"]
picture(s, A / "zoom_crop.png", 5.15, 1.55, w=7.58, name="Label zoom",
        alt="96x96 crop: CT image, labels (red surface, grey unlabeled), overlay")
text(s, 5.15, 4.15, 7.58, 0.3, "96 × 96 crop: CT  ·  labels (red = surface, grey = unlabeled)  ·  overlay", size=11,
     color=T.TEXT_2)
cs = [("≈ 2", "voxels thick"), ("7", "sheets per volume (median)"), ("56 %", "unlabeled → ignored")]
for i, (big, lab) in enumerate(cs):
    x = 5.15 + i * 2.6
    card(s, x, 4.75, 2.4, 1.55, name=f"Label stat {i + 1}")
    text(s, x + 0.18, 4.85, 2.1, 0.7, big, size=34, bold=True, color=T.ACCENT_1, font=THEME["head"])
    text(s, x + 0.18, 5.6, 2.1, 0.6, lab, size=14)
text(s, 0.6, 6.05, 4.3, 0.75, "Thin sheets: any down-sampling of the input erases them (see slide 11).", size=13,
     color=T.TEXT_2, italic=True)

# =================================================================== 6. training workflow
section("Workflow")
s = new_slide("Training workflow", "Workflow · training",
              "Data row: raw tifs are cached as npy; splits are by scroll (s26002 holds out scroll 26002 for decisions; 'all' "
              "uses every volume for the final model). Patches are sampled with a foreground bias; a medial-surface label "
              "(per-slice skeletons along 3 axes) feeds the skeleton-recall loss. Augmentation runs on the GPU. Model row: "
              "residual U-Net, bf16 + torch.compile (1.6x faster), loss = BCE + Dice + skeleton recall + FP penalty with label 2 "
              "ignored and deep supervision. SGD Nesterov 0.99, poly LR, EMA 0.999 weights. Stage 1: 60k iterations at 128³ "
              "(batch 4, ~4 h); stage 2: 12k iterations at 224³ (batch 2, ~2 h) initialised from stage 1. Export = EMA weights only.")
track(s)
text(s, 0.6, 1.5, 4, 0.3, "DATA", size=12, bold=True, color=T.ACCENT_2)
row1 = [("Raw volumes", "786 tif + labels → npy cache"), ("Scroll splits", "s26002: decisions\nall: final model"),
        ("Patch sampler", "foreground-biased crops, medial-surface label"),
        ("GPU augmentation", "flips, rotation, scale, intensity, noise"), ("Batch", "bf16 tensors, labels 0/1/2/3")]
row2 = [("Residual U-Net 3D", "107 M params, bf16, torch.compile"),
        ("Loss", "BCE + Dice + skeleton recall + FP; label 2 ignored; deep supervision"),
        ("Optimiser", "SGD Nesterov 0.99, poly LR, EMA 0.999"),
        ("Stage 1 · 128³", "60k iterations, batch 4 (~4 h)"), ("Stage 2 · 224³", "12k iterations, batch 2, init from stage 1")]
BW, BG, BH = 2.25, 0.21, 1.55
for i, (h, d) in enumerate(row1):
    x = 0.6 + i * (BW + BG)
    flow_box(s, x, 1.85, BW, BH, h, d, name=f"Train step {i + 1}")
    if i:
        arrow(s, x - BG + 0.02, 1.85 + BH / 2, x - 0.02, 1.85 + BH / 2)
text(s, 0.6, 3.95, 4, 0.3, "MODEL & OPTIMISATION  (read right → left)", size=12, bold=True, color=T.ACCENT_2)
for i, (h, d) in enumerate(row2):
    x = 0.6 + (4 - i) * (BW + BG)  # snake: row 2 runs right to left
    flow_box(s, x, 4.3, BW, BH, h, d, fill=T.BACKGROUND_2, accent=T.ACCENT_1 if i >= 3 else T.ACCENT_2,
             name=f"Train step {i + 6}")
    if i:
        arrow(s, x + BW + BG - 0.02, 4.3 + BH / 2, x + BW + 0.02, 4.3 + BH / 2)
xe = 0.6 + 4 * (BW + BG) + BW / 2
arrow(s, xe, 1.85 + BH + 0.02, xe, 4.28)
text(s, 0.6, 6.1, 12.1, 0.8, [[("Validation: ", {"bold": True}),
                               ("official metric on 40 held-out volumes of scroll 26002 (asynchronous, EMA weights). "
                                "Final model: same recipe retrained on all 786 volumes → export EMA weights (430 MB).", {})]],
     size=14, color=T.TEXT_2)

# =================================================================== 7. inference workflow
s = new_slide("Inference workflow", "Workflow · inference",
              "Each test volume, whatever its size, is z-scored on its own mean/std, then predicted with a 224³ sliding window "
              "(50 % overlap, Gaussian blending of overlapping windows). Every window is predicted 4 times (as is, flipped "
              "along z, y, x) and the probabilities averaged. Threshold 0.35, components under 20,000 voxels removed, written "
              "as uint8 tif and zipped. On Kaggle: one worker process per T4 GPU; if the projected time exceeds the budget the "
              "notebook switches to fewer flips automatically.")
track(s)
steps = [("Test volume", "tif, any size (256–384³)"), ("Normalise", "per-volume z-score"),
         ("Sliding window", "224³, 50 % overlap, Gaussian blend"), ("4× flip TTA", "identity + z, y, x flips, averaged"),
         ("Threshold", "probability > 0.35"), ("Clean up", "drop components < 20k voxels"),
         ("Submission", "uint8 tif per volume → zip")]
BW, BG, BH = 1.58, 0.17, 1.75
for i, (h, d) in enumerate(steps):
    x = 0.6 + i * (BW + BG)
    flow_box(s, x, 1.75, BW, BH, h, d, accent=T.ACCENT_1 if i in (2, 3) else T.ACCENT_2, name=f"Infer step {i + 1}")
    if i:
        arrow(s, x - BG + 0.01, 1.75 + BH / 2, x - 0.01, 1.75 + BH / 2)
facts = [("8", "windows per 320³ volume at 224³ (64 at 128³)"), ("4.3 s", "per volume on an A100 with 4 flips"),
         ("2 × T4", "one worker per GPU; TTA reduced automatically if over the time budget")]
for i, (big, lab) in enumerate(facts):
    x = 0.6 + i * 4.1
    card(s, x, 4.1, 3.85, 2.0, name=f"Inference fact {i + 1}")
    text(s, x + 0.25, 4.25, 3.4, 0.8, big, size=36, bold=True, color=T.ACCENT_2, font=THEME["head"])
    text(s, x + 0.25, 5.1, 3.4, 0.9, lab, size=14)
text(s, 0.6, 6.35, 12.1, 0.4, "Same code locally and in the Kaggle notebook (network, sliding window and post-processing "
                              "are embedded in the notebook).", size=13, color=T.TEXT_2, italic=True)

# =================================================================== 8. architecture
section("Model")
s = new_slide("Residual U-Net with deep supervision", "Model · architecture",
              "nnU-Net-style residual-encoder U-Net in plain PyTorch: 6 stages, 32-64-128-256-320-320 channels, 1-3-4-6-6-6 "
              "residual blocks, InstanceNorm + LeakyReLU, about 107 M parameters, one output logit (sigmoid). "
              "Where each property comes from: global context comes from depth - five stride-2 downsamplings take a 224³ "
              "patch to a 7³ bottleneck whose receptive field spans the patch. Skip connections bring fine detail from the "
              "early layers back to full resolution, which the 2-voxel sheets need. Deep supervision adds losses on the coarser "
              "decoder outputs (targets max-pooled so thin sheets survive), which gives every scale a direct training signal "
              "and stronger gradients deep in the network. Being fully convolutional, the same weights run on any input that "
              "is a multiple of 32: trained at 128³ then 224³, applied with a sliding window to 256-384³ volumes.")
track(s)
chs = [(32, "224³", 1), (64, "112³", 3), (128, "56³", 4), (256, "28³", 6), (320, "14³", 6), (320, "7³", 6)]
EW, EH, DX, DY = 1.35, 0.62, 0.38, 0.8
EX0, DX0 = 0.6, 3.62
for i, (c, res, nb) in enumerate(chs):
    x, y = EX0 + DX * i, 1.55 + DY * i
    b = card(s, x, y, EW, EH, fill=T.ACCENT_2 if i < 5 else T.ACCENT_1, name=f"Encoder stage {i + 1}")
    text(s, x, y + 0.04, EW, 0.3, f"{c} ch · {res}", size=12, bold=True, color=T.BACKGROUND_1, align=PP_ALIGN.CENTER)
    text(s, x, y + 0.32, EW, 0.28, f"{nb} res block{'s' if nb > 1 else ''}", size=10, color=T.BACKGROUND_1,
         align=PP_ALIGN.CENTER)
    if i:
        arrow(s, x - DX + EW / 2, y - DY + EH, x + EW / 2 - 0.15, y, width=1.5)
for i in range(5):
    c, res, _ = chs[i]
    x, y = DX0 + DX * (4 - i), 1.55 + DY * i
    card(s, x, y, EW, EH, fill=T.BACKGROUND_2, line=T.ACCENT_2, name=f"Decoder stage {i + 1}")
    text(s, x, y + 0.15, EW, 0.32, f"{c} ch · {res}", size=12, bold=True, align=PP_ALIGN.CENTER)
    # skip connection
    arrow(s, EX0 + DX * i + EW + 0.03, y + EH / 2, x - 0.03, y + EH / 2, color=T.ACCENT_2, width=1.25,
          dash=7)  # 7 = dash
    # up arrow from the level below
    xb = (DX0 + DX * (3 - i)) if i < 4 else (EX0 + DX * 5)
    arrow(s, xb + EW / 2, y + DY, x + EW / 2 - 0.1, y + EH, width=1.5)
    # deep-supervision head (levels 1-3) / output (level 0)
    lab = "out" if i == 0 else "DS"
    dot(s, x + EW + 0.12, y + 0.1, 0.42, fill=T.ACCENT_1 if i else T.ACCENT_3, label=lab, size=10,
        name=f"{'Output' if i == 0 else 'Deep supervision'} head {i}")
text(s, 0.6, 6.45, 6.9, 0.4, [[("──", {"color": T.ACCENT_2, "bold": True}), ("  skip connection     ", {}),
                              ("●", {"color": T.ACCENT_1}), (" DS = deep-supervision loss     ", {}),
                              ("●", {"color": T.ACCENT_3}), (" final output", {})]], size=11, color=T.TEXT_2)
pts = [("Global context from depth", "5 down-samplings: the 7³ bottleneck sees the whole 224³ patch."),
       ("Fine detail via skips", "Skip connections carry early-layer detail back to full resolution – needed for 2-voxel sheets."),
       ("Deep supervision", "Extra losses on coarser decoder outputs (max-pooled targets): every scale gets a direct signal."),
       ("Any volume size", "Fully convolutional: trained at 128³ → 224³, run by sliding window on 256–384³ volumes.")]
for i, (h, d) in enumerate(pts):
    y = 1.55 + i * 1.25
    card(s, 7.75, y, 4.98, 1.1, name=f"Architecture point {i + 1}")
    text(s, 7.95, y + 0.1, 4.6, 0.35, h, size=15, bold=True)
    text(s, 7.95, y + 0.45, 4.6, 0.62, d, size=13, color=T.TEXT_2)

# =================================================================== 9. outputs
s = new_slide("Predictions follow the sheets, but thicker", "Model · outputs",
              "Validation volume 2136851012 (scroll 26002), one slice. Green = predicted and labelled surface, red = predicted "
              "where the label says background, blue = labelled surface the model missed; unlabeled voxels are not scored. "
              "The model finds the sheets and keeps them continuous, but the predicted band is about 3x thicker than the "
              "2-voxel label and the label sits on one edge of the band. That offset costs surface dice, and thick bands make "
              "neighbouring sheets touch (merges). This is what motivated the thinning experiment (slide 13). Prediction uses "
              "4-flip TTA and threshold 0.35.")
track(s)
picture(s, A / "pred_overview_row.png", 0.6, 1.5, w=12.1, name="Prediction example",
        alt="CT slice, ground truth, and prediction coloured green correct, red false positive, blue missed")
for i, cap in enumerate(["CT slice", "label: white = surface, grey = unlabeled",
                         "prediction: green correct · red extra · blue missed"]):
    text(s, 0.6 + i * 4.06, 5.5, 3.95, 0.35, cap, size=12, color=T.TEXT_2, align=PP_ALIGN.CENTER)
obs = [("Continuous sheets", "the model follows each labelled sheet through the volume"),
       ("≈ 3× too thick", "predicted band is wider than the 2-voxel label, which sits on one edge"),
       ("Merges", "thick bands let neighbouring sheets touch → VOI / topology errors")]
for i, (h, d) in enumerate(obs):
    x = 0.6 + i * 4.06
    dot(s, x, 6.02, 0.3, fill=(T.ACCENT_6, T.ACCENT_3, T.ACCENT_4)[i])
    text(s, x + 0.42, 5.98, 3.55, 0.35, h, size=14, bold=True)
    text(s, x + 0.42, 6.3, 3.55, 0.6, d, size=12, color=T.TEXT_2)

# =================================================================== 10. patch size
section("Experiments")
s = new_slide("Bigger patches score higher", "Experiments · patch size",
              "Controlled test (E2): the same 128³ model (60k iterations) was fine-tuned for another 12k iterations at 128³ "
              "(control), 192³ and 224³. Scored with the official metric on 40 held-out volumes of scroll 26002, 4-flip TTA, "
              "threshold 0.35. The 128³ control gains nothing from the extra iterations, so the improvement comes from patch "
              "size: 224³ vs 128³ +0.015 (standard error 0.004, better on 28 of 40 volumes), 224³ vs 192³ +0.009. "
              "The boxes on the left show how much of a 320³ volume each patch covers.")
track(s)
S0 = 4.6
ox, oy = 0.8, 1.7
vol = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, emu(ox), emu(oy), emu(S0), emu(S0))
set_fill(vol, T.BACKGROUND_2)
set_line(vol, T.TEXT_2, 1.25)
vol.name = "Volume 320"
text(s, ox, oy + S0 + 0.08, S0, 0.3, "320³ volume", size=12, color=T.TEXT_2, align=PP_ALIGN.CENTER)
for p, col, name in [(224, T.ACCENT_1, "224³"), (192, T.ACCENT_4, "192³"), (128, T.ACCENT_2, "128³")]:
    side = S0 * p / 320
    r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, emu(ox), emu(oy), emu(side), emu(side))
    set_fill(r, None)
    set_line(r, col, 2.5)
    r.name = f"Patch {name}"
    text(s, ox + side - 0.95, oy + side - 0.38, 0.9, 0.32, name, size=13, bold=True, color=col, align=PP_ALIGN.RIGHT)
text(s, 5.75, 1.7, 1.6, 2.6, [[("side covered", {"bold": True})], "128³: 40 %", "192³: 60 %", "224³: 70 %", "",
                              [("windows / volume", {"bold": True})], "64 · 27 · 8"], size=13, color=T.TEXT_2)
cd = CategoryChartData()
cd.categories = ["128³ (control)", "192³", "224³"]
cd.add_series("Score", (0.4742, 0.4805, 0.4891))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, emu(7.45), emu(1.5), emu(5.3), emu(4.3), cd)
gf.name = "Chart patch size scores"
ch = gf.chart
style_chart_text(ch)
ch.has_title = True
ch.chart_title.text_frame.text = "Held-out score (official metric)"
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = True
ch.has_legend = False
pl = ch.plots[0]
pl.gap_width = 70
pl.has_data_labels = True
pl.data_labels.number_format = "0.000"
pl.data_labels.number_format_is_linked = False
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
pl.data_labels.font.size = Pt(13)
pl.data_labels.font.bold = True
for i, c in enumerate(("2F6F73", "5B7C99", "C8892B")):
    pt = pl.series[0].points[i]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = RGBColor.from_string(c)
va = ch.value_axis
va.minimum_scale, va.maximum_scale = 0.46, 0.495
va.major_unit = 0.01
va.tick_labels.number_format = "0.00"
va.tick_labels.number_format_is_linked = False
va.tick_labels.font.size = Pt(11)
va.major_gridlines.format.line.color.rgb = RGBColor.from_string("DDE3E6")
va.format.line.fill.background()
ch.category_axis.tick_labels.font.size = Pt(12)
text(s, 7.45, 5.9, 5.3, 1.0, [[("+0.015", {"bold": True, "color": T.ACCENT_1}),
                               (" for 224³ over the 128³ control – same start model, same +12k iterations; "
                                "better on 28 of 40 volumes.", {})]], size=14, color=T.TEXT_2)

# =================================================================== 11. why patch size, not down-sampling
s = new_slide("Why context must come from patch size", "Experiments · why 128³ falls short",
              "The sheets are about 2 voxels thick. Any 2x down-sampling - resizing the input (the MONAI baseline resized "
              "volumes to 160³; nnU-Net's 3d_lowres uses 1.56-voxel spacing) or striding the deep-supervision targets - leaves "
              "at most one voxel per sheet and breaks the sheet apart. We saw this directly: strided deep-supervision targets "
              "broke the sheets, so we switched to max-pooled targets. So the only way to add context is a larger patch at full "
              "resolution. 128³ does work (0.474) but sees only 40 % of the volume side; its weakness is topology. At 224³ "
              "topology rose from 0.123 to 0.141 and surface dice from 0.669 to 0.699 (4 flips, threshold 0.35). Bigger patches "
              "are slower to train (0.63 s/iteration at 224³ batch 2 vs 0.24 s at 128³ batch 4), so we train long at 128³ and "
              "fine-tune briefly at 224³.")
track(s)
N = 12
sheet = set()
for c in range(N):
    r0 = int(round(0.42 * c)) + 3
    sheet.update({(r0, c), (r0 + 1, c)})


def grid_draw(slide, x0, y0, n, cell, cells, name):
    for r in range(n):
        for c in range(n):
            q = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, emu(x0 + c * cell), emu(y0 + r * cell), emu(cell), emu(cell))
            set_fill(q, T.ACCENT_1 if (r, c) in cells else T.BACKGROUND_2)
            q.line.width = Pt(0.5)
            q.line.color.rgb = RGBColor.from_string("FFFFFF")
            q.shadow.inherit = False
            q.name = f"{name} cell {r}-{c}"


card(s, 0.6, 1.55, 6.0, 5.25, fill=T.BACKGROUND_2, name="Panel downsampling")
text(s, 0.85, 1.7, 5.6, 0.4, [[("✗  ", {"color": T.ACCENT_3, "bold": True}), ("Context by down-sampling", {"bold": True})]],
     size=17)
grid_draw(s, 0.95, 2.35, N, 0.19, sheet, "Full-res")
strided = {(r, c) for r in range(N // 2) for c in range(N // 2) if (2 * r, 2 * c) in sheet}
grid_draw(s, 3.75, 2.35, N // 2, 0.38, strided, "Strided")
text(s, 0.95, 4.72, 2.4, 0.5, "full resolution: sheet 2 voxels thick", size=12, color=T.TEXT_2)
text(s, 3.75, 4.72, 2.4, 0.5, "2× down-sampled: 1 voxel, pieces only touch at corners", size=12, color=T.TEXT_2)
text(s, 0.85, 5.35, 5.6, 1.4, [[("Resizing to 160³, nnU-Net 3d_lowres or strided deep-supervision targets all break the "
                                 "sheets. We switched deep-supervision targets to max-pooling for this reason.", {})]],
     size=13, color=T.TEXT_2)
card(s, 6.85, 1.55, 5.88, 5.25, fill=T.BACKGROUND_2, name="Panel bigger patch")
text(s, 7.1, 1.7, 5.5, 0.4, [[("✓  ", {"color": T.ACCENT_6, "bold": True}), ("Context by a bigger patch", {"bold": True})]],
     size=17)
mets = [("Topology", "0.123", "0.141"), ("Surface dice", "0.669", "0.699"), ("Score", "0.474", "0.489")]
text(s, 7.1, 2.3, 2.0, 0.3, "", size=12)
text(s, 9.25, 2.3, 1.5, 0.3, "128³", size=13, bold=True, color=T.ACCENT_2, align=PP_ALIGN.CENTER)
text(s, 10.9, 2.3, 1.5, 0.3, "224³", size=13, bold=True, color=T.ACCENT_1, align=PP_ALIGN.CENTER)
for i, (m, a, b) in enumerate(mets):
    y = 2.75 + i * 0.62
    text(s, 7.1, y, 2.1, 0.4, m, size=15, bold=True)
    text(s, 9.25, y, 1.5, 0.4, a, size=17, align=PP_ALIGN.CENTER, font=THEME["head"])
    arrow(s, 10.45, y + 0.2, 10.95, y + 0.2, color=T.ACCENT_1, width=1.5)
    text(s, 10.9, y, 1.5, 0.4, b, size=17, bold=True, color=T.ACCENT_1, align=PP_ALIGN.CENTER, font=THEME["head"])
text(s, 7.1, 4.75, 5.4, 2.0, [[("Every voxel kept; the patch sees 70 % of the volume side instead of 40 %.", {"bullet": True})],
                              [("128³ is not broken – its weakness is topology: it cannot see far enough to keep sheets apart.",
                                {"bullet": True})],
                              [("Cost: 0.63 s/iteration at 224³ vs 0.24 s at 128³ → train 60k at 128³, fine-tune 12k at 224³.",
                                {"bullet": True})]], size=13, color=T.TEXT_2)

# =================================================================== 12. other checks
s = new_slide("Other checks: the threshold mattered most", "Experiments · what else we tested",
              "All on the 40 held-out volumes of scroll 26002 with the official metric. The single biggest cheap win was the "
              "probability threshold: the old-recipe model went from 0.455 at 0.5 to 0.471 at 0.3. The new loss recipe "
              "(skeleton recall on medial-surface labels, max-pooled deep supervision) looked better at threshold 0.5 but tied "
              "after both models were tuned, so it is kept but not credited. Ensembles of similar models did not help, and "
              "the post-processing variants (watershed separation, 2D hole plugging, thinning) did not help at the tuned threshold.")
track(s)
rows = [("Experiment", "Held-out result", "Decision"),
        ("Probability threshold 0.5 → 0.35", "0.455 → 0.471 (old-recipe model, best at 0.3)", "use 0.35"),
        ("New loss recipe vs old (both tuned)", "0.4699 vs 0.4707 – no real difference", "kept, no gain claimed"),
        ("Ensemble 192³ + 224³", "0.4874 vs 0.4891 for 224³ alone", "single 224³ model"),
        ("Watershed split of merged sheets", "helps only at threshold 0.5", "off"),
        ("2D hole plugging", "−0.006", "off"),
        ("Thinning thick predictions", "−0.020 at best (next slide)", "off")]
tbl = s.shapes.add_table(len(rows), 3, emu(0.6), emu(1.6), emu(12.1), emu(0.62 * len(rows))).table
s.shapes[-1].name = "Table other checks"
widths = (4.4, 5.0, 2.7)
for j, w in enumerate(widths):
    tbl.columns[j].width = emu(w)
for i, row in enumerate(rows):
    for j, val in enumerate(row):
        cell = tbl.cell(i, j)
        cell.text = val
        p = cell.text_frame.paragraphs[0]
        r = p.runs[0]
        r.font.size = Pt(15 if i else 14)
        r.font.bold = i == 0 or j == 2
        cell.fill.solid()
        if i == 0:
            cell.fill.fore_color.theme_color = T.TEXT_2
            r.font.color.theme_color = T.BACKGROUND_1
        else:
            cell.fill.fore_color.theme_color = T.BACKGROUND_2 if i % 2 else T.BACKGROUND_1
            r.font.color.theme_color = T.ACCENT_2 if (j == 2 and i == 1) else T.TEXT_1
        cell.margin_left = cell.margin_right = emu(0.15)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
text(s, 0.6, 6.2, 12.1, 0.6, [[("Lesson: ", {"bold": True, "color": T.ACCENT_1}),
                               ("tune the threshold before comparing models – an untuned comparison made the new loss "
                                "recipe look +0.010 better than it was.", {})]], size=15, color=T.TEXT_2)

# =================================================================== 13. thinning
s = new_slide("Thinning the predictions made scores worse", "Experiments · post-processing",
              "Motivation: predicted sheets are about 3x thicker than the labels, so neighbouring sheets touch and merge. "
              "Idea: thin each predicted sheet to its core and re-grow it to about label thickness inside the original mask. "
              "Two methods: medial ridge of the distance transform, and 3D non-maximum suppression along the sheet normal. "
              "Both lost: best 0.4502 vs 0.4699 baseline. Reasons: the label sits on one edge of the predicted band, not the "
              "centre, so thinning towards the centre moves away from it; thin cores break into pieces (splits); and the score "
              "rises steadily as we re-grow (dilation 1 to 3), i.e. thinning only removed good voxels. Not adopted.")
track(s)
caps = ["CT", "label", "baseline", "thin: distance ridge", "thin: normal NMS"]
picture(s, A / "thin_zoom_row.png", 0.6, 1.85, w=12.1, name="Thinning example",
        alt="Zoomed crop: CT, label, baseline prediction, and two thinned predictions, green correct red extra blue missed")
for i, c in enumerate(caps):
    text(s, 0.6 + i * 2.42, 1.5, 2.36, 0.3, c, size=12, bold=True, color=T.TEXT_2, align=PP_ALIGN.CENTER)
text(s, 0.6, 4.3, 6.0, 0.3, "green = correct · red = extra · blue = missed", size=11, color=T.TEXT_2)
text(s, 0.6, 4.75, 5.9, 2.1, [[("Why we tried it: ", {"bold": True}),
                               ("bands ~3× too thick make sheets touch → merges.", {})],
                              [("Why it failed: ", {"bold": True}),
                               ("the label lies on one edge of the band, not its centre; thin cores break into pieces; "
                                "the score rises as we re-grow – thinning only removed good voxels.", {})]],
     size=14, color=T.TEXT_2, space_after=8)
cd = CategoryChartData()
cats = ["baseline", "ridge d1", "ridge d2", "ridge d3", "NMS d1", "NMS d2", "NMS d3"]
vals = [0.4699, 0.4165, 0.4416, 0.4502, 0.4328, 0.4443, 0.4498]
cd.categories = cats
cd.add_series("Score", vals)
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, emu(6.8), emu(4.35), emu(5.93), emu(2.6), cd)
gf.name = "Chart thinning scores"
ch = gf.chart
style_chart_text(ch, 11)
ch.has_title = False
ch.has_legend = False
pl = ch.plots[0]
pl.gap_width = 45
pl.has_data_labels = True
pl.data_labels.number_format = "0.000"
pl.data_labels.number_format_is_linked = False
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
pl.data_labels.font.size = Pt(11)
for i in range(len(vals)):
    pt = pl.series[0].points[i]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = HEX["accent2"] if i == 0 else RGBColor.from_string("B9C3C8")
ca = ch.category_axis
ca.reverse_order = True
ca.tick_labels.font.size = Pt(11)
va = ch.value_axis
va.minimum_scale, va.maximum_scale = 0.40, 0.48
va.major_unit = 0.02
va.has_major_gridlines = False
va.visible = False

# =================================================================== 14. next
section("Next steps")
s = new_slide("What could be explored next", "Next steps",
              "Three untested ideas, each to be judged on the same 40 held-out volumes with thresholds re-tuned. "
              "(1) A CT foundation model (CT-FM) as the encoder with our U-Net decoder and deep supervision: pretrained features "
              "could help with only 786 partly-labelled volumes, but CT-FM was pretrained on medical CT, so the domain gap to "
              "micro-CT of papyrus must be checked; compare frozen vs fine-tuned encoder. (2) Label smoothing with BCE + Dice: "
              "soft targets, or a soft band around each sheet, to calibrate probabilities and reduce over-thick, over-confident "
              "bands; the 2-voxel label offset suggests hard targets are noisy at the sheet edge. (3) Models specialised on parts "
              "of the score - topology (skeleton / clDice-type losses), surface dice (boundary-distance loss), VOI (losses that "
              "penalise merges between sheets) - then ensemble. Note: ensembling similar models gave nothing, so the members "
              "must make different errors.")
track(s)
ideas = [("1", "CT-FM backbone + segmentation head",
          [("Idea: ", "pretrained 3D CT foundation-model encoder, our U-Net decoder with deep supervision."),
           ("Why: ", "better features from 786 partly labelled volumes."),
           ("Check: ", "medical-CT → papyrus micro-CT domain gap; frozen vs fine-tuned encoder.")]),
         ("2", "Label smoothing with BCE + Dice",
          [("Idea: ", "soft targets, or a soft band around each sheet, in the BCE + Dice loss."),
           ("Why: ", "labels are noisy at the sheet edge; calibrated, thinner probability bands."),
           ("Check: ", "re-tune the threshold; watch surface dice and merges.")]),
         ("3", "Score-targeted models, then ensemble",
          [("Idea: ", "one model per score term: topology, surface dice, VOI (merge-penalising loss)."),
           ("Why: ", "each term fails differently; diverse members can complement."),
           ("Check: ", "similar models gave no ensemble gain – diversity is the point.")])]
for i, (n, head, lines) in enumerate(ideas):
    x = 0.6 + i * 4.1
    card(s, x, 1.6, 3.85, 4.45, name=f"Idea card {n}")
    dot(s, x + 0.25, 1.8, 0.55, fill=T.ACCENT_1, label=n, size=18, name=f"Idea number {n}")
    text(s, x + 0.25, 2.5, 3.4, 0.8, head, size=17, bold=True, font=THEME["head"])
    paras = [[(k, {"bold": True, "color": T.ACCENT_2}), (v, {})] for k, v in lines]
    text(s, x + 0.25, 3.4, 3.4, 2.55, paras, size=14, color=T.TEXT_2, space_after=10)
text(s, 0.6, 6.3, 12.1, 0.5, [[("All three are untested: ", {"bold": True, "color": T.ACCENT_1}),
                              ("judge each on the 40 held-out volumes with a re-tuned threshold, then retrain the "
                               "winner on all 786 volumes.", {})]], size=15, color=T.TEXT_2)

# =================================================================== 15. closing (dark)
s = new_slide("Submitted configuration", "Summary", "")
s.background.fill.solid()
s.background.fill.fore_color.theme_color = T.TEXT_1
s.shapes.title.text_frame.paragraphs[0].runs[0].font.color.theme_color = T.BACKGROUND_1
s.notes_slide.notes_text_frame.text = (
    "Submission: final2_all_r224.pt - trained on all 786 volumes, 60k iterations at 128³ then 12k at 224³, EMA weights. "
    "Inference: 224³ sliding window, 50 % overlap, 4-flip TTA, threshold 0.35, components under 20,000 voxels removed. "
    "Leaderboard about 0.55, same as the 192³ model. Pending: an nnU-Net ResEncL 192³ model trained on all data is ready "
    "for a leaderboard test. Next: test the three ideas on the held-out scroll before retraining on all data.")
cfg = [("Model", "residual U-Net 3D, 107 M params, EMA weights"),
       ("Training", "all 786 volumes · 60k it @ 128³ → 12k it @ 224³"),
       ("Inference", "224³ sliding window · 50 % overlap · 4-flip TTA"),
       ("Post-processing", "threshold 0.35 · drop components < 20k voxels"),
       ("Score", "Kaggle LB ≈ 0.55 (from 0.52)")]
for i, (k, v) in enumerate(cfg):
    y = 1.75 + i * 0.78
    dot(s, 0.6, y + 0.06, 0.3, fill=T.ACCENT_1)
    text(s, 1.1, y, 2.6, 0.45, k, size=17, bold=True, color=T.BACKGROUND_1)
    text(s, 3.7, y, 5.2, 0.45, v, size=17, color="CADBE0")
card(s, 9.2, 1.7, 3.53, 3.9, fill=T.TEXT_2, name="Next card")
text(s, 9.45, 1.9, 3.1, 0.4, "Next", size=18, bold=True, color=T.ACCENT_1)
text(s, 9.45, 2.4, 3.1, 3.1, [[("nnU-Net ResEncL 192³ (all data) ready for a leaderboard test", {"bullet": True})],
                              [("Test the three ideas on the held-out scroll first", {"bullet": True})],
                              [("Retrain the winner on all 786 volumes", {"bullet": True})]], size=15, color="E6ECEE",
     space_after=10)
for sh in s.shapes:
    if sh.name in ("Footer", "Slide number"):
        for p in sh.text_frame.paragraphs:
            for r in p.runs:
                r.font.color.rgb = RGBColor.from_string("6F8590")
    if sh.name == "Kicker":
        pass
track(s)


# ------------------------------------------------------------------ sections (p14:sectionLst)
def write_sections():
    pres = prs.part._element
    sld_ids = {sl.part.partname: sid for sl, sid in zip(prs.slides, prs.slides._sldIdLst)}
    P14 = "http://schemas.microsoft.com/office/powerpoint/2010/main"
    ext_lst = pres.find(qn("p:extLst"))
    if ext_lst is None:
        ext_lst = etree.SubElement(pres, qn("p:extLst"))
    ext = etree.SubElement(ext_lst, qn("p:ext"))
    ext.set("uri", "{521415D9-36F7-43E2-AB2F-B90AF26B5E84}")
    sl = etree.SubElement(ext, f"{{{P14}}}sectionLst", nsmap={"p14": P14})
    for name, slides in SECTIONS:
        sec = etree.SubElement(sl, f"{{{P14}}}section")
        sec.set("name", name)
        sec.set("id", "{" + str(uuid.uuid4()).upper() + "}")
        ids = etree.SubElement(sec, f"{{{P14}}}sldIdLst")
        for slide in slides:
            e = etree.SubElement(ids, f"{{{P14}}}sldId")
            e.set("id", str(sld_ids[slide.part.partname].id))


write_sections()
prs.core_properties.title = "Vesuvius Surface Detection – 224³ submission"
prs.core_properties.author = "Vesuvius project"
prs.save(OUT)
print("wrote", OUT, len(prs.slides), "slides")
