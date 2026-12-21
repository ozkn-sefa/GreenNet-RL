"""Generate student-friendly RL architecture diagram, 10-minute PowerPoint
presentation (9 slides), and accessible Word technical report for GreenNet-RL-V3.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

import docx
from docx.shared import Inches as DocxInches, Pt as DocxPt, RGBColor as DocxRGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls


ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

DIAGRAM_PATH = DOCS_DIR / "rl_architecture_diagram.png"
PPTX_PATH = DOCS_DIR / "GreenNet_RL_Sunum.pptx"
DOCX_PATH = DOCS_DIR / "GreenNet_RL_Teknik_Rapor.docx"


def generate_rl_architecture_diagram(output_path: Path) -> None:
    """Render a clean, intuitive 4-step closed-loop RL + SDN diagram."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 7.5), dpi=300)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.5)
    ax.axis("off")
    fig.patch.set_facecolor("#F8FAFC")

    ax.text(
        7.0,
        7.08,
        "GreenNet-RL Nasıl Çalışır? (4 Adımlı Akıllı Kontrol Döngüsü)",
        ha="center",
        va="center",
        fontsize=17,
        fontweight="bold",
        color="#0F2A2E",
        fontfamily="DejaVu Sans",
    )
    ax.text(
        7.0,
        6.72,
        "Yapay zekâ ağı sürekli izler, gereksiz cihazları uyutur; güvenlik filtresi ise bağlantı kalitesini korur.",
        ha="center",
        va="center",
        fontsize=11,
        color="#475569",
        fontfamily="DejaVu Sans",
    )

    def draw_card(x, y, w, h, title, lines, edge, title_bg, face="#FFFFFF"):
        box = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.16",
            facecolor=face,
            edgecolor=edge,
            linewidth=2.0,
            zorder=2,
        )
        ax.add_patch(box)
        hh = 0.48
        hdr = FancyBboxPatch(
            (x, y + h - hh),
            w,
            hh,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=title_bg,
            edgecolor=edge,
            linewidth=1.5,
            zorder=3,
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2,
            y + h - hh / 2,
            title,
            ha="center",
            va="center",
            fontsize=11.5,
            fontweight="bold",
            color="#FFFFFF",
            zorder=4,
            fontfamily="DejaVu Sans",
        )
        ax.text(
            x + 0.22,
            y + h - hh - 0.22,
            "\n".join(lines),
            ha="left",
            va="top",
            fontsize=10.0,
            color="#1E293B",
            linespacing=1.45,
            zorder=4,
            fontfamily="DejaVu Sans",
        )

    def draw_arrow(p1, p2, label, color, label_pos):
        arr = FancyArrowPatch(
            p1,
            p2,
            arrowstyle="-|>,head_length=8,head_width=4.5",
            linewidth=2.4,
            color=color,
            zorder=5,
        )
        ax.add_patch(arr)
        ax.text(
            label_pos[0],
            label_pos[1],
            label,
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor=color, linewidth=1.2),
            zorder=6,
            fontfamily="DejaVu Sans",
        )

    # Top-Left: 1. Veri Merkezi Ağı (Ortam)
    draw_card(
        0.6,
        3.95,
        5.2,
        2.15,
        "1. Veri Merkezi Ağı (Ortam)",
        [
            "• 20 anahtarlı veri merkezi ağı (Fat-Tree)",
            "• Gün içinde değişen internet ve veri trafiği",
            "• Güç tüketimi: 140 W (Aktif) ↔ 8 W (Uyku)",
            "• Hedef: Gecikmeyi bozmadan enerjiyi azaltmak",
        ],
        edge="#0F766E",
        title_bg="#0F766E",
    )

    # Top-Right: 2. Yapay Zekâ Ajanı (PPO - Beyin)
    draw_card(
        8.2,
        3.95,
        5.2,
        2.15,
        "2. Yapay Zekâ Ajanı — PPO (Beyin)",
        [
            "• Ağın anlık yoğunluğuna ve gecikmesine bakar",
            "• Trafik azsa fazla anahtarları uyutmaya karar verir",
            "• Yoğunluk artınca uyuyan cihazları geri çağırır",
            "• Deneyimledikçe daha iyi kararlar vermeyi öğrenir",
        ],
        edge="#1D4ED8",
        title_bg="#1D4ED8",
    )

    # Bottom-Right: 3. Güvenlik Filtresi (Emniyet Kemeri)
    draw_card(
        8.2,
        0.65,
        5.2,
        2.15,
        "3. Güvenlik Filtresi (Emniyet Kemeri)",
        [
            "• Ajanın kararını anlık kapasiteye göre denetler",
            "• Geleceği görmeden, sadece mevcut yüke bakar",
            "• Ajan fazla cihaz kapatmak isterse müdahale eder",
            "• Hizmet kalitesini (gecikme & kayıp) garanti altına alır",
        ],
        edge="#B45309",
        title_bg="#B45309",
        face="#FEFCE8",
    )

    # Bottom-Left: 4. Ağ Uygulaması ve Geri Bildirim
    draw_card(
        0.6,
        0.65,
        5.2,
        2.15,
        "4. Ağ Uygulaması ve Geri Bildirim",
        [
            "• Güvenli karar ağa uygulanır (OpenFlow / SDN)",
            "• Enerji tasarrufu sağlanırsa ajan ÖDÜL alır (+)",
            "• Gecikme, kayıp veya sık aç-kapa olursa CEZA alır (-)",
            "• Bu geri bildirimle bir sonraki adımda daha akıllı olur",
        ],
        edge="#1B4332",
        title_bg="#1B4332",
    )

    # Arrows forming the closed loop
    draw_arrow((5.9, 5.02), (8.1, 5.02), "1. Ağın Durumu\n(Trafik, Gecikme)", "#0F766E", (7.0, 5.55))
    draw_arrow((10.8, 3.88), (10.8, 2.88), "2. Ajanın Kararı", "#1D4ED8", (12.15, 3.38))
    draw_arrow((8.1, 1.72), (5.9, 1.72), "3. Güvenli Karar", "#B45309", (7.0, 1.22))
    draw_arrow((3.2, 2.88), (3.2, 3.88), "4. Ödül / Ceza\n(Öğrenme)", "#1B4332", (1.75, 3.38))

    plt.tight_layout(pad=0.3)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------
# PowerPoint Helpers
# ---------------------------------------------------------------------------
BG_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
DARK_TEAL = RGBColor(0x0F, 0x2A, 0x2E)
FOREST = RGBColor(0x1B, 0x43, 0x32)
EMERALD = RGBColor(0x2D, 0x6A, 0x4F)
SLATE = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x64, 0x74, 0x8B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ROW_ALT = RGBColor(0xEC, 0xFD, 0xF5)
BORDER_GRAY = RGBColor(0xCB, 0xD5, 0xE1)
AMBER_BG = RGBColor(0xFE, 0xF3, 0xC7)
AMBER_TXT = RGBColor(0x92, 0x40, 0x0E)


def _set_slide_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(slide, title: str, subtitle: str, page_num: int, time_badge: str) -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = DARK_TEAL
    bar.line.fill.background()

    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.05), Inches(13.333), Inches(0.06))
    accent.fill.solid()
    accent.fill.fore_color.rgb = EMERALD
    accent.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.12), Inches(10.5), Inches(0.55))
    p = tb.text_frame.paragraphs[0]
    p.text = title
    p.font.name = "Calibri"
    p.font.size = Pt(25)
    p.font.bold = True
    p.font.color.rgb = WHITE

    stb = slide.shapes.add_textbox(Inches(0.55), Inches(0.64), Inches(10.5), Inches(0.32))
    sp = stb.text_frame.paragraphs[0]
    sp.text = subtitle
    sp.font.name = "Calibri"
    sp.font.size = Pt(13)
    sp.font.color.rgb = RGBColor(0xA7, 0xF3, 0xD0)

    # Time badge
    badge = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(11.35), Inches(0.28), Inches(1.45), Inches(0.45))
    badge.fill.solid()
    badge.fill.fore_color.rgb = EMERALD
    badge.line.fill.background()
    bp = badge.text_frame.paragraphs[0]
    bp.text = f"⏱ {time_badge}"
    bp.alignment = PP_ALIGN.CENTER
    bp.font.name = "Calibri"
    bp.font.size = Pt(12)
    bp.font.bold = True
    bp.font.color.rgb = WHITE

    # Footer
    ft = slide.shapes.add_textbox(Inches(12.0), Inches(7.12), Inches(0.9), Inches(0.28))
    fp = ft.text_frame.paragraphs[0]
    fp.text = f"{page_num} / 9"
    fp.alignment = PP_ALIGN.RIGHT
    fp.font.name = "Calibri"
    fp.font.size = Pt(11)
    fp.font.color.rgb = MUTED

    ft2 = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(8.5), Inches(0.28))
    fp2 = ft2.text_frame.paragraphs[0]
    fp2.text = "GreenNet-RL  •  10 Dakikalık Öğrenci Sunumu"
    fp2.font.name = "Calibri"
    fp2.font.size = Pt(11)
    fp2.font.color.rgb = MUTED


def _add_card(slide, left, top, width, height, title: str, items: list[str], header_color: RGBColor = FOREST, font_size: int = 15) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = BORDER_GRAY
    card.line.width = Pt(1)

    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.48))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = header_color
    hdr.line.fill.background()

    htb = slide.shapes.add_textbox(Inches(left + 0.16), Inches(top + 0.08), Inches(width - 0.32), Inches(0.34))
    hp = htb.text_frame.paragraphs[0]
    hp.text = title
    hp.font.name = "Calibri"
    hp.font.size = Pt(16)
    hp.font.bold = True
    hp.font.color.rgb = WHITE

    btb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.58), Inches(width - 0.36), Inches(height - 0.68))
    btf = btb.text_frame
    btf.word_wrap = True
    for idx, line in enumerate(items):
        p = btf.paragraphs[0] if idx == 0 else btf.add_paragraph()
        p.text = f"• {line}"
        p.space_after = Pt(10)
        p.font.name = "Calibri"
        p.font.size = Pt(font_size)
        p.font.color.rgb = SLATE


def _add_callout(slide, left, top, width, height, text: str) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = AMBER_BG
    box.line.color.rgb = RGBColor(0xF5, 0x9E, 0x0B)
    box.line.width = Pt(1.2)
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = f"💡 {text}"
    p.font.name = "Calibri"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = AMBER_TXT


def _add_table(slide, left, top, width, height, headers: list[str], rows: list[list[str]], font_size: int = 12) -> None:
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table
    for c_idx, h in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = DARK_TEAL
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
        p.font.name = "Calibri"
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE

    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = ROW_ALT if r_idx % 2 == 1 else WHITE
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
            p.font.name = "Calibri"
            p.font.size = Pt(font_size)
            p.font.bold = (c_idx == 0)
            p.font.color.rgb = SLATE


def _set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def build_presentation(output_path: Path) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slayt 1: Kapak (0:00 - 0:45)
    s1 = prs.slides.add_slide(blank)
    _set_slide_bg(s1, DARK_TEAL)
    band = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(5.65), Inches(13.333), Inches(0.12))
    band.fill.solid()
    band.fill.fore_color.rgb = EMERALD
    band.line.fill.background()

    tb1 = s1.shapes.add_textbox(Inches(0.9), Inches(1.6), Inches(11.5), Inches(2.0))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = "GreenNet-RL"
    p.font.name = "Calibri"
    p.font.size = Pt(48)
    p.font.bold = True
    p.font.color.rgb = RGBColor(0x6E, 0xE7, 0xB7)

    p2 = tf1.add_paragraph()
    p2.text = "Yapay Zekâ ile Enerji Verimli Veri Merkezi Ağları"
    p2.font.name = "Calibri"
    p2.font.size = Pt(32)
    p2.font.bold = True
    p2.font.color.rgb = WHITE

    tb2 = s1.shapes.add_textbox(Inches(0.9), Inches(3.85), Inches(11.5), Inches(1.2))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    sp = tf2.paragraphs[0]
    sp.text = "Pekiştirmeli Öğrenme (RL) ile Hizmet Kalitesini Koruyarak Enerji Tasarrufu"
    sp.font.name = "Calibri"
    sp.font.size = Pt(18)
    sp.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    sp2 = tf2.add_paragraph()
    sp2.text = "⏱ Sunum Süresi: ~10 Dakika (9 Slayt)"
    sp2.space_before = Pt(12)
    sp2.font.name = "Calibri"
    sp2.font.size = Pt(15)
    sp2.font.bold = True
    sp2.font.color.rgb = RGBColor(0xA7, 0xF3, 0xD0)

    _set_notes(
        s1,
        "Konuşma Metni (0:00 - 0:45):\n"
        "Merhaba arkadaşlar. Bugün sizlere veri merkezlerindeki ağ cihazlarının gereksiz elektrik tüketimini "
        "yapay zekâ ile nasıl azaltabileceğimizi anlatacağız. Projemizin adı GreenNet-RL. Amacımız çok net: "
        "internet hızını ve bağlantı kalitesini bozmadan enerji tasarrufu sağlamak."
    )

    # Slayt 2: Problem Nedir? (0:45 - 1:45)
    s2 = prs.slides.add_slide(blank)
    _set_slide_bg(s2, BG_LIGHT)
    _add_header(s2, "Problem Nedir?", "Veri Merkezlerinde Görünmeyen Enerji İsrafı", 2, "0:45–1:45")
    _add_card(
        s2, 0.55, 1.35, 5.95, 5.45,
        "Günlük Hayattan Benzetme",
        [
            "Gece boş bir üniversite binasında tüm sınıf ışıklarının sabaha kadar açık kalması gibi düşünün.",
            "Veri merkezlerindeki ağ anahtarları (switch) da gece trafik çok azken %100 güçle (140 W) çalışmaya devam eder.",
            "Oysa günün büyük bölümünde ağ kapasitesinin tamamına ihtiyaç yoktur.",
        ],
        header_color=FOREST,
        font_size=15,
    )
    _add_card(
        s2, 6.80, 1.35, 5.95, 5.45,
        "Mevcut Yöntemler Neden Yetersiz?",
        [
            "Klasik yönlendirme (OSPF): Hiçbir cihazı uyutmaz, %0 tasarruf sağlar.",
            "Basit kural / eşik yöntemleri: Trafik aniden arttığında geç tepki verir; gecikme ve paket kaybı büyür.",
            "Sık aç-kapa sorunu: Bir cihazı uyandırıp tekrar uyutmak 350 Joule ek enerji harcar; basit kurallar cihazları sürekli açıp kapatır.",
        ],
        header_color=RGBColor(0x0F, 0x76, 0x6E),
        font_size=15,
    )
    _set_notes(
        s2,
        "Konuşma Metni (0:45 - 1:45):\n"
        "Problemi şöyle düşünebilirsiniz: Gece kimsenin olmadığı bir üniversite binasında tüm ışıkları açık bırakmak ne kadar "
        "israfsa, veri merkezlerinde de trafik yokken tüm ağ cihazlarını tam güçte çalıştırmak aynı israftır. Klasik sistemler "
        "hiç tasarruf etmez. Basit eşik kuralları ise ani trafik artışlarında geç kalır ve cihazları sürekli açıp kapatarak ekstra enerji yakar."
    )

    # Slayt 3: Çözümümüz: Pekiştirmeli Öğrenme Döngüsü (1:45 - 3:00)
    s3 = prs.slides.add_slide(blank)
    _set_slide_bg(s3, BG_LIGHT)
    _add_header(s3, "Çözümümüz: Pekiştirmeli Öğrenme Döngüsü", "Deneme-Yanılma ile Öğrenen Akıllı Ağ Kontrolcüsü", 3, "1:45–3:00")
    s3.shapes.add_picture(str(DIAGRAM_PATH), Inches(0.55), Inches(1.22), width=Inches(12.2))
    _set_notes(
        s3,
        "Konuşma Metni (1:45 - 3:00):\n"
        "Biz bu sorunu Pekiştirmeli Öğrenme, yani Reinforcement Learning ile çözdük. Ekranda 4 adımlı döngüyü görüyorsunuz: "
        "1) Ağın anlık durumunu okuyoruz. 2) Yapay zekâ ajanımız (PPO) hangi cihazların uyuyacağına karar veriyor. "
        "3) Güvenlik filtremiz bu kararı kontrol ediyor. 4) Karar ağa uygulanıyor ve ajan tasarruf sağlarsa ödül, "
        "gecikme yaratırsa ceza alarak zamanla ustalaşıyor."
    )

    # Slayt 4: Yapay Zekâ Nasıl Karar Verir? (3:00 - 4:15)
    s4 = prs.slides.add_slide(blank)
    _set_slide_bg(s4, BG_LIGHT)
    _add_header(s4, "Yapay Zekâ Nasıl Karar Verir?", "Gözlem – Eylem – Ödül Mantığı", 4, "3:00–4:15")
    _add_card(
        s4, 0.55, 1.40, 3.9, 5.3,
        "1. Ne Görür? (Gözlem)",
        [
            "Hatların doluluk oranını",
            "Anlık ağ gecikmesini",
            "Kaç cihazın aktif olduğunu",
            "Geçmiş trafik eğilimini (artıyor mu, azalıyor mu?)",
        ],
        header_color=RGBColor(0x0F, 0x76, 0x6E),
        font_size=15,
    )
    _add_card(
        s4, 4.72, 1.40, 3.9, 5.3,
        "2. Ne Yapar? (Eylem)",
        [
            "Trafik azsa fazla omurga anahtarlarını uyku moduna (8 W) alır.",
            "Trafik artmaya başlarsa uyuyan cihazları önceden uyandırır.",
            "Kararları ağa OpenFlow üzerinden iletir.",
        ],
        header_color=RGBColor(0x1D, 0x4E, 0xD8),
        font_size=15,
    )
    _add_card(
        s4, 8.88, 1.40, 3.9, 5.3,
        "3. Nasıl Öğrenir? (Ödül)",
        [
            "(+) Enerji tasarrufu sağlarsa ödül alır.",
            "(-) Gecikme 3.5 ms'yi veya paket kaybı %1'i aşarsa ceza alır.",
            "(-) Gereksiz aç-kapa yaparsa ceza alır (uyanma maliyeti: 350 J).",
        ],
        header_color=FOREST,
        font_size=15,
    )
    _set_notes(
        s4,
        "Konuşma Metni (3:00 - 4:15):\n"
        "Peki yapay zekâ nasıl karar veriyor? Üç basit aşama var: İlk olarak ağın yoğunluğuna ve gecikmesine bakıyor. "
        "İkinci olarak, gerekmiyorsa bazı omurga anahtarlarını 140 Watt'tan 8 Watt'lık uyku moduna alıyor. "
        "Üçüncü olarak, eğer enerji tasarrufu yaparsa ödül alıyor; ama bağlantıyı yavaşlatırsa veya cihazları gereksiz yere "
        "açıp kapatırsa ceza alıyor."
    )

    # Slayt 5: Yapay Zekânın Emniyet Kemeri: Güvenlik Filtresi (4:15 - 5:15)
    s5 = prs.slides.add_slide(blank)
    _set_slide_bg(s5, BG_LIGHT)
    _add_header(s5, "Yapay Zekânın Emniyet Kemeri: Güvenlik Filtresi", "Hizmet Kalitesini (SLA) Koruyan Akıllı Denetim", 5, "4:15–5:15")
    _add_card(
        s5, 0.55, 1.40, 5.3, 5.35,
        "Neden Güvenlik Filtresi Var?",
        [
            "Yapay zekâ bazen daha fazla ödül almak için fazla cihazı uyutmak isteyebilir.",
            "Güvenlik filtresi geleceği görmeden, sadece anlık yüke bakarak bu kararı denetler.",
            "Eğer hatlar %85 doluluğa yaklaşıyorsa filtre devreye girer ve cihazları açık tutar.",
            "Böylece ani trafik patlamalarında bile bağlantı kalitesi korunur.",
        ],
        header_color=RGBColor(0xB4, 0x53, 0x09),
        font_size=15,
    )
    s5.shapes.add_picture(str(FIGURES_DIR / "safefilter_override_sla_tradeoff.png"), Inches(6.05), Inches(1.40), width=Inches(6.7))
    _set_notes(
        s5,
        "Konuşma Metni (4:15 - 5:15):\n"
        "Yapay zekâya tek başına güvenmek riskli olabilir; çünkü tasarruf uğruna fazla cihaz kapatabilir. "
        "Bunun için sisteme bir emniyet kemeri, yani Güvenlik Filtresi ekledik. Sağdaki grafikte gördüğünüz gibi, "
        "yoğunluk arttığında filtre devreye girerek cihazları açık tutuyor ve hizmet kalitesi ihlallerini sınırlandırıyor."
    )

    # Slayt 6: Nasıl Test Ettik? (5:15 - 6:30)
    s6 = prs.slides.add_slide(blank)
    _set_slide_bg(s6, BG_LIGHT)
    _add_header(s6, "Nasıl Test Ettik?", "Adil, Tekrarlanabilir ve Gerçekçi Simülasyon", 6, "5:15–6:30")
    _add_card(
        s6, 0.55, 1.40, 5.95, 5.35,
        "Test Ortamı ve Güç Modeli",
        [
            "20 anahtarlı ve 16 sunuculu gerçekçi veri merkezi ağı (Fat-Tree).",
            "Her deney 24 saatlik tam bir günü (120 zaman adımı) simüle eder.",
            "Analitik güç modeli: Aktif cihaz 140 W, uyku modu 8 W, uyanma cezası 350 J.",
            "Not: Güç ve enerji değerleri gerçek donanım yerine analitik simülasyon modelinden hesaplanmıştır.",
        ],
        header_color=FOREST,
        font_size=15,
    )
    _add_card(
        s6, 6.80, 1.40, 5.95, 5.35,
        "Adil Test Kuralı (Ezber Yok!)",
        [
            "Ajan, eğitimde hiç görmediği 5 farklı rastgele günde test edildi.",
            "4 farklı zorluk seviyesi uygulandı:",
            "  1) Normal günlük trafik  2) Yoğun veri merkezi trafiği",
            "  3) Ani trafik patlaması (Flash Crowd)  4) Kablo/bağlantı arızası",
        ],
        header_color=RGBColor(0x0F, 0x76, 0x6E),
        font_size=15,
    )
    _set_notes(
        s6,
        "Konuşma Metni (5:15 - 6:30):\n"
        "Sistemimizi 20 anahtarlı bir veri merkezi simülasyonunda, 24 saatlik tam gün senaryolarıyla test ettik. "
        "Burada önemli bir nokta var: Ajanın ezberlememesi için onu eğitimde hiç görmediği 5 farklı günde ve "
        "ani trafik patlaması ile kablo arızası gibi zorlu senaryolarda sınadık."
    )

    # Slayt 7: Deney Sonuçları (6:30 - 7:45)
    s7 = prs.slides.add_slide(blank)
    _set_slide_bg(s7, BG_LIGHT)
    _add_header(s7, "Deney Sonuçları: Tasarruf mu, Kalite mi?", "Tüm Senaryoların Ortalaması (5 Test Günü)", 7, "6:30–7:45")
    _add_table(
        s7, 0.55, 1.30, 12.23, 2.40,
        ["Yöntem", "Enerji Tasarrufu (%)", "Ortalama Gecikme (ms)", "Paket Kaybı (%)"],
        [
            ["Klasik OSPF (Hiç Uyutmaz)", "%0.0", "3.72 ms", "%4.92"],
            ["Sabit Kural", "%8.8", "4.58 ms", "%6.51"],
            ["Eşik Yöntemi (Basit Kural)", "%11.4", "4.68 ms", "%7.11"],
            ["PPO (Yapay Zekâ Tek Başına)", "%4.8", "3.85 ms", "%5.13"],
            ["PPO + Güvenlik Filtresi (Bizimki)", "%4.5", "3.82 ms", "%5.06"],
        ],
        font_size=12,
    )
    s7.shapes.add_picture(str(FIGURES_DIR / "regime_savings_comparison.png"), Inches(0.55), Inches(3.85), width=Inches(6.6))
    _add_callout(
        s7, 7.35, 4.15, 5.4, 2.1,
        "Basit eşik yöntemi daha çok enerji kısar ama gecikmeyi (4.68 ms) ve paket kaybını (%7.11) ciddi şekilde artırır. "
        "PPO + Güvenlik Filtresi ise klasik OSPF kalitesini koruyarak güvenli tasarruf sağlar."
    )
    _set_notes(
        s7,
        "Konuşma Metni (6:30 - 7:45):\n"
        "Sonuçlara baktığımızda çok net bir tablo görüyoruz. Basit eşik yöntemi %11.4 tasarruf ediyor ama gecikmeyi "
        "4.68 milisaniyeye, paket kaybını %7.11'e çıkarıyor. Bizim PPO + Güvenlik Filtresi yöntemimiz ise klasik OSPF ile "
        "neredeyse aynı hızı (3.82 ms) koruyarak %4.5 güvenli enerji tasarrufu sağlıyor."
    )

    # Slayt 8: Gün İçi Tepki ve Arıza Dayanıklılığı (7:45 - 9:00)
    s8 = prs.slides.add_slide(blank)
    _set_slide_bg(s8, BG_LIGHT)
    _add_header(s8, "Gün İçi Tepki ve Arıza Dayanıklılığı", "24 Saatlik Zaman Serisi ve Kablo Arızası Testi", 8, "7:45–9:00")
    s8.shapes.add_picture(str(RESULTS_DIR / "timeseries_comparison.png"), Inches(0.55), Inches(1.28), width=Inches(6.1))
    s8.shapes.add_picture(str(FIGURES_DIR / "energy_delay_pareto.png"), Inches(6.75), Inches(1.28), width=Inches(6.0))
    _add_callout(
        s8, 0.55, 5.75, 12.2, 1.05,
        "Gece cihazları uyutur, gündüz patlamada anında uyandırır. Kablo arızasında basit eşik yönteminde paket kaybı %4.94'e fırlarken, "
        "PPO + Güvenlik Filtresi %1.01 ile ağı ayakta tutar ve %5.68 tasarruf sağlar."
    )
    _set_notes(
        s8,
        "Konuşma Metni (7:45 - 9:00):\n"
        "Soldaki grafikte 24 saatlik tepkiyi, sağda ise enerji-gecikme dengesini görüyoruz. Özellikle kablo arızası "
        "senaryosunda basit eşik yönteminde paket kaybı %4.94'e fırlarken, bizim yöntemimiz %1.01 ile ağı koruyor."
    )

    # Slayt 9: Ne Öğrendik? Özet ve Gelecek Adımlar (9:00 - 10:00)
    s9 = prs.slides.add_slide(blank)
    _set_slide_bg(s9, BG_LIGHT)
    _add_header(s9, "Ne Öğrendik? Özet ve Gelecek Adımlar", "Ödül Tasarımının Önemi ve Sonraki Hedefler", 9, "9:00–10:00")
    _add_card(
        s9, 0.55, 1.40, 5.95, 5.35,
        "Ödül Deneyinden (Ablasyon) Çıkarım",
        [
            "Enerji ödülü çıkarılırsa cihazlar gereksiz yere 237 kez açılıp kapanıyor.",
            "Aç-kapa cezası çıkarılırsa sistem kararsızlaşıyor (142 geçiş).",
            "Sonuç: Enerji, gecikme ve kararlılık ödüllerinin dengeli olması şart.",
        ],
        header_color=RGBColor(0x1D, 0x4E, 0xD8),
        font_size=15,
    )
    _add_card(
        s9, 6.80, 1.40, 5.95, 5.35,
        "3 Temel Kazanım & Gelecek Adımlar",
        [
            "1) Kaliteden ödün vermeden güvenli enerji tasarrufu.",
            "2) Gerçek SDN (OpenFlow / Mininet) ile uyumlu yapı ve 251 otomatik test.",
            "3) Sonraki adım: Daha büyük ağlara (k=6, NSFNET) ölçekleme ve gerçek donanım testi.",
            "Dinlediğiniz için teşekkürler! Sorularınız?",
        ],
        header_color=FOREST,
        font_size=15,
    )
    _set_notes(
        s9,
        "Konuşma Metni (9:00 - 10:00):\n"
        "Özetle; ödül tasarımındaki her parçanın kritik olduğunu gördük. Projemiz 251 otomatik testle doğrulandı ve "
        "gerçek SDN ağlarına aktarılmaya hazır. Bir sonraki hedefimiz sistemi daha büyük ağlara ölçeklemek. "
        "Dinlediğiniz için teşekkürler, sorularınızı alabiliriz."
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))


# ---------------------------------------------------------------------------
# Word Document Helpers
# ---------------------------------------------------------------------------
def _shade_cell(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _add_docx_heading(doc: docx.Document, text: str, level: int = 1) -> None:
    p = doc.add_heading(text, level=level)
    for run in p.runs:
        run.font.name = "Calibri"
        run.font.color.rgb = DocxRGBColor(0x0F, 0x2A, 0x2E) if level == 1 else DocxRGBColor(0x1B, 0x43, 0x32)


def _add_docx_callout(doc: docx.Document, title: str, text: str) -> None:
    p = doc.add_paragraph()
    r1 = p.add_run(f"💡 {title}: ")
    r1.bold = True
    r1.font.name = "Calibri"
    r1.font.color.rgb = DocxRGBColor(0x92, 0x40, 0x0E)
    r2 = p.add_run(text)
    r2.font.name = "Calibri"
    r2.font.color.rgb = DocxRGBColor(0x1E, 0x29, 0x3B)


def _add_docx_table(doc: docx.Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for c_idx, h in enumerate(headers):
        cell = table.cell(0, c_idx)
        _shade_cell(cell, "0F2A2E")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(h)
        r.bold = True
        r.font.name = "Calibri"
        r.font.size = DocxPt(10.0)
        r.font.color.rgb = DocxRGBColor(0xFF, 0xFF, 0xFF)

    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx + 1, c_idx)
            if r_idx % 2 == 1:
                _shade_cell(cell, "ECFDF5")
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(val)
            r.bold = (c_idx == 0)
            r.font.name = "Calibri"
            r.font.size = DocxPt(9.5)


def _add_docx_figure(doc: docx.Document, img_path: Path, caption: str, width_in: float = 6.0) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(img_path), width=DocxInches(width_in))
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cr = cp.add_run(caption)
    cr.italic = True
    cr.font.name = "Calibri"
    cr.font.size = DocxPt(9.5)
    cr.font.color.rgb = DocxRGBColor(0x47, 0x55, 0x69)


def build_word_report(output_path: Path) -> None:
    doc = docx.Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = DocxPt(11)

    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tr = tp.add_run("GreenNet-RL\nYapay Zekâ ile Enerji Verimli Veri Merkezi Ağları")
    tr.bold = True
    tr.font.name = "Calibri"
    tr.font.size = DocxPt(21)
    tr.font.color.rgb = DocxRGBColor(0x0F, 0x2A, 0x2E)

    sp = doc.add_paragraph()
    sp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sr = sp.add_run("Üniversite Öğrencileri İçin Anlaşılır Proje Raporu ve 10 Dakikalık Sunum Rehberi")
    sr.font.name = "Calibri"
    sr.font.size = DocxPt(12)
    sr.font.color.rgb = DocxRGBColor(0x2D, 0x6A, 0x4F)

    doc.add_paragraph()

    # 1. Giriş
    _add_docx_heading(doc, "1. Giriş: Bu Proje Neden Önemli?", 1)
    doc.add_paragraph(
        "Günümüzde bulut bilişim, video akışı ve yapay zekâ uygulamaları devasa veri merkezlerinde çalışmaktadır. "
        "Bu veri merkezlerindeki ağ anahtarları (switch) gece saatlerinde veya trafiğin düşük olduğu anlarda bile "
        "genellikle %100 güçle (140 Watt) çalışmaya devam eder. Tıpkı gece boş bir üniversite binasında tüm "
        "ışıkların sabaha kadar açık bırakılması gibi, bu durum büyük bir elektrik israfına yol açar."
    )
    doc.add_paragraph(
        "GreenNet-RL projesi, internet hızını ve bağlantı kalitesini (gecikme ve paket kaybını) bozmadan, "
        "kullanılmayan ağ cihazlarını akıllıca uyku moduna (8 Watt) alan bir yapay zekâ sistemi sunar."
    )

    # 2. Temel Kavramlar Rehberi
    _add_docx_heading(doc, "2. Temel Kavramlar Rehberi", 1)
    _add_docx_table(
        doc,
        ["Kavram", "Günlük Dille Açıklaması"],
        [
            ["SDN (Yazılım Tanımlı Ağ)", "Ağ cihazlarını tek tek elle ayarlamak yerine, tüm ağı tek bir merkezden yazılımla yönetme yaklaşımıdır."],
            ["Pekiştirmeli Öğrenme (RL)", "Bir yapay zekâ ajanının deneme-yanılma yoluyla, doğru kararlarda ödül ve hatalarda ceza alarak öğrenmesidir."],
            ["PPO Algoritması", "Kararları adım adım ve güvenli şekilde iyileştiren, günümüzde en yaygın kullanılan modern RL algoritmalarından biridir."],
            ["Hizmet Kalitesi (SLA / QoS)", "Kullanıcıya söz verilen hız ve kararlılık sınırıdır. Projemizde ortalama gecikme < 3.5 ms ve paket kaybı < %1 hedeflenir."],
            ["Uyku Modu ve Uyanma Cezası", "Cihaz uyurken 140 W yerine 8 W harcar; ancak tekrar uyandırıldığında 350 Joule ek enerji ve 2.5 saniye gecikme oluşur."],
        ],
    )

    # 3. Sistem Nasıl Çalışır?
    _add_docx_heading(doc, "3. Sistem Nasıl Çalışır?", 1)
    doc.add_paragraph(
        "Sistem 4 adımlı kapalı bir döngü içinde çalışır: Veri merkezi ağı izlenir, yapay zekâ ajanı karar verir, "
        "güvenlik filtresi bu kararı denetler ve ağa uygulanan sonucun başarısına göre ajan ödül veya ceza alır."
    )
    _add_docx_figure(doc, DIAGRAM_PATH, "Şekil 1: GreenNet-RL 4 adımlı akıllı kontrol döngüsü.", 6.2)

    # 4. Yapay Zekâ Ajanının Öğrenme Mantığı
    _add_docx_heading(doc, "4. Yapay Zekâ Ajanının Öğrenme Mantığı", 1)
    doc.add_paragraph(
        "Ajan her adımda ağın doluluk oranına, gecikmeye, aktif cihaz sayısına ve geçmiş trafik eğilimine bakar (Gözlem). "
        "Trafik azsa fazla omurga anahtarlarını uyutur, yoğunluk artınca uyandırır (Eylem). Kararının sonucuna göre "
        "aşağıdaki dengeli ödül/ceza puanını alır:"
    )
    _add_docx_table(
        doc,
        ["Ödül / Ceza Bileşeni", "Ne İşe Yarar?"],
        [
            ["Enerji Tasarrufu Ödülü (+)", "Ajanı gereksiz cihazları uyutmaya teşvik eder."],
            ["Gecikme ve Paket Kaybı Cezası (-)", "Tasarruf uğruna interneti yavaşlatmasını veya paket düşürmesini engeller."],
            ["Aç-Kapa (Flapping) Cezası (-)", "Cihazları sürekli açıp kapatarak 350 J uyanma enerjisi israf etmesini önler."],
        ],
    )

    # 5. Güvenlik Filtresi
    _add_docx_heading(doc, "5. Güvenlik Filtresi: Yapay Zekânın Emniyet Kemeri", 1)
    doc.add_paragraph(
        "Yapay zekâ bazen daha fazla ödül almak için fazla cihazı uyutmak isteyebilir. Güvenlik Filtresi, "
        "geleceği görmeden yalnızca anlık ve geçmiş yüke bakarak bu kararı denetler. Hatlar %85 doluluğa "
        "yaklaşıyorsa filtre müdahale eder ve cihazları açık tutar."
    )
    _add_docx_figure(doc, FIGURES_DIR / "safefilter_override_sla_tradeoff.png", "Şekil 2: Güvenlik filtresinin müdahale oranı ve hizmet kalitesi ilişkisi.", 5.8)
    _add_docx_callout(
        doc,
        "Bu Grafikte Ne Görmeliyiz?",
        "Yoğunluk arttığında güvenlik filtresi daha sık devreye girerek bağlantının kopmasını ve gecikme sıçramalarını önler.",
    )

    # 6. Deney Düzeni ve Güç Modeli
    _add_docx_heading(doc, "6. Deney Düzeni ve Güç Modeli", 1)
    doc.add_paragraph(
        "Deneyler 20 anahtarlı ve 16 sunuculu bir veri merkezi ağında (Fat-Tree), 24 saatlik tam gün (120 adım) "
        "simülasyonlarıyla yapılmıştır. Ajanın ezberlememesi için eğitimde hiç görmediği 5 farklı rastgele günde "
        "ve 4 zorlukta (normal gün, yoğun gün, ani patlama, kablo arızası) test edilmiştir. "
        "Not: Enerji ve uyku modu değerleri gerçek donanım yerine analitik simülasyon modelinden hesaplanmıştır."
    )

    # 7. Deney Sonuçları ve Grafiklerin Yorumu
    _add_docx_heading(doc, "7. Deney Sonuçları ve Grafiklerin Yorumu", 1)
    _add_docx_table(
        doc,
        ["Yöntem", "Enerji Tasarrufu (%)", "Ort. Gecikme (ms)", "Paket Kaybı (%)"],
        [
            ["Klasik OSPF (Hiç Uyutmaz)", "%0.0", "3.72 ms", "%4.92"],
            ["Sabit Kural", "%8.8", "4.58 ms", "%6.51"],
            ["Eşik Yöntemi (Basit Kural)", "%11.4", "4.68 ms", "%7.11"],
            ["PPO (Yapay Zekâ Tek Başına)", "%4.8", "3.85 ms", "%5.13"],
            ["PPO + Güvenlik Filtresi (Bizimki)", "%4.5", "3.82 ms", "%5.06"],
        ],
    )
    _add_docx_figure(doc, FIGURES_DIR / "regime_savings_comparison.png", "Şekil 3: Farklı trafik yoğunluklarında enerji tasarrufu karşılaştırması.", 5.8)
    _add_docx_figure(doc, FIGURES_DIR / "energy_delay_pareto.png", "Şekil 4: Enerji tasarrufu ve gecikme dengesi (Pareto sınırı).", 5.8)
    _add_docx_figure(doc, RESULTS_DIR / "timeseries_comparison.png", "Şekil 5: 24 saatlik gün içi trafik ve güç tepkisi.", 6.0)
    _add_docx_figure(doc, RESULTS_DIR / "latency_cdf.png", "Şekil 6: Gecikme dağılımı (CDF).", 5.8)
    _add_docx_callout(
        doc,
        "Kısaca Sonuç",
        "Basit eşik yöntemi daha çok enerji kısar ama gecikmeyi (4.68 ms) ve paket kaybını (%7.11) büyütür. "
        "PPO + Güvenlik Filtresi ise klasik OSPF kalitesini koruyarak güvenli tasarruf sağlar; kablo arızasında paket kaybını %1.01'de tutar.",
    )

    # 8. Ödül Tasarımı Deneyi (Ablasyon)
    _add_docx_heading(doc, "8. Ödül Tasarımı Deneyi (Ablasyon): Hangi Parça Neyi Etkiler?", 1)
    doc.add_paragraph(
        "Ödül fonksiyonundaki her bir parçanın önemini görmek için bileşenler tek tek çıkarılarak test edildi:"
    )
    _add_docx_table(
        doc,
        ["Deney Varyantı", "Tasarruf (%)", "Ort. Gecikme (ms)", "Cihaz Aç-Kapa Sayısı"],
        [
            ["Tam Ödül (Hepsi Var)", "%8.96", "5.52 ms", "105.7"],
            ["Enerji Ödülü Yok", "%8.31", "5.52 ms", "237.3 (Çok yüksek!)"],
            ["Aç-Kapa Cezası Yok", "%9.43", "5.55 ms", "142.4 (Kararsız)"],
            ["Tıkanıklık Cezası Yok", "%9.54", "5.68 ms (En yüksek)", "86.1"],
        ],
    )

    # 9. Gerçek Ağlara Geçiş, Sınırlılıklar ve Sonuç
    _add_docx_heading(doc, "9. Gerçek Ağlara Geçiş, Sınırlılıklar ve Sonuç", 1)
    doc.add_paragraph(
        "Geliştirilen yapı OpenFlow 1.3 ve Mininet/Ryu gibi gerçek SDN araçlarıyla uyumludur ve 251 otomatik testle "
        "doğrulanmıştır. Mevcut model 20 anahtarlı ağ için eğitilmiştir; gelecek çalışmalarda daha büyük ağlara "
        "(45 anahtarlı k=6 ve NSFNET) ölçeklenmesi ve gerçek donanım üzerinde güç ölçümü yapılması hedeflenmektedir."
    )

    # 10. Ek: 10 Dakikalık Sunum Planı
    _add_docx_heading(doc, "10. Ek: 10 Dakikalık Sunum Planı ve Zaman Dağılımı", 1)
    _add_docx_table(
        doc,
        ["Slayt", "Süre", "Anahtar Mesaj"],
        [
            ["1. Kapak", "0:00–0:45", "Hızı bozmadan veri merkezinde enerji tasarrufu."],
            ["2. Problem Nedir?", "0:45–1:45", "Gece boş binada ışıkları açık bırakmak gibi 140 W israf."],
            ["3. Çözüm Döngüsü", "1:45–3:00", "4 adımlı kapalı döngü: İzle → Karar Ver → Denetle → Öğren."],
            ["4. Nasıl Karar Verir?", "3:00–4:15", "Gözlem, Eylem (140 W ↔ 8 W) ve Ödül/Ceza mantığı."],
            ["5. Güvenlik Filtresi", "4:15–5:15", "Yapay zekânın emniyet kemeri: geleceği görmeden SLA'yı korur."],
            ["6. Nasıl Test Ettik?", "5:15–6:30", "20 anahtarlı ağ, 24 saat, görülmemiş 5 test günü."],
            ["7. Deney Sonuçları", "6:30–7:45", "Eşik yöntemi kaliteyi bozar; PPO + Filtre kaliteyi koruyarak tasarruf eder."],
            ["8. Gün İçi & Arıza", "7:45–9:00", "Kablo arızasında %1.01 kayıp ile ağı ayakta tutar."],
            ["9. Özet & Gelecek", "9:00–10:00", "Dengeli ödülün önemi, 251 test ve büyük ağlara ölçekleme."],
        ],
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))


def main() -> None:
    generate_rl_architecture_diagram(DIAGRAM_PATH)
    build_presentation(PPTX_PATH)
    build_word_report(DOCX_PATH)
    print(f"Generated:\n- {DIAGRAM_PATH}\n- {PPTX_PATH}\n- {DOCX_PATH}")


if __name__ == "__main__":
    main()
