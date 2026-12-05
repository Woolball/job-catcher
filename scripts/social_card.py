"""Draws static/social-card.png (1200x630), the image shown when a link to Job Catcher is shared.

Run on a Mac (it uses the system's Helvetica Neue) from the project folder:
    uv run --with pillow python scripts/social_card.py
"""

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

LOGO = "static/favicon/web-app-manifest-512x512.png"
OUT = "static/social-card.png"
W, H = 1200, 630
S = 2  # draw at twice the size, then shrink: smooth edges
HN = "/System/Library/Fonts/HelveticaNeue.ttc"


def font(size, style):
    return ImageFont.truetype(HN, size * S, index={"regular": 0, "bold": 1, "medium": 10}[style])


def px(v):
    return int(v * S)


img = Image.new("RGB", (W * S, H * S))
# Brand gradient, left to right: #6f42c1 -> #6610f2
a, b = (0x6F, 0x42, 0xC1), (0x66, 0x10, 0xF2)
grad = Image.new("RGB", (W * S, 1))
for x in range(W * S):
    t = x / (W * S - 1)
    grad.putpixel((x, 0), tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3)))
img.paste(grad.resize((W * S, H * S)))
d = ImageDraw.Draw(img)

# Logo: the black-on-white butterfly turned into white on the gradient
logo = Image.open(LOGO).convert("L").resize((px(84), px(84)), Image.LANCZOS)
mask = ImageChops.invert(logo)
img.paste((255, 255, 255), (px(72), px(150)), mask)

d.text((px(170), px(156)), "Job Catcher", font=font(68, "bold"), fill="white")
d.text((px(72), px(270)), "One search across job sites.", font=font(36, "medium"), fill="white")
d.text((px(72), px(316)), "Every result ranked", font=font(36, "medium"), fill="white")
d.text((px(72), px(362)), "against your CV.", font=font(36, "medium"), fill="white")

# Tag: free, private, open source
tag = "FREE  ·  PRIVATE  ·  OPEN SOURCE"
tf = font(18, "bold")
tw = d.textlength(tag, font=tf)
overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
od = ImageDraw.Draw(overlay)
od.rounded_rectangle((px(72), px(440), px(72) + tw + px(40), px(482)), radius=px(21), fill=(255, 255, 255, 40))
img.paste(Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB"))
d = ImageDraw.Draw(img)
d.text((px(92), px(450)), tag, font=tf, fill="white")

# Right: the results panel, three cards with their match tags
panel = (px(640), px(70), px(1130), px(560))
shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
ImageDraw.Draw(shadow).rounded_rectangle(
    (panel[0], panel[1] + px(14), panel[2], panel[3] + px(14)), radius=px(20), fill=(30, 0, 80, 90)
)
shadow = shadow.filter(ImageFilter.GaussianBlur(px(18)))
img.paste(Image.alpha_composite(img.convert("RGBA"), shadow).convert("RGB"))
d = ImageDraw.Draw(img)
d.rounded_rectangle(panel, radius=px(20), fill="white")
d.text((px(672), px(96)), "24 jobs", font=font(24, "bold"), fill="#212529")
d.text((px(672), px(128)), "Data Analyst +1 · Germany", font=font(16, "regular"), fill="#6c757d")
d.line((px(672), px(158), px(1098), px(158)), fill="#e9ecef", width=px(1.5))

cards = [
    ("Senior Data Analyst", "High match", "#e3f4e8", "#1b6e30"),
    ("BI Analyst", "High match", "#e3f4e8", "#1b6e30"),
    ("Analytics Engineer", "Mid match", "#e5efff", "#0a53be"),
]
y = 176
for title, tier, bg, fg in cards:
    d.rounded_rectangle(
        (px(672), px(y), px(1098), px(y + 112)), radius=px(12), fill="white", outline="#e9ecef", width=px(1.5)
    )
    d.text((px(692), px(y + 18)), title, font=font(20, "bold"), fill="#212529")
    bf = font(14, "bold")
    bw = d.textlength(tier, font=bf)
    d.rounded_rectangle((px(1078) - bw - px(24), px(y + 16), px(1078), px(y + 44)), radius=px(14), fill=bg)
    d.text((px(1078) - bw - px(12), px(y + 21)), tier, font=bf, fill=fg)
    d.rounded_rectangle((px(692), px(y + 54), px(880), px(y + 66)), radius=px(6), fill="#f1f3f5")
    x0 = px(692)
    for word in ("sql", "python"):
        cf = font(13, "medium")
        cw = d.textlength(word, font=cf)
        d.rounded_rectangle(
            (x0, px(y + 78), x0 + cw + px(22), px(y + 100)),
            radius=px(11),
            fill="#f1eafe",
            outline="#e0d2fb",
            width=px(1),
        )
        d.text((x0 + px(11), px(y + 81)), word, font=cf, fill="#520dc2")
        x0 += cw + px(30)
    y += 126

img.resize((W, H), Image.LANCZOS).save(OUT, optimize=True)
print("saved", OUT)
