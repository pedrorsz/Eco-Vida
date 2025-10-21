from PIL import Image, ImageDraw, ImageFont
import io
import base64

def draw_boxes(pil_img, detections, names=None):
    img = pil_img.copy()
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for d in detections:
        x1, y1, x2, y2 = d['bbox']
        label = d['label']
        conf = d.get('confidence', 0.0)
        text = f"{label} {conf:.2f}"

        # retângulo da caixa
        draw.rectangle(((x1, y1), (x2, y2)), outline='green', width=3)

        # medir o texto (Pillow 9/10+): usar textbbox como fallback seguro
        if font is not None:
            try:
                # textbbox retorna (left, top, right, bottom)
                tb = draw.textbbox((x1, y1), text, font=font)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]
            except Exception:
                # fallback: tamanho aproximado
                tw, th = len(text) * 6, 10
        else:
            tw, th = len(text) * 6, 10

        # background do rótulo acima da caixa
        pad = 4
        draw.rectangle(((x1, y1 - th - pad), (x1 + tw + pad, y1)), fill='green')
        draw.text((x1 + 2, y1 - th - 2), text, fill='black', font=font)

    return img

def read_imagefile(contents: bytes) -> Image.Image:
    return Image.open(io.BytesIO(contents)).convert('RGB')

def encode_image_to_base64(pil_img):
    buf = io.BytesIO()
    pil_img.save(buf, format='JPEG')
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode('utf-8')
