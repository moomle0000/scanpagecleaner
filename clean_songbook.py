import os
import glob
import cv2
import numpy as np

# ===== الإعدادات =====
IN_DIR = r"E:\share\Scans\book mr juss\mr juss music Combined"
OUT_DIR = r"E:\share\Scans\book mr juss\clean_fixed"

# يجرّب أولاً على الصورتين (1 و 18)
# بعد التأكد من النتيجة، غيّر السطر إلى: TEST_INDICES = None
TEST_INDICES = None

PADDING = 35          # هامش أبيض مريح حول المحتوى بعد القص
LOW_CUT = 65          # ارفعه (مثلاً 85) لتغميق النص الأسود أكثر
HIGH_CUT = 225        # قلّله (مثلاً 210) لتبييض الخلفية أكثر
MAX_SPECK_AREA = 4    # إزالة الغبار الصغير جداً (اجعله 0 لإيقافه تماماً)
DESKEW = True         # تعديل الميلان الطفيف تلقائياً
DO_CROP = True        # قص الفراغات الزائدة خارج المحتوى
# =====================

os.makedirs(OUT_DIR, exist_ok=True)


def remove_scanner_edges(gray):
    """مسح الأشرطة الداكنة المتصلة بحواف السكانر فقط دون قطع الجداول أو النص."""
    h, w = gray.shape
    out = gray.copy()

    # الحواف العمودية (يسار ويمين) ضمن أول 6% من العرض
    max_x = max(1, int(w * 0.06))
    for side in ("left", "right"):
        dark_cols = []
        for i in range(max_x):
            x = i if side == "left" else (w - 1 - i)
            col = out[:, x]
            # شريط السكانر يكون أكثر من 30% من طوله رمادياً/داكناً
            if np.mean(col < 225) > 0.30:
                dark_cols.append(x)
            else:
                if len(dark_cols) > 0 or i >= 3:
                    break
        if 0 < len(dark_cols) < max_x:
            for x in dark_cols:
                out[:, x] = 255

    # الحواف الأفقية (أعلى وأسفل) ضمن أول 4% من الارتفاع
    max_y = max(1, int(h * 0.04))
    for side in ("top", "bottom"):
        dark_rows = []
        for i in range(max_y):
            y = i if side == "top" else (h - 1 - i)
            row = out[y, :]
            if np.mean(row < 225) > 0.30:
                dark_rows.append(y)
            else:
                if len(dark_rows) > 0 or i >= 3:
                    break
        if 0 < len(dark_rows) < max_y:
            for y in dark_rows:
                out[y, :] = 255

    # مسح أي أشرطة طويلة ورفيعة ملامسة للحافة الخارجية تماماً
    mask = (out < 230).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num > 1:
        xs = stats[1:, cv2.CC_STAT_LEFT]
        ys = stats[1:, cv2.CC_STAT_TOP]
        cws = stats[1:, cv2.CC_STAT_WIDTH]
        chs = stats[1:, cv2.CC_STAT_HEIGHT]
        touches_lr = ((xs == 0) | (xs + cws == w)) & (cws < int(w * 0.07)) & (chs > int(h * 0.12))
        touches_tb = ((ys == 0) | (ys + chs == h)) & (chs < int(h * 0.05)) & (cws > int(w * 0.15))
        remove = np.zeros(num, dtype=bool)
        remove[1:] = touches_lr | touches_tb
        out[remove[labels]] = 255

    return out


def deskew_image(gray):
    """تعديل الميلان الطفيف بالاعتماد على الخطوط الأفقية الطويلة."""
    h, w = gray.shape
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    k_w = max(25, w // 35)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 1))
    merged = cv2.dilate(bw, kernel, iterations=1)

    edges = cv2.Canny(merged, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 1800,
        threshold=100,
        minLineLength=max(80, w // 4),
        maxLineGap=max(10, w // 50),
    )
    if lines is None or len(lines) == 0:
        return gray, 0.0

    angles = []
    for line in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = line
        if x2 < x1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        dx, dy = float(x2 - x1), float(y2 - y1)
        if dx == 0:
            continue
        ang = np.degrees(np.arctan2(dy, dx))
        if -4.0 <= ang <= 4.0:
            angles.append(ang)

    if len(angles) < 5:
        return gray, 0.0

    angle = float(np.median(angles))
    if abs(angle) < 0.15:
        return gray, 0.0

    rot_mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(
        gray,
        rot_mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    return rotated, angle


def clean_background(gray, low_cut=65, high_cut=225):
    """إزالة الظلال وتبييض الخلفية مع الحفاظ على العناوين السوداء والنص الأبيض داخلها."""
    h, w = gray.shape
    scale = min(1.0, 400.0 / max(1, w))
    small = cv2.resize(
        gray,
        (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    dilated = cv2.dilate(small, np.ones((15, 15), np.uint8))
    bg_small = cv2.medianBlur(dilated, 25)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    bg = np.clip(bg, 1, 255).astype(np.uint8)

    norm = cv2.divide(gray, bg, scale=255)
    out = (norm.astype(np.float32) - low_cut) * (255.0 / max(1.0, high_cut - low_cut))
    return np.clip(out, 0, 255).astype(np.uint8)


def remove_specks(gray, max_area=4):
    """إزالة الشوائب السوداء الصغيرة جداً."""
    if max_area <= 0:
        return gray
    out = gray.copy()
    mask = (out < 210).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        return out
    areas = stats[:, cv2.CC_STAT_AREA]
    remove = np.zeros(num, dtype=bool)
    remove[1:] = areas[1:] <= max_area
    out[remove[labels]] = 255
    return out


def crop_to_content(gray, padding=35):
    """قص الفراغات البيضاء خارج المحتوى مع ترك هامش أمان."""
    h, w = gray.shape
    mask = (gray < 210).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        return gray
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = np.zeros(num, dtype=np.uint8)
    keep[1:] = (areas[1:] >= 10).astype(np.uint8)
    content_mask = keep[labels]

    coords = cv2.findNonZero(content_mask)
    if coords is None:
        return gray

    x, y, bw, bh = cv2.boundingRect(coords)
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(w, x + bw + padding)
    y2 = min(h, y + bh + padding)
    return gray[y1:y2, x1:x2]


def process_all():
    exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
    files = sorted(
        f for f in glob.glob(os.path.join(IN_DIR, "*"))
        if f.lower().endswith(exts)
    )

    if not files:
        print(f"لم يتم العثور على صور داخل: {IN_DIR}")
        return

    if TEST_INDICES is not None:
        targets = [files[i] for i in TEST_INDICES if i < len(files)]
    else:
        targets = files

    for path in targets:
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"تعذّرت قراءة الصورة: {os.path.basename(path)}")
            continue

        result = remove_scanner_edges(img)
        angle = 0.0
        if DESKEW:
            result, angle = deskew_image(result)
        result = clean_background(result, LOW_CUT, HIGH_CUT)
        result = remove_specks(result, MAX_SPECK_AREA)
        if DO_CROP:
            result = crop_to_content(result, PADDING)

        out_name = os.path.splitext(os.path.basename(path))[0] + ".png"
        out_path = os.path.join(OUT_DIR, out_name)
        ok, buf = cv2.imencode(".png", result)
        if ok:
            buf.tofile(out_path)
            print(f"تمت المعالجة: {out_name} (زاوية التصحيح: {angle:.2f}°)")
        else:
            print(f"فشل حفظ الصورة: {out_name}")

    print(f"\nانتهى! تجد الصور في: {OUT_DIR}")


if __name__ == "__main__":
    process_all()