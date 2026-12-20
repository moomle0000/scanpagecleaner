import os
import glob
import cv2
import numpy as np

# ===== الإعدادات =====
IN_DIR = r"E:\share\Scans\book mr juss\mr juss music Combined"
OUT_DIR = r"E:\share\Scans\book mr juss\clean_fixed_test"

# يجرّب أولاً على الصفحات الثلاث التي أرسلتها (1 و 18 و 31)
# بعد التأكد من النتيجة، غيّر السطر إلى: TEST_INDICES = None
TEST_INDICES = None

PADDING = 35          # هامش أبيض مريح حول المحتوى بعد القص
LOW_CUT = 65          # ارفعه (مثلاً 85) لتغميق النص الأسود أكثر
HIGH_CUT = 225        # قلّله (مثلاً 210) لتبييض الخلفية أكثر
MAX_SPECK_AREA = 6    # إزالة الغبار الصغير جداً (ارفعه لـ 10 إن بقيت نقاط، أو 0 لإيقافه)
EDGE_ZONE_X = 0.14    # نطاق فحص أشرطة السكانر الجانبية (14% من كل طرف)
EDGE_ZONE_Y = 0.035   # نطاق فحص الخطوط الرقيقة أعلى وأسفل الصفحة (3.5%)
DESKEW = True         # تعديل الميلان الطفيف تلقائياً
DO_CROP = True        # قص الفراغات الزائدة خارج المحتوى
# =====================

os.makedirs(OUT_DIR, exist_ok=True)


def remove_scanner_edges(gray, thresh=235):
    """إزالة أشرطة وخطوط السكانر الجانبية والأفقية حتى لو لم تلامس حافة الصورة."""
    h, w = gray.shape
    out = gray.copy()
    max_x = max(1, int(w * EDGE_ZONE_X))
    max_y = max(1, int(h * EDGE_ZONE_Y))

    # --- المرحلة 1: مسح الأجزاء المنفصلة ثنائياً (2D) داخل نطاق الحواف ---
    mask = (out < thresh).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num > 1:
        xs = stats[1:, cv2.CC_STAT_LEFT]
        ys = stats[1:, cv2.CC_STAT_TOP]
        cws = stats[1:, cv2.CC_STAT_WIDTH]
        chs = stats[1:, cv2.CC_STAT_HEIGHT]

        # أشرطة/خطوط عمودية معزولة تماماً داخل النطاق الجانبي (يمين أو يسار)
        isolated_left = (xs + cws <= max_x) & (cws <= int(w * 0.09)) & (chs >= int(h * 0.10))
        isolated_right = (xs >= w - max_x) & (cws <= int(w * 0.09)) & (chs >= int(h * 0.10))

        # أشرطة ملامسة للحافة الخارجية تماماً
        touches_lr = ((xs <= 2) | (xs + cws >= w - 2)) & (cws <= int(w * 0.10)) & (chs >= int(h * 0.08))

        # خطوط أفقية رفيعة وطويلة أعلى أو أسفل الصفحة (لا تمس العنوان العريض ولا رقم الصفحة)
        thin_horiz_tb = (
            ((ys + chs <= max_y) | (ys >= h - max_y))
            & (chs <= max(6, int(h * 0.015)))
            & (cws >= int(w * 0.12))
        )

        remove = np.zeros(num, dtype=bool)
        remove[1:] = isolated_left | isolated_right | touches_lr | thin_horiz_tb
        out[remove[labels]] = 255

    # --- المرحلة 2: مسح الأشرطة والخطوط المتقطعة المفصولة بفراغ أبيض ---
    mask = (out < thresh).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        return out

    col_dark = np.mean(out < thresh, axis=0)
    is_white = col_dark < 0.015
    gutter_needed = max(3, int(w * 0.003))

    for side in ("left", "right"):
        i = 0
        while i < max_x:
            idx = (lambda k: k) if side == "left" else (lambda k: w - 1 - k)
            # تخطّي الفراغ الأبيض الخارجي (السبب الذي أفشل النسخة السابقة)
            while i < max_x and is_white[idx(i)]:
                i += 1
            if i >= max_x:
                break

            start = i
            g = 0
            found_gutter = False
            while i < max_x:
                if is_white[idx(i)]:
                    g += 1
                    if g >= gutter_needed:
                        found_gutter = True
                        break
                else:
                    g = 0
                i += 1

            # إذا لم يوجد فراغ أبيض قبل حد 14% فهذا محتوى متصل بالصفحة (توقّف ولا تمسحه)
            if not found_gutter:
                break

            end = i - g + 1
            block_cols = [idx(k) for k in range(start, end)]
            if not block_cols:
                continue

            block = out[:, block_cols]
            bw = len(block_cols)
            row_active = np.min(block, axis=1) < thresh
            v_coverage = float(np.mean(row_active))
            max_col_dark = float(np.max(col_dark[block_cols]))

            # تجاهل نقاط الغبار المنفردة في الهامش الخارجي واستمر بالبحث للداخل
            if v_coverage < 0.05 and max_col_dark < 0.05 and bw <= max(8, int(w * 0.01)):
                continue

            # حماية ثنائية الأبعاد: لا تمسح أي عمود يتصل بالجدول أو النص الداخلي
            block_labels = np.unique(labels[:, block_cols])
            block_labels = block_labels[block_labels > 0]
            if len(block_labels) == 0:
                continue

            bx = stats[block_labels, cv2.CC_STAT_LEFT]
            bw_c = stats[block_labels, cv2.CC_STAT_WIDTH]
            bh_c = stats[block_labels, cv2.CC_STAT_HEIGHT]

            if side == "left":
                connects_to_page = bool(np.any((bx + bw_c) > (max_x + 2)))
            else:
                connects_to_page = bool(np.any(bx < (w - max_x - 2)))

            if connects_to_page:
                break

            max_comp_h = int(np.max(bh_c))
            is_bar = (
                v_coverage >= 0.25
                and max_col_dark >= 0.18
                and (max_comp_h >= int(h * 0.08) or max_col_dark >= 0.30)
            )
            is_thin_edge_line = (
                start < int(w * 0.04)
                and bw <= int(w * 0.04)
                and v_coverage >= 0.15
                and max_comp_h >= int(h * 0.05)
            )

            if is_bar or is_thin_edge_line:
                out[:, block_cols] = 255
            else:
                break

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


def remove_specks(gray, max_area=6):
    """إزالة الشوائب السوداء الصغيرة جداً."""
    if max_area <= 0:
        return gray
    out = gray.copy()
    mask = (out < 215).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        return out
    areas = stats[:, cv2.CC_STAT_AREA]
    remove = np.zeros(num, dtype=bool)
    remove[1:] = areas[1:] <= max_area
    out[remove[labels]] = 255
    return out


def crop_to_content(gray, padding=35):
    """قص الفراغات البيضاء خارج المحتوى مع تجاهل الشوائب المتبقية في الزوايا."""
    h, w = gray.shape
    mask = (gray < 215).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        return gray
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = np.zeros(num, dtype=np.uint8)
    keep[1:] = (areas[1:] >= 20).astype(np.uint8)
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

        angle = 0.0
        result = img
        if DESKEW:
            result, angle = deskew_image(result)

        # مسح الأشرطة قبل تنظيف الخلفية
        result = remove_scanner_edges(result, thresh=235)
        result = clean_background(result, LOW_CUT, HIGH_CUT)
        # مرور ثانٍ سريع لمسح أي ظل باهت أبرزته خطوة رفع التباين
        result = remove_scanner_edges(result, thresh=225)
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