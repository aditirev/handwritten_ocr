#!/usr/bin/env python3
"""
segment_and_predict.py

Usage:
    python src/segment_and_predict.py --image path/to/image.jpg
"""

import os
import argparse
import json
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image

# Pillow resampling fallback
try:
    Resampling = Image.Resampling  # Pillow >= 9
    LANCZOS = Resampling.LANCZOS
except Exception:
    LANCZOS = Image.LANCZOS

# ---------------- Config ----------------
MODEL_PATH = os.path.join('models', 'final_robust_digit_cnn.h5')
DEBUG_OUT = "debug_out"
CROPS_OUT = os.path.join(DEBUG_OUT, "crops")

# ---------------- Utilities ----------------
def read_color_and_gray(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray, img

def adaptive_binarize_auto(gray, blocksize=31, C=10):
    """
    Robust adaptive threshold:
     - gentle blur
     - adaptive threshold with smaller block for small images
     - ensure background ~=255 and ink == 0
     - small opening to remove specks
    """
    if gray is None:
        raise ValueError("gray is None")
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    block = 21 if min(gray.shape[:2]) < 200 else blocksize
    try:
        th = cv2.adaptiveThreshold(blur, 255,
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, block, 9)
    except Exception:
        th = cv2.adaptiveThreshold(blur, 255,
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, blocksize, 9)
    # Prefer background ~255, ink ~0
    if np.mean(th) < 127:
        th = 255 - th
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)
    return th

def remove_horizontal_lines(binimg, kernel_len=None):
    """
    Only remove long continuous horizontal lines (ruled-paper) and avoid erasing digit strokes.
    """
    h, w = binimg.shape
    if kernel_len is None:
        kernel_len = max(25, w // 24)
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_len, 1))
    detect = cv2.morphologyEx(binimg, cv2.MORPH_OPEN, horiz_kernel, iterations=1)
    # small dilation to ensure we remove only continuous spans
    detect2 = cv2.dilate(detect, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)), iterations=1)
    cleaned = cv2.subtract(binimg, detect2)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.medianBlur(cleaned, 3)
    return cleaned

def find_candidate_boxes(binimg):
    """Find contours and turn them into bounding boxes."""
    # ensure ink is 0 and background 255 (we expect that)
    # Invert to find white foreground for contours detection easier
    inv = 255 - binimg
    # small close to join nearby ink fragments
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    closed = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, kernel, iterations=1)
    # dilate a bit to make boxes more robust
    dil = cv2.dilate(closed, kernel, iterations=1)
    contours, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x,y,w,h = cv2.boundingRect(c)
        boxes.append((x,y,w,h))
    return boxes

def filter_boxes(boxes, image_shape, min_area_factor=0.00008, max_h_ratio=0.98):
    """
    Relaxed area filtering so small digits aren't thrown away.
    """
    h, w = image_shape[:2]
    min_area = max(16, int(w * h * min_area_factor))
    filtered = []
    for (x, y, ww, hh) in boxes:
        a = ww * hh
        if a < min_area:
            # allow small-ish boxes if they look like a digit
            if ww > 6 and hh > 6:
                pass
            else:
                continue
        if hh > h * max_h_ratio and ww < w * 0.03:
            continue
        filtered.append((x, y, ww, hh))
    return filtered

def iou(a,b):
    xA = max(a[0], b[0]); yA = max(a[1], b[1])
    xB = min(a[0]+a[2], b[0]+b[2]); yB = min(a[1]+a[3], b[1]+b[3])
    interW = max(0, xB-xA); interH = max(0, yB-yA)
    inter = interW*interH
    union = a[2]*a[3] + b[2]*b[3] - inter
    return inter/union if union>0 else 0.0

def merge_boxes(boxes, iou_thresh=0.18, dist_thresh=24):
    """Merge overlapping / nearby boxes (same logic as you had but robust)."""
    if not boxes:
        return []
    boxes = [list(b) for b in boxes]
    boxes = sorted(boxes, key=lambda b: (b[0], b[1]))
    merged = []
    used = [False]*len(boxes)
    for i,a in enumerate(boxes):
        if used[i]: continue
        x1,y1,w1,h1 = a
        xa2, ya2 = x1+w1, y1+h1
        for j in range(i+1, len(boxes)):
            if used[j]: continue
            b = boxes[j]
            if iou(a,b) > iou_thresh:
                x1 = min(x1, b[0]); y1 = min(y1, b[1])
                xa2 = max(xa2, b[0]+b[2]); ya2 = max(ya2, b[1]+b[3])
                used[j] = True
            else:
                cx_a, cy_a = a[0]+a[2]/2, a[1]+a[3]/2
                cx_b, cy_b = b[0]+b[2]/2, b[1]+b[3]/2
                if np.hypot(cx_a-cx_b, cy_a-cy_b) < dist_thresh:
                    x1 = min(x1, b[0]); y1 = min(y1, b[1])
                    xa2 = max(xa2, b[0]+b[2]); ya2 = max(ya2, b[1]+b[3])
                    used[j] = True
        merged.append((int(x1), int(y1), int(xa2-x1), int(ya2-y1)))
    merged = sorted(merged, key=lambda b: (b[0], b[1]))
    return merged

def split_wide_box_vproj(gray, bbox, min_split_gap=6, smooth_win=9, valley_thresh=0.12):
    """
    Vertical-projection splitting with a fallback to connected-component vertical gaps.
    """
    x, y, w, h = bbox
    crop = gray[y:y+h, x:x+w]
    if crop.size == 0:
        return [(x, y, w, h)]
    _, th = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if th.mean() < 127:
        th = 255 - th
    col_sum = (th == 0).sum(axis=0).astype(np.float32)
    if col_sum.max() < 1:
        return [(x, y, w, h)]

    kernel = np.ones(smooth_win) / smooth_win
    col_smooth = np.convolve(col_sum, kernel, mode='same')
    norm = col_smooth / (col_smooth.max() + 1e-9)
    valleys = np.where(norm < valley_thresh)[0]

    if len(valleys) == 0:
        zeros = np.where(col_sum == 0)[0]
        if zeros.size == 0:
            return [(x, y, w, h)]
        groups = np.split(zeros, np.where(np.diff(zeros) > 1)[0] + 1)
        split_cols = [int(g.mean()) for g in groups if len(g) > min_split_gap]
        split_cols = [c for c in split_cols if c > min_split_gap and c < (w - min_split_gap)]
    else:
        groups = np.split(valleys, np.where(np.diff(valleys) > 1)[0] + 1)
        split_cols = [int(g.mean()) for g in groups if len(g) > 1]

    if not split_cols:
        return [(x, y, w, h)]

    xs = [0] + split_cols + [w]
    out_boxes = []
    for i in range(len(xs) - 1):
        sx = xs[i]; ex = xs[i + 1]
        if (ex - sx) < 8:
            continue
        out_boxes.append((x + sx, y, ex - sx, h))
    return out_boxes if out_boxes else [(x, y, w, h)]

def save_debug_image(binimg_gray, boxes, out_path, orig_color=None):
    # draw boxes on color bg for debugging
    if binimg_gray is None:
        canvas = np.zeros((100,100,3), dtype=np.uint8)
    else:
        canvas = cv2.cvtColor(binimg_gray, cv2.COLOR_GRAY2BGR)
    for i,(x,y,w,h) in enumerate(boxes):
        cv2.rectangle(canvas, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(canvas, str(i), (x, max(12,y-4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    if orig_color is not None:
        try:
            alpha = 0.25
            combined = cv2.addWeighted(orig_color, alpha, canvas, 1-alpha, 0)
            cv2.imwrite(out_path, combined)
            return
        except Exception:
            pass
    cv2.imwrite(out_path, canvas)

# ---------------- Preprocess for model (improved) ----------------
def preprocess_for_model(crop_gray, target_size=28, pad=10):
    crop = crop_gray.copy().astype('uint8')
    # small close to connect strokes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2,2))
    crop = cv2.morphologyEx(crop, cv2.MORPH_CLOSE, kernel, iterations=1)
    _, th = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if th.mean() < 127:
        th = 255 - th
    ys, xs = np.where(th < 255)
    if len(xs)==0 or len(ys)==0:
        h,w = crop.shape
        new_w = w + pad*2; new_h = h + pad*2
        canvas = 255 * np.ones((new_h, new_w), dtype='uint8')
        canvas[pad:pad+h, pad:pad+w] = crop
    else:
        x0,x1 = xs.min(), xs.max()
        y0,y1 = ys.min(), ys.max()
        x0 = max(0, x0 - pad); x1 = min(crop.shape[1]-1, x1 + pad)
        y0 = max(0, y0 - pad); y1 = min(crop.shape[0]-1, y1 + pad)
        canvas = 255 * np.ones((y1-y0+1, x1-x0+1), dtype='uint8')
        canvas[:, :] = crop[y0:y1+1, x0:x1+1]
    # pad to square
    h,w = canvas.shape
    size = max(h,w)
    square = 255 * np.ones((size,size), dtype='uint8')
    yoff = (size-h)//2; xoff = (size-w)//2
    square[yoff:yoff+h, xoff:xoff+w] = canvas
    # deskew via moments (optional)
    try:
        m = cv2.moments(255 - square)
        mu02 = m.get('mu02', 0.0)
        if abs(mu02) > 1e-2:
            skew = m.get('mu11', 0.0) / (mu02 + 1e-9)
            M = np.float32([[1, skew, -0.5*size*skew],[0,1,0]])
            square = cv2.warpAffine(square, M, (size, size), flags=cv2.INTER_LINEAR, borderValue=255)
    except Exception:
        pass
    # high-quality resize via Pillow
    pil = Image.fromarray(square).convert('L')
    pil = pil.resize((target_size, target_size), resample=LANCZOS)
    arr = np.array(pil).astype('float32')
    arr = 255.0 - arr
    arr = arr / 255.0
    arr = arr.reshape(1, target_size, target_size, 1)
    return arr

# ---------------- Test-time augmentation (TTA) ----------------
def get_tta_variants(crop_gray, target_size=28, pad=10):
    variants = []
    variants.append(preprocess_for_model(crop_gray, target_size=target_size, pad=pad))
    # small rotations
    for angle in (-8, -4, 4, 8):
        pil = Image.fromarray(crop_gray)
        try:
            r = pil.rotate(angle, fillcolor=255, resample=Image.BILINEAR)
        except TypeError:
            r = pil.rotate(angle, resample=Image.BILINEAR)
        arr = np.array(r)
        variants.append(preprocess_for_model(arr, target_size=target_size, pad=pad))
    # morphological variants
    for k in (1,2):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k,k))
        variants.append(preprocess_for_model(cv2.dilate(crop_gray, kernel, iterations=1)))
        variants.append(preprocess_for_model(cv2.erode(crop_gray, kernel, iterations=1)))
    return variants

def predict_with_tta(model, crop_gray):
    variants = get_tta_variants(crop_gray)
    probs_list = [model.predict(v, verbose=0)[0] for v in variants]
    probs = np.stack(probs_list, axis=0)
    mean = probs.mean(axis=0)
    best_idx = probs.max(axis=1).argmax()
    best = probs[best_idx]
    return mean, best

# ---------------- Segmentation + predict pipeline ----------------
def segment_digits(gray, orig_color=None):
    # start segmentation with robust binarization and debug dumps
    os.makedirs(DEBUG_OUT, exist_ok=True)
    base = "image"
    try:
        # try to use orig_color filename when available
        if orig_color is not None and isinstance(orig_color, np.ndarray):
            base = "input"
    except Exception:
        pass

    bin_initial = adaptive_binarize_auto(gray, blocksize=31, C=10)
    try:
        cv2.imwrite(os.path.join(DEBUG_OUT, f"{base}_bin_initial.png"), bin_initial)
    except Exception:
        pass

    cleaned = remove_horizontal_lines(bin_initial, kernel_len=max(25, gray.shape[1] // 24))
    try:
        cv2.imwrite(os.path.join(DEBUG_OUT, f"{base}_bin_cleaned.png"), cleaned)
    except Exception:
        pass

    # small opening/closing as before
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=1)

    # find contours on a slightly processed image for robust boxes
    boxes = find_candidate_boxes(cleaned)
    # save contour debug before filtering/merging
    try:
        save_debug_image(cleaned, boxes, os.path.join(DEBUG_OUT, f"{base}_contours.png"), orig_color=orig_color)
    except Exception:
        pass

    if not boxes:
        return [], cleaned

    # use relaxed filtering
    boxes = filter_boxes(boxes, gray.shape, min_area_factor=0.00008)
    boxes = merge_boxes(boxes, iou_thresh=0.12, dist_thresh=24)

    final = []
    for b in boxes:
        x, y, w, h = b
        if (w > 1.6 * h) and (w > 40):
            parts = split_wide_box_vproj(gray, b, min_split_gap=6, smooth_win=9, valley_thresh=0.14)
            final.extend(parts)
        else:
            final.append(b)
    final = sorted(final, key=lambda b: (b[1], b[0]))
    # save final boxes debug
    try:
        save_debug_image(cleaned, final, os.path.join(DEBUG_OUT, f"{base}_boxes_final.png"), orig_color=orig_color)
    except Exception:
        pass
    return final, cleaned

def group_into_rows(boxes, row_tol=30):
    if not boxes: return []
    centers = [(b, b[1]+b[3]/2) for b in boxes]
    centers = sorted(centers, key=lambda t: t[1])
    rows = []
    cur_row = [centers[0][0]]
    cur_y = centers[0][1]
    for b, cy in centers[1:]:
        if abs(cy - cur_y) <= row_tol:
            cur_row.append(b)
            cur_y = (cur_y*(len(cur_row)-1) + cy) / len(cur_row)
        else:
            rows.append(sorted(cur_row, key=lambda bb: bb[0]))
            cur_row = [b]
            cur_y = cy
    rows.append(sorted(cur_row, key=lambda bb: bb[0]))
    return rows

def predict_on_image(model, image_path, save_crops=True):
    gray, orig_color = read_color_and_gray(image_path)
    boxes, binimg = segment_digits(gray, orig_color)
    os.makedirs(DEBUG_OUT, exist_ok=True)
    os.makedirs(CROPS_OUT, exist_ok=True)

    # save final bin image right after segmentation (helpful if segment_digits internal names differ)
    try:
        cv2.imwrite(os.path.join(DEBUG_OUT, os.path.basename(image_path) + "_bin_final.png"), binimg)
    except Exception:
        pass

    debug_path = os.path.join(DEBUG_OUT, os.path.basename(image_path) + "_boxes.png")
    save_debug_image(binimg, boxes, debug_path, orig_color=orig_color)

    boxes_used = []
    preds = []
    probs_all = []

    for i,(x,y,w,h) in enumerate(boxes):
        pad = int(round(0.12 * max(w,h)))
        x0 = max(0, x-pad); y0 = max(0, y-pad)
        x1 = min(gray.shape[1], x+w+pad); y1 = min(gray.shape[0], y+h+pad)
        crop = gray[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        mean_probs, best_probs = predict_with_tta(model, crop)
        probs = mean_probs
        pred = int(np.argmax(probs))
        boxes_used.append((x0,y0,x1-x0,y1-y0))
        preds.append(str(pred))
        probs_all.append([float(p) for p in probs])
        if save_crops:
            fname = f"{os.path.basename(image_path)}crop{i}{pred}.png"
            path = os.path.join(CROPS_OUT, fname)
            try:
                cv2.imwrite(path, crop)
            except Exception:
                pass

    # join boxes into rows
    rows = []
    if boxes_used:
        grouped = group_into_rows(boxes_used, row_tol=max(10, gray.shape[0]//20))
        for row in grouped:
            row_sorted = sorted(row, key=lambda b: b[0])
            s = ""
            for b in row_sorted:
                try:
                    idx = boxes_used.index(b)
                    s += preds[idx]
                except ValueError:
                    # fallback: try match by iou
                    found = None
                    for j,bb in enumerate(boxes_used):
                        if iou((b[0],b[1],b[2],b[3]), bb) > 0.4:
                            found = j; break
                    if found is not None:
                        s += preds[found]
            rows.append(s)
    if not rows and preds:
        order = sorted(range(len(boxes_used)), key=lambda i: boxes_used[i][0])
        rows = ["".join([preds[i] for i in order])]

    return {
        "file": image_path,
        "boxes_count": len(boxes_used),
        "rows": rows,
        "boxes": boxes_used,
        "probs": probs_all,
        "debug_image": debug_path
    }

# ---------------- CLI entrypoint ----------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', '-i', required=True, help="Path to image file")
    parser.add_argument('--model', '-m', default=MODEL_PATH, help="Path to .h5 model")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(json.dumps({"error": "model not found", "model_path": args.model}, indent=2))
        return

    model = load_model(args.model)
    out = predict_on_image(model, args.image, save_crops=True)
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()