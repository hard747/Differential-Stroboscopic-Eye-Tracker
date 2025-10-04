#!/usr/bin/env python3
"""
procesamientos_video_goodfeatures.py
Versión robusta: usa cv2.goodFeaturesToTrack como ayuda para encontrar glints cercanos en pupila oscura.
Controles:
  p: pausa/reanudar, n: avanzar 1 frame cuando pausado, d: toggle overlays, m: toggle clicks visual, q: salir
Click izquierdo: añade a buffer FIFO (max 3 para oscuro, max 2 para brillante). Imprime CLICK FRAME N: COORDENADAS: (x,y)
"""
import os
import argparse
import collections
from collections import deque
import math
import cv2
import numpy as np
from scipy.optimize import least_squares

# ---------- Parámetros ----------
MIN_BRIGHT_PIXEL_VALUE = 200
MIN_PIXEL_COUNT_FOR_CLEAR_PUPIL = 40

GLINT_BRIGHTNESS_THRESHOLD_PERCENTAGE_DARK_PUPIL = 0.85
GLINT_BRIGHTNESS_THRESHOLD_PERCENTAGE_BRIGHT_PUPIL = 0.90
GLINT_MIN_AREA = 2
GLINT_MAX_AREA = 200
GLINT_CIRCULARITY_THRESHOLD = 0.60

GLINT_RADIUS_DARK = 2
GLINT_RADIUS_BRIGHT = 3
PUPIL_CENTER_RADIUS = 3
PUPIL_CIRCLE_THICKNESS = 2

# ---------- Util: Circle fitter ----------
class CircleFitter:
    @staticmethod
    def fit_circle(points):
        if points is None or len(points) < 3:
            return None
        x = points[:, 0].astype(float)
        y = points[:, 1].astype(float)

        def residuals(params, x_data, y_data):
            cx, cy, r = params
            return np.sqrt((x_data - cx) ** 2 + (y_data - cy) ** 2) - r

        cx0 = x.mean()
        cy0 = y.mean()
        r0 = np.mean(np.sqrt((x - cx0) ** 2 + (y - cy0) ** 2))
        try:
            res = least_squares(residuals, [cx0, cy0, r0], args=(x, y), bounds=([0, 0, 1], np.inf), xtol=1e-3)
            cx, cy, r = res.x
            return (float(cx), float(cy), float(r))
        except Exception:
            return None

# ---------- Clasificador pupila ----------
class PupilTypeClassifier:
    @staticmethod
    def classify_by_bright_pixels(img_gray, min_bright_val, min_pixel_count):
        if img_gray is None:
            return 'desconhecido', {}
        hist = cv2.calcHist([img_gray], [0], None, [256], [0, 256])
        bright_pixel_count = int(np.sum(hist[min_bright_val:256]))
        metrics = {'bright_pixel_count': bright_pixel_count}
        if bright_pixel_count >= min_pixel_count:
            return 'brilhante', metrics
        else:
            return 'escura', metrics

# ---------- GlintDetector original ----------
class GlintDetector:
    @staticmethod
    def detect_glints(img_gray, roi_mask=None, is_dark_pupil_frame=False, max_glints=None):
        if img_gray is None:
            return []
        img_to_process = img_gray.copy()
        if roi_mask is not None:
            img_to_process = cv2.bitwise_and(img_gray, img_gray, mask=roi_mask)

        min_val, max_val, _, _ = cv2.minMaxLoc(img_to_process)
        if max_val < 50:
            return []

        threshold_perc = GLINT_BRIGHTNESS_THRESHOLD_PERCENTAGE_DARK_PUPIL if is_dark_pupil_frame else GLINT_BRIGHTNESS_THRESHOLD_PERCENTAGE_BRIGHT_PUPIL
        glint_thresh = int(max_val * threshold_perc)
        glint_thresh = max(100, min(240, glint_thresh))

        _, thresh = cv2.threshold(img_to_process, glint_thresh, 255, cv2.THRESH_BINARY)
        kernel = np.ones((3, 3), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        glints = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if GLINT_MIN_AREA < area < GLINT_MAX_AREA:
                perimeter = cv2.arcLength(cnt, True)
                if perimeter > 0:
                    circularity = (4 * np.pi * area) / (perimeter * perimeter)
                    if circularity > GLINT_CIRCULARITY_THRESHOLD:
                        M = cv2.moments(cnt)
                        if M["m00"] != 0:
                            cx = int(M["m10"] / M["m00"])
                            cy = int(M["m01"] / M["m00"])
                            glints.append({'center': (cx, cy), 'area': area, 'circularity': circularity})

        if max_glints is not None and len(glints) > max_glints:
            glints = sorted(glints, key=lambda x: x['area'], reverse=True)[:max_glints]
        return glints

# ---------- Segmentador (igual) ----------
class PupilSegmenter:
    def __init__(self):
        self.kernel_small = np.ones((3, 3), np.uint8)
        self.kernel_medium = np.ones((5, 5), np.uint8)

    def refine_roi(self, escura_gray, brilhante_gray):
        diff = cv2.subtract(brilhante_gray, escura_gray)
        diff_blurred = cv2.GaussianBlur(diff, (9, 9), 0)
        _, roi_mask = cv2.threshold(diff_blurred, 40, 255, cv2.THRESH_BINARY)
        roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_CLOSE, self.kernel_medium, iterations=2)
        roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_OPEN, self.kernel_medium, iterations=2)
        roi_mask = cv2.erode(roi_mask, self.kernel_small, iterations=1)
        roi_mask = cv2.dilate(roi_mask, self.kernel_small, iterations=1)
        return roi_mask, diff

    def remove_glints_from_image(self, img_gray, glints_info):
        img_no_glints = img_gray.copy()
        for glint in glints_info:
            center = glint['center']
            radius = int(max(1, np.sqrt(glint['area'] / np.pi) * 1.2))
            cv2.circle(img_no_glints, center, radius, 0, -1)
        return img_no_glints

    def segment_pupil_dark(self, escura_gray_no_glints, roi_mask, frame_original):
        pupil_mask = np.zeros_like(escura_gray_no_glints)
        result_img = frame_original.copy()
        pupil_info_list = []

        _, thresh_inv = cv2.threshold(escura_gray_no_glints, 50, 255, cv2.THRESH_BINARY_INV)
        thresh_inv_roi = cv2.bitwise_and(thresh_inv, thresh_inv, mask=roi_mask)

        opening = cv2.morphologyEx(thresh_inv_roi, cv2.MORPH_OPEN, self.kernel_small, iterations=2)
        sure_bg = cv2.dilate(opening, self.kernel_small, iterations=3)
        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        if dist_transform is None:
            return result_img, pupil_mask, []
        _, sure_fg = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)

        unknown = cv2.subtract(sure_bg, sure_fg)
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0

        if np.max(markers) > 1:
            markers_final = cv2.watershed(frame_original.copy(), markers.copy())
            mask_all = np.zeros_like(escura_gray_no_glints)
            mask_all[markers_final > 1] = 255
            pupil_mask = mask_all.copy()

            contours, _ = cv2.findContours(mask_all, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if 50 < area < 6000:
                    perimeter = cv2.arcLength(cnt, True)
                    if perimeter > 0:
                        circularity = (4 * np.pi * area) / (perimeter ** 2)
                        if circularity > 0.35:
                            points = cnt.squeeze()
                            if points.ndim == 1 or points.shape[0] < 3:
                                continue
                            fit = CircleFitter.fit_circle(points)
                            if fit is not None:
                                cx, cy, r = fit
                                center = (int(cx), int(cy))
                                cv2.drawContours(result_img, [cnt], -1, (255, 0, 0), 2)
                                pupil_info_list.append({
                                    'center': center,
                                    'radius': r,
                                    'segmentada': True,
                                    'contour': cnt,
                                    'fit_circle': fit
                                })
        return result_img, pupil_mask, pupil_info_list

    def segment_pupil_bright(self, brilhante_gray_no_glints, roi_mask, frame_original):
        pupil_mask = np.zeros_like(brilhante_gray_no_glints)
        result_img = frame_original.copy()
        pupil_info_list = []

        roi_no_glints = cv2.bitwise_and(brilhante_gray_no_glints, brilhante_gray_no_glints, mask=roi_mask)
        max_val = 0
        try:
            min_v, max_v, _, _ = cv2.minMaxLoc(roi_no_glints, mask=roi_mask)
            max_val = max_v
        except:
            max_val = 0

        threshold_val = 60
        if max_val > 0:
            threshold_val = int(max_val * 0.5)
            threshold_val = max(50, min(200, threshold_val))

        _, thresh = cv2.threshold(roi_no_glints, threshold_val, 255, cv2.THRESH_BINARY)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, self.kernel_small, iterations=1)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, self.kernel_small, iterations=1)

        opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, self.kernel_small, iterations=2)
        sure_bg = cv2.dilate(opening, self.kernel_small, iterations=3)
        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)

        dist_max = dist_transform.max() if dist_transform is not None else 0
        if dist_max > 0:
            _, sure_fg = cv2.threshold(dist_transform, 0.4 * dist_max, 255, 0)
        else:
            sure_fg = np.zeros_like(brilhante_gray_no_glints)

        sure_fg = np.uint8(sure_fg)
        unknown = cv2.subtract(sure_bg, sure_fg)
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0

        if np.max(markers) > 1:
            markers_final = cv2.watershed(frame_original.copy(), markers.copy())
            mask_all = np.zeros_like(brilhante_gray_no_glints)
            mask_all[markers_final > 1] = 255
            pupil_mask = mask_all.copy()

            contours, _ = cv2.findContours(mask_all, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if 40 < area < 7000:
                    perimeter = cv2.arcLength(cnt, True)
                    if perimeter > 0:
                        circularity = (4 * np.pi * area) / (perimeter ** 2)
                        if circularity > 0.30:
                            points = cnt.squeeze()
                            if points.ndim == 1 or points.shape[0] < 3:
                                continue
                            fit = CircleFitter.fit_circle(points)
                            if fit is not None:
                                cx, cy, r = fit
                                center = (int(cx), int(cy))
                                cv2.drawContours(result_img, [cnt], -1, (0, 255, 0), 2)
                                pupil_info_list.append({
                                    'center': center,
                                    'radius': r,
                                    'segmentada': True,
                                    'contour': cnt,
                                    'fit_circle': fit
                                })
        return result_img, pupil_mask, pupil_info_list

    def segment_pair(self, frame_escura, frame_brilhante, par_idx):
        if frame_escura is None or frame_brilhante is None:
            return None

        escura_gray = cv2.cvtColor(frame_escura, cv2.COLOR_BGR2GRAY)
        brilhante_gray = cv2.cvtColor(frame_brilhante, cv2.COLOR_BGR2GRAY)

        roi_mask, diff = self.refine_roi(escura_gray, brilhante_gray)
        if roi_mask is None or not np.any(roi_mask):
            return {
                'escura_gray': escura_gray,
                'brilhante_gray': brilhante_gray,
                'diferenca': diff,
                'roi_mask': roi_mask,
                'resultado_escura_borda': frame_escura.copy(),
                'pupilas_escuras': [],
                'glints_escura_frame': [],
                'pupil_mask_escura': np.zeros_like(escura_gray),
                'resultado_brilhante_borda': frame_brilhante.copy(),
                'pupilas_brillantes': [],
                'glints_brilhante_frame': [],
                'pupil_mask_brilhante': np.zeros_like(brilhante_gray),
            }

        glints_escura = GlintDetector.detect_glints(escura_gray, roi_mask, is_dark_pupil_frame=True, max_glints=2)
        glints_brilhante = GlintDetector.detect_glints(brilhante_gray, roi_mask, is_dark_pupil_frame=False, max_glints=1)

        escura_no_glints = self.remove_glints_from_image(escura_gray, glints_escura)
        brilhante_no_glints = self.remove_glints_from_image(brilhante_gray, glints_brilhante)

        escura_resultado, pupil_mask_escura, pupil_escura_info = self.segment_pupil_dark(
            escura_no_glints, roi_mask, frame_escura
        )
        brilhante_resultado, pupil_mask_brilhante, pupil_brilhante_info = self.segment_pupil_bright(
            brilhante_no_glints, roi_mask, frame_brilhante
        )

        # pinta glints sobre resultados (visual)
        for g in glints_escura:
            cv2.circle(escura_resultado, g['center'], GLINT_RADIUS_DARK, (0, 0, 255), -1)
        for g in glints_brilhante:
            cv2.circle(brilhante_resultado, g['center'], GLINT_RADIUS_BRIGHT, (0, 255, 255), -1)

        return {
            'escura_gray': escura_gray,
            'brilhante_gray': brilhante_gray,
            'diferenca': diff,
            'roi_mask': roi_mask,
            'resultado_escura_borda': escura_resultado,
            'pupilas_escuras': pupil_escura_info,
            'glints_escura_frame': glints_escura,
            'pupil_mask_escura': pupil_mask_escura,
            'resultado_brilhante_borda': brilhante_resultado,
            'pupilas_brillantes': pupil_brilhante_info,
            'glints_brilhante_frame': glints_brilhante,
            'pupil_mask_brilhante': pupil_mask_brilhante,
        }

# ---------- Helpers para mejorar glints (robusto) ----------
def _dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def enhance_glints_with_goodfeatures(img_gray, roi_mask, existing_centers, needed=2):
    """
    Busca puntos brillantes usando goodFeaturesToTrack y devuelve hasta 'needed' centros (x,y).
    existing_centers: list of tuples (x,y) para evitar duplicados.
    """
    h, w = img_gray.shape
    mask = roi_mask if roi_mask is not None else np.ones((h, w), dtype=np.uint8)*255
    img_masked = cv2.bitwise_and(img_gray, img_gray, mask=mask)
    if img_masked.max() < 50:
        return []

    img_blur = cv2.GaussianBlur(img_masked, (3,3), 0)
    # pedimos más corners y filtramos después
    max_corners = max(needed*4, 8)
    try:
        corners = cv2.goodFeaturesToTrack(img_blur, maxCorners=max_corners, qualityLevel=0.01, minDistance=2, mask=mask)
    except Exception:
        corners = None
    candidates = []
    if corners is not None:
        corners = np.round(corners.reshape(-1, 2)).astype(int)  # (x,y)
        # ordenar por intensidad en la imagen (desc)
        intensities = [int(img_masked[int(pt[1]), int(pt[0])]) for pt in corners]
        idxs = np.argsort(intensities)[::-1]
        for i in idxs:
            x, y = int(corners[i][0]), int(corners[i][1])
            if mask[y, x] == 0:
                continue
            # evitar duplicados cercanos
            too_close = False
            for ex in existing_centers + candidates:
                if _dist((x,y), ex) < 4:  # tolerancia pequeña
                    too_close = True
                    break
            if too_close:
                continue
            candidates.append((x,y))
            if len(candidates) >= needed:
                break
    return candidates[:needed]

# ---------- Main processing ----------
def process_video_goodfeatures(video_path, output_path=None, loop_video=False):
    if not os.path.exists(video_path):
        print(f"[!] Archivo no encontrado: {video_path}. Intentando webcam 0.")
        cap = cv2.VideoCapture(1)
        if not cap.isOpened():
            print("[ERROR] No pude abrir video ni webcam.")
            return
    else:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[ERROR] No se pudo abrir: {video_path}")
            return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 0 or np.isnan(fps):
        fps = 25.0
    delay_ms = max(1, int(1000.0 / fps))
    print(f"[i] Video: {video_path}  ||  {w}x{h} @ {fps:.2f} FPS")

    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        if not writer.isOpened():
            print(f"[WARN] No se pudo crear writer para: {output_path}")
            writer = None

    seg = PupilSegmenter()
    frame_buffer = collections.deque(maxlen=2)
    frame_idx = 0
    paused = False
    step_requested = False

    window_name = "Pupila (goodFeatures glints) - p:pausa n:step d:toggle overlays m:toggle clicks q:salir"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    # estado compartido con mouse callback
    state = {
        'frame_idx': 0,
        'current_type': None,
        'clicks_dark': deque(maxlen=3),      # up to 3 clicks for dark frames
        'clicks_bright': deque(maxlen=2),    # up to 2 clicks for bright frames
        'show_clicks': True                   # toggled by 'm'
    }

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            typ = param.get('current_type', None)
            finfo = param.get('frame_idx', 0)
            if typ == 'escura':
                param['clicks_dark'].append((int(x), int(y)))
            elif typ == 'brilhante':
                param['clicks_bright'].append((int(x), int(y)))
            else:
                # si no hay tipo definido, añadir a brillante por defecto
                param['clicks_bright'].append((int(x), int(y)))
            print(f"CLICK FRAME {finfo}: COORDENADAS: ({x}, {y})")

    cv2.setMouseCallback(window_name, on_mouse, state)

    draw_overlays = True  # toggled by 'd'

    while True:
        if (not paused) or step_requested:
            ret, frame = cap.read()
            if not ret:
                if loop_video:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_idx = 0
                    frame_buffer.clear()
                    ret, frame = cap.read()
                    if not ret:
                        break
                else:
                    print("[i] Fin del video.")
                    break
            frame_idx += 1
            frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            tipo, _ = PupilTypeClassifier.classify_by_bright_pixels(frame_gray, MIN_BRIGHT_PIXEL_VALUE, MIN_PIXEL_COUNT_FOR_CLEAR_PUPIL)
            frame_info = {'frame_num': frame_idx, 'frame_data': frame, 'gray_data': frame_gray, 'tipo': tipo}
            frame_buffer.append(frame_info)
            step_requested = False

        state['frame_idx'] = frame_idx
        state['current_type'] = frame_buffer[-1]['tipo'] if frame_buffer else None

        display_frame = None
        segmentation_results = None
        displayed_frame_num = frame_idx

        if len(frame_buffer) == 2:
            f1, f2 = frame_buffer[0], frame_buffer[1]
            displayed_frame_num = f2['frame_num']
            valid_pair = (
                (f1['tipo'] == 'escura' and f2['tipo'] == 'brilhante') or
                (f1['tipo'] == 'brilhante' and f2['tipo'] == 'escura')
            )
            if valid_pair:
                segmentation_results = seg.segment_pair(
                    f1['frame_data'] if f1['tipo']=='escura' else f2['frame_data'],
                    f1['frame_data'] if f1['tipo']=='brilhante' else f2['frame_data'],
                    par_idx=displayed_frame_num
                )
                display_frame = f2['frame_data'].copy()

                # SOLO DIBUJAR la segmentación del tipo del frame mostrado
                if segmentation_results and draw_overlays:
                    if f2['tipo'] == 'brilhante':
                        for p in segmentation_results.get('pupilas_brillantes', []):
                            fit = p.get('fit_circle')
                            if fit:
                                cx, cy, r = fit
                                cv2.circle(display_frame, (int(cx), int(cy)), int(r), (0,255,0), PUPIL_CIRCLE_THICKNESS)
                                cv2.circle(display_frame, (int(cx), int(cy)), PUPIL_CENTER_RADIUS, (0,255,0), -1)
                        # glints bright
                        final_glints = segmentation_results.get('glints_brilhante_frame', [])
                        # if none, fallback: detect without ROI
                        if not final_glints:
                            fb = GlintDetector.detect_glints(segmentation_results['brilhante_gray'], None, is_dark_pupil_frame=False, max_glints=1)
                            final_glints = fb
                        for g in final_glints:
                            cv2.circle(display_frame, g['center'], GLINT_RADIUS_BRIGHT, (0,255,255), -1)

                    else:  # escura
                        # pupila oscura
                        for p in segmentation_results.get('pupilas_escuras', []):
                            fit = p.get('fit_circle')
                            if fit:
                                cx, cy, r = fit
                                cv2.circle(display_frame, (int(cx), int(cy)), int(r), (255,0,0), PUPIL_CIRCLE_THICKNESS)
                                cv2.circle(display_frame, (int(cx), int(cy)), PUPIL_CENTER_RADIUS, (255,0,0), -1)

                        # glints oscura: intentamos usar los detectados y si faltan usamos goodFeaturesToTrack
                        base_glints = segmentation_results.get('glints_escura_frame', [])
                        final_centers = [g['center'] for g in base_glints]
                        needed = 2 - len(final_centers)
                        if needed > 0:
                            extra = enhance_glints_with_goodfeatures(segmentation_results['escura_gray'], segmentation_results['roi_mask'], final_centers, needed=needed)
                            for ex in extra:
                                final_centers.append(ex)
                        # dibujar ambos en rojo
                        for c in final_centers:
                            cv2.circle(display_frame, (int(c[0]), int(c[1])), GLINT_RADIUS_DARK, (0,0,255), -1)

            else:
                # par inválido -> fallback: mostrar f2 e intentar detectar glints sin ROI (solo del tipo de f2)
                f = f2
                display_frame = f['frame_data'].copy()
                gray = f['gray_data']
                if draw_overlays:
                    if f['tipo'] == 'brilhante':
                        glints = GlintDetector.detect_glints(gray, roi_mask=None, is_dark_pupil_frame=False, max_glints=1)
                        for g in glints:
                            cv2.circle(display_frame, g['center'], GLINT_RADIUS_BRIGHT, (0,255,255), -1)
                    elif f['tipo'] == 'escura':
                        glints = GlintDetector.detect_glints(gray, roi_mask=None, is_dark_pupil_frame=True, max_glints=2)
                        # si falta alguno, intentar goodFeatures sobre el frame completo
                        if len(glints) < 2:
                            extra = enhance_glints_with_goodfeatures(gray, None, [g['center'] for g in glints], needed=2-len(glints))
                            for ex in extra:
                                glints.append({'center': ex, 'area': 0, 'circularity': 0})
                        for g in glints:
                            cv2.circle(display_frame, g['center'], GLINT_RADIUS_DARK, (0,0,255), -1)
        else:
            if len(frame_buffer) == 1:
                display_frame = frame_buffer[-1]['frame_data'].copy()
                displayed_frame_num = frame_buffer[-1]['frame_num']
            else:
                continue

        # Dibujar clicks (si show_clicks True); clicks son independientes de 'd'
        if state.get('show_clicks', True):
            if state['current_type'] == 'escura':
                for i, (cx, cy) in enumerate(state['clicks_dark']):
                    # dibujar punto + cruz + index
                    cv2.line(display_frame, (cx, 0), (cx, display_frame.shape[0]), (255,0,255), 1)
                    cv2.line(display_frame, (0, cy), (display_frame.shape[1], cy), (255,0,255), 1)
                    cv2.circle(display_frame, (cx, cy), 4, (255,0,255), -1)
                    cv2.putText(display_frame, f"{i+1}", (cx+6, cy+6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,255), 1)
            else:
                for i, (cx, cy) in enumerate(state['clicks_bright']):
                    cv2.line(display_frame, (cx, 0), (cx, display_frame.shape[0]), (255,0,255), 1)
                    cv2.line(display_frame, (0, cy), (display_frame.shape[1], cy), (255,0,255), 1)
                    cv2.circle(display_frame, (cx, cy), 4, (255,0,255), -1)
                    cv2.putText(display_frame, f"{i+1}", (cx+6, cy+6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,255), 1)

        # Estado y mostración
        overlays_status = "ON" if draw_overlays else "OFF"
        clicks_status = "ON" if state.get('show_clicks', True) else "OFF"
        status_text = f"FRAME {displayed_frame_num} | Pausa: {'SI' if paused else 'NO'} | Overlays:{overlays_status} | Clicks:{clicks_status}"
        cv2.putText(display_frame, status_text, (10,25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)

        cv2.imshow(window_name, display_frame)
        if writer is not None:
            writer.write(display_frame)

        # --- Log en consola: pupila y glints (solo los que correspondan al tipo mostrado) ---
        pupila_str = "Ninguna"
        glints_str = "Ninguno"
        if segmentation_results:
            if f2['tipo'] == 'brilhante' and segmentation_results.get('pupilas_brillantes'):
                p = segmentation_results['pupilas_brillantes'][0]
                fit = p.get('fit_circle')
                if fit:
                    pupila_str = f"({int(fit[0])}, {int(fit[1])})"
                final_glints = segmentation_results.get('glints_brilhante_frame', [])
                if not final_glints:
                    final_glints = GlintDetector.detect_glints(segmentation_results['brilhante_gray'], None, is_dark_pupil_frame=False, max_glints=1)
                if final_glints:
                    glints_str = " ".join([f"({g['center'][0]}, {g['center'][1]})" for g in final_glints])
            elif f2['tipo'] == 'escura' and segmentation_results.get('pupilas_escuras'):
                p = segmentation_results['pupilas_escuras'][0]
                fit = p.get('fit_circle')
                if fit:
                    pupila_str = f"({int(fit[0])}, {int(fit[1])})"
                base_glints = segmentation_results.get('glints_escura_frame', [])
                final_centers = [g['center'] for g in base_glints]
                if len(final_centers) < 2:
                    extra = enhance_glints_with_goodfeatures(segmentation_results['escura_gray'], segmentation_results['roi_mask'], final_centers, needed=2-len(final_centers))
                    final_centers += extra
                if final_centers:
                    glints_str = " ".join([f"({int(c[0])}, {int(c[1])})" for c in final_centers])
        else:
            # fallback detection for log
            f = frame_buffer[-1]
            gray = f['gray_data']
            tipo_last = f['tipo']
            if tipo_last == 'brilhante':
                found = GlintDetector.detect_glints(gray, None, is_dark_pupil_frame=False, max_glints=1)
                if found:
                    glints_str = " ".join([f"({g['center'][0]}, {g['center'][1]})" for g in found])
            else:
                found = GlintDetector.detect_glints(gray, None, is_dark_pupil_frame=True, max_glints=2)
                if len(found) < 2:
                    extra = enhance_glints_with_goodfeatures(gray, None, [g['center'] for g in found], needed=2-len(found))
                    for ex in extra:
                        found.append({'center': ex, 'area':0, 'circularity':0})
                if found:
                    glints_str = " ".join([f"({g['center'][0]}, {g['center'][1]})" for g in found])

        print(f"FRAME {displayed_frame_num}: PUPILA PREDICHA (x,y): {pupila_str} | GLINTS PREDICHOS: {glints_str}")

        # Key handling
        key = cv2.waitKey(delay_ms if not paused else 0) & 0xFF
        if key == ord('q'):
            break
        elif key in (ord('p'), ord('P')):
            paused = not paused
            print("[i] PAUSADO." if paused else "[i] Reproduciendo...")
        elif key in (ord('n'), ord('N')):
            if paused:
                step_requested = True
        elif key in (ord('d'), ord('D')):
            draw_overlays = not draw_overlays
            print(f"[i] Overlays ahora: {'ON' if draw_overlays else 'OFF'}")
        elif key in (ord('m'), ord('M')):
            state['show_clicks'] = not state['show_clicks']
            print(f"[i] Click markers en ventana ahora: {'ON' if state['show_clicks'] else 'OFF'} (la consola SIGUE recibiendo clicks)")

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print("[i] Terminado.")

# ---------- CLI ----------
def parse_args():
    p = argparse.ArgumentParser(description="Procesamiento video - robust glints (goodFeaturesToTrack).")
    p.add_argument("--video", "-v", required=False, default="./videos/video_prueba3.avi", help="Ruta al archivo de video.")
    p.add_argument("--out", "-o", required=False, default=None, help="Archivo de salida opcional.")
    p.add_argument("--loop", action="store_true", help="Reproducir en bucle.")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    process_video_goodfeatures(args.video, output_path=args.out, loop_video=args.loop)
