"""SYSTMS-POSE engine_extract -- Sapiens2 raw_308 extraction with auto tight-crop padding,
clean pupil derivation, and cached SYSTMS_POSE_BANK construction."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .core import curves as C
from .core import goliath308 as G
from .core import plot as Pl
from .core import widgets as Wg

CROP_MODES = ("auto_pad_tight", "direct", "pad_40", "zoom_head")
IMAGENET_MEAN = (123.675, 116.28, 103.53)
IMAGENET_STD = (58.395, 57.12, 57.375)

_FACE_DETECTOR_CACHE: dict[str, Any] = {}


def _find_model_file(*rel_candidates: str) -> str | None:
    import os
    roots: list[str] = []
    try:
        import folder_paths  # type: ignore
        roots.append(folder_paths.models_dir)
        for extra_dir in getattr(folder_paths, "folder_names_and_paths", {}).get("insightface", ([], set()))[0]:
            roots.append(os.path.dirname(extra_dir))
    except Exception:
        pass
    env_models = os.environ.get("COMFYUI_MODELS_DIR")
    if env_models:
        roots.append(env_models)
    comfy_models = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models"))
    if os.path.isdir(comfy_models):
        roots.append(comfy_models)
    seen: set[str] = set()
    for root in roots:
        if not root or root in seen:
            continue
        seen.add(root)
        for rel in rel_candidates:
            p = os.path.join(root, rel)
            if os.path.isfile(p):
                return p
    return None


def _detect_face_boxes(
    img_1hwc: torch.Tensor,
    max_people: int = 4,
    min_conf: float = 0.45,
) -> list[tuple[float, float, float, float]]:
    """Detect multiple faces sorted left-to-right. Uses InsightFace SCRFD det_10g (CPU, 0 VRAM),
    falling back to YOLO face_yolov8n if present. Returns [] if unavailable or <=1 face found."""
    if max_people <= 1:
        return []
    rgb = (img_1hwc[0, :, :, :3].detach().cpu().float().clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)
    bgr = rgb[:, :, ::-1].copy()
    H, W = bgr.shape[:2]
    boxes: list[tuple[float, float, float, float, float]] = []

    # 1. Preferred: InsightFace SCRFD det_10g.onnx on CPU (fast, zero false positives on knobs/objects)
    det_path = _find_model_file("insightface/models/buffalo_l/det_10g.onnx", "insightface/models/antelopev2/scrfd_10g_bnkps.onnx")
    if det_path is not None:
        try:
            det = _FACE_DETECTOR_CACHE.get(det_path)
            if det is None:
                from insightface.model_zoo import get_model  # type: ignore
                det = get_model(det_path, providers=["CPUExecutionProvider"])
                det.prepare(ctx_id=-1, input_size=(640, 640))
                _FACE_DETECTOR_CACHE[det_path] = det
            bboxes, _ = det.detect(bgr, max_num=0, metric="default")
            if bboxes is not None and len(bboxes) > 0:
                for b in bboxes:
                    if float(b[4]) >= min_conf:
                        boxes.append((float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4])))
        except Exception:
            boxes = []

    # 2. Fallback: ultralytics face_yolov8n
    if not boxes:
        yolo_path = _find_model_file("ultralytics/segm/face_yolov8n.pt", "ultralytics/bbox/face_yolov8n.pt", "yolo/face_yolov8n.pt")
        if yolo_path is not None:
            try:
                ym = _FACE_DETECTOR_CACHE.get(yolo_path)
                if ym is None:
                    from ultralytics import YOLO  # type: ignore
                    ym = YOLO(yolo_path)
                    _FACE_DETECTOR_CACHE[yolo_path] = ym
                res = ym.predict(bgr, conf=max(min_conf, 0.50), verbose=False)[0]
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                for b, c in zip(xyxy, confs):
                    boxes.append((float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c)))
            except Exception:
                boxes = []

    if len(boxes) <= 1:
        return []

    # Filter tiny false positives (< 28px or < 25% of largest face's linear size)
    sizes = [max(b[2] - b[0], b[3] - b[1]) for b in boxes]
    max_sz = max(sizes)
    min_sz = max(28.0, 0.25 * max_sz)
    kept = [b for b, sz in zip(boxes, sizes) if sz >= min_sz]
    if len(kept) <= 1:
        return []

    # Keep top `max_people` by confidence * sqrt(area), then sort left-to-right by center X
    kept.sort(key=lambda b: b[4] * float(np.sqrt(max(1.0, (b[2] - b[0]) * (b[3] - b[1])))), reverse=True)
    kept = kept[:max(1, int(max_people))]
    kept.sort(key=lambda b: 0.5 * (b[0] + b[2]))
    return [(max(0.0, b[0]), max(0.0, b[1]), min(float(W), b[2]), min(float(H), b[3])) for b in kept]


def extract_multi_image(
    sapiens2_model: Any,
    img_1hwc: torch.Tensor,
    max_people: int = 4,
    crop_mode: str = "auto_pad_tight",
    pupil_mode: str = "derive_from_iris",
) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Extract 1..max_people Sapiens2 raw_308 poses from a single [1, H, W, C] image.
    Uses non-overlapping horizontal midpoints between detected faces so Sapiens2 isolates each person cleanly."""
    boxes = _detect_face_boxes(img_1hwc, max_people=max_people)
    if len(boxes) <= 1:
        return [extract_single_image(sapiens2_model, img_1hwc, crop_mode=crop_mode, pupil_mode=pupil_mode)]

    _, H, W, _ = img_1hwc.shape
    results: list[tuple[np.ndarray, np.ndarray, str]] = []
    centers_x = [0.5 * (b[0] + b[2]) for b in boxes]

    for i, (fx1, fy1, fx2, fy2) in enumerate(boxes):
        fw = max(16.0, fx2 - fx1)
        fh = max(16.0, fy2 - fy1)
        cx = centers_x[i]

        # Horizontal crop: generous shoulders/upper body while never crossing into an adjacent person's face!
        left_limit = 0.0
        right_limit = float(W)
        if i > 0:
            # Midpoint between previous face's right edge and current face's left edge (with small safety margin)
            prev_fx2 = boxes[i - 1][2]
            left_limit = max(0.0, 0.5 * (prev_fx2 + fx1) - 0.12 * fw) if prev_fx2 < fx1 else 0.5 * (centers_x[i - 1] + cx)
        if i + 1 < len(boxes):
            next_fx1 = boxes[i + 1][0]
            right_limit = min(float(W), 0.5 * (fx2 + next_fx1) + 0.12 * fw) if fx2 < next_fx1 else 0.5 * (cx + centers_x[i + 1])

        rx1 = int(max(left_limit, fx1 - 1.35 * fw))
        rx2 = int(min(right_limit, fx2 + 1.35 * fw))
        ry1 = int(max(0.0, fy1 - 0.85 * fh))
        ry2 = int(min(float(H), fy2 + 2.60 * fh))

        # Guarantee the face itself is fully inside the crop
        rx1 = max(0, min(rx1, int(fx1 - 0.15 * fw)))
        rx2 = min(W, max(rx2, int(fx2 + 0.15 * fw)))
        if rx2 - rx1 < 32 or ry2 - ry1 < 32:
            continue

        crop = img_1hwc[:, ry1:ry2, rx1:rx2, :].contiguous()
        kps, sc, tag = extract_single_image(sapiens2_model, crop, crop_mode=crop_mode, pupil_mode=pupil_mode)
        kps = kps.copy()
        kps[:, 0] += float(rx1)
        kps[:, 1] += float(ry1)
        results.append((kps, sc, f"multi[{i}]:{tag}"))

    if not results:
        return [extract_single_image(sapiens2_model, img_1hwc, crop_mode=crop_mode, pupil_mode=pupil_mode)]
    return results


def _to_model_input(img_bhwc: torch.Tensor, target_h: int = 1024, target_w: int = 768,
                    device=None, dtype=None):
    """Aspect-preserving letterbox resize + ImageNet normalization matching ComfyUI-Sapiens2."""
    h, w = int(img_bhwc.shape[1]), int(img_bhwc.shape[2])
    x = img_bhwc[..., :3].movedim(-1, 1).contiguous()  # (B, 3, H, W)
    if device is not None:
        x = x.to(device=device, dtype=dtype or torch.float16, non_blocking=True)
    elif dtype is not None:
        x = x.to(dtype=dtype)
    x = x * 255.0

    scale = min(target_h / max(1, h), target_w / max(1, w))
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    if (new_h, new_w) != (h, w):
        x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)

    pad_top = (target_h - new_h) // 2
    pad_bottom = target_h - new_h - pad_top
    pad_left = (target_w - new_w) // 2
    pad_right = target_w - new_w - pad_left
    if pad_top or pad_bottom or pad_left or pad_right:
        x = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0.0)

    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std, (h, w), (pad_top, pad_bottom, pad_left, pad_right)


def _decode_heatmaps(hm_bkhw: torch.Tensor, input_h: int = 1024, input_w: int = 768, blur_ks: int = 11):
    """Vectorised DARK + UDP heatmap decoder matching ComfyUI-Sapiens2 bit-for-bit."""
    hm = hm_bkhw.to(torch.float32)
    B, K, H, W = hm.shape
    flat = hm.reshape(B, K, H * W)
    scores, idx = flat.max(dim=2)
    xs = (idx % W).to(torch.float32)
    ys = (idx // W).to(torch.float32)

    sigma = 0.3 * ((blur_ks - 1) * 0.5 - 1) + 0.8 if blur_ks > 1 else 1.0
    coords = torch.arange(blur_ks, dtype=hm.dtype, device=hm.device) - (blur_ks - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = (g / g.sum()).to(hm.dtype)
    pad = blur_ks // 2
    hm_blur = hm.reshape(B * K, 1, H, W)
    hm_blur = F.conv2d(hm_blur, g.view(1, 1, 1, -1), padding=(0, pad))
    hm_blur = F.conv2d(hm_blur, g.view(1, 1, -1, 1), padding=(pad, 0))
    hm_blur = hm_blur.reshape(B, K, H, W)

    hm_log = hm_blur.clamp_(min=1e-3, max=50.0).log()
    hm_pad = F.pad(hm_log, (1, 1, 1, 1), mode="replicate")
    H2, W2 = H + 2, W + 2

    def neighbour(dx: int, dy: int):
        x_idx = (xs.long() + 1 + dx).clamp(0, W2 - 1)
        y_idx = (ys.long() + 1 + dy).clamp(0, H2 - 1)
        flat_idx = (y_idx * W2 + x_idx).unsqueeze(-1)
        return torch.gather(hm_pad.reshape(B, K, -1), 2, flat_idx).squeeze(-1)

    i_ = neighbour(0, 0)
    ix1 = neighbour(1, 0)
    ix1_ = neighbour(-1, 0)
    iy1 = neighbour(0, 1)
    iy1_ = neighbour(0, -1)
    ix1y1 = neighbour(1, 1)
    ix1_y1_ = neighbour(-1, -1)

    dx = 0.5 * (ix1 - ix1_)
    dy = 0.5 * (iy1 - iy1_)
    dxx = ix1 - 2.0 * i_ + ix1_
    dyy = iy1 - 2.0 * i_ + iy1_
    dxy = 0.5 * (ix1y1 - ix1 - iy1 + 2.0 * i_ - ix1_ - iy1_ + ix1_y1_)
    det = dxx * dyy - dxy * dxy + 1e-7
    nx = (dyy * dx - dxy * dy) / det
    ny = (-dxy * dx + dxx * dy) / det
    xs = (xs - nx) / max(W - 1, 1) * input_w
    ys = (ys - ny) / max(H - 1, 1) * input_h
    return torch.stack([xs, ys], dim=-1), scores


def _model_dtype(patcher, device) -> torch.dtype:
    """Detect the loaded Sapiens2 model's actual parameter dtype (supports fp16, bf16, fp32, CPU/MPS)."""
    try:
        param = next(patcher.model.parameters())
        dt = param.dtype
        if dt in (torch.float16, torch.bfloat16, torch.float32):
            return dt
    except Exception:
        pass
    return torch.float16 if getattr(device, "type", "") == "cuda" else torch.float32


def _run_direct(patcher, img_1hwc: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    device = patcher.load_device
    dtype = _model_dtype(patcher, device)
    x, orig_hw, padding = _to_model_input(img_1hwc, 1024, 768, device=device, dtype=dtype)
    pad_top, pad_bottom, pad_left, pad_right = padding
    sx = orig_hw[1] / max(1.0, float(768 - pad_left - pad_right))
    sy = orig_hw[0] / max(1.0, float(1024 - pad_top - pad_bottom))
    with torch.no_grad():
        hm = patcher.model(x.to(device=device, dtype=dtype))
        kps, scores = _decode_heatmaps(hm, 1024, 768)
    kps[..., 0] = (kps[..., 0] - pad_left) * sx
    kps[..., 1] = (kps[..., 1] - pad_top) * sy
    return (
        kps[0].detach().cpu().float().numpy(),
        scores[0].detach().cpu().float().numpy(),
    )


def _run_padded(patcher, img_1hwc: torch.Tensor, pad_frac: float = 0.38) -> tuple[np.ndarray, np.ndarray]:
    _, H, W, _ = img_1hwc.shape
    py = max(8, int(round(H * pad_frac)))
    px = max(8, int(round(W * pad_frac)))
    rgb = img_1hwc[0, :, :, :3]
    border = torch.cat([rgb[0, :, :], rgb[-1, :, :], rgb[:, 0, :], rgb[:, -1, :]], dim=0)
    fill = border.median(dim=0).values
    canvas = fill.view(1, 1, 1, 3).expand(1, H + 2 * py, W + 2 * px, 3).clone()
    canvas[:, py:py + H, px:px + W, :] = img_1hwc[..., :3]
    kps, sc = _run_direct(patcher, canvas)
    kps[:, 0] -= float(px)
    kps[:, 1] -= float(py)
    return kps, sc


def _run_zoom_head(patcher, img_1hwc: torch.Tensor, kps0: np.ndarray, sc0: np.ndarray,
                   pad_mult: float = 2.2) -> tuple[np.ndarray, np.ndarray]:
    _, H, W, _ = img_1hwc.shape
    bb = G.face_bbox(kps0, sc0, thresh=0.2)
    if bb is None:
        return kps0, sc0
    x1, y1, x2, y2 = bb
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    bw, bh = max(16.0, x2 - x1), max(16.0, y2 - y1)
    half = max(bw, bh) * 0.5 * pad_mult
    rx1 = max(0, int(round(cx - half * 0.9)))
    rx2 = min(W, int(round(cx + half * 0.9)))
    ry1 = max(0, int(round(cy - half * 1.1)))
    ry2 = min(H, int(round(cy + half * 1.3)))
    if rx2 - rx1 < 48 or ry2 - ry1 < 48:
        return kps0, sc0
    crop = img_1hwc[:, ry1:ry2, rx1:rx2, :].contiguous()
    kps_z, sc_z = _run_direct(patcher, crop)
    kps_z[:, 0] += float(rx1)
    kps_z[:, 1] += float(ry1)
    return kps_z, sc_z


def extract_single_image(
    sapiens2_model: Any,
    img_1hwc: torch.Tensor,
    crop_mode: str = "auto_pad_tight",
    pupil_mode: str = "derive_from_iris",
) -> tuple[np.ndarray, np.ndarray, str]:
    """Extract (308, 2) kps + (308,) scores from a single [1, H, W, C] image tensor.
    Returns (kps, scores, applied_mode_tag)."""
    C.check_choice(crop_mode, CROP_MODES, "crop_mode")
    C.check_choice(pupil_mode, G.PUPIL_MODES, "pupil_mode")

    patcher, task = sapiens2_model
    if task != "pose":
        raise ValueError(f"loaded Sapiens2 checkpoint is task={task!r}, expected 'pose'")

    try:
        import comfy.model_management as mm  # type: ignore
        mm.load_model_gpu(patcher)
    except ImportError:
        pass

    _, H, W, _ = img_1hwc.shape
    applied = crop_mode

    if crop_mode == "pad_40":
        kps, sc = _run_padded(patcher, img_1hwc, pad_frac=0.40)
    elif crop_mode == "direct":
        kps, sc = _run_direct(patcher, img_1hwc)
    else:
        kps, sc = _run_direct(patcher, img_1hwc)
        mean_direct = float(sc[70:220].mean())
        bb = G.face_bbox(kps, sc, thresh=0.2)

        if crop_mode == "auto_pad_tight" and bb is not None:
            fw_ratio = (bb[2] - bb[0]) / max(1.0, float(W))
            fh_ratio = (bb[3] - bb[1]) / max(1.0, float(H))
            # Tight face crop: face spans >50% width or >40% height; border padding boosts Sapiens2 significantly
            if (fw_ratio > 0.50 or fh_ratio > 0.40) and mean_direct < 0.96:
                kps_p, sc_p = _run_padded(patcher, img_1hwc, pad_frac=0.38)
                if float(sc_p[70:220].mean()) > mean_direct + 0.015:
                    kps, sc = kps_p, sc_p
                    applied = "auto_padded"
                else:
                    applied = "auto_direct"
            else:
                applied = "auto_direct"
        elif crop_mode == "zoom_head" and bb is not None:
            fh_ratio = (bb[3] - bb[1]) / max(1.0, float(H))
            if fh_ratio < 0.28:
                kps_z, sc_z = _run_zoom_head(patcher, img_1hwc, kps, sc, pad_mult=2.2)
                if float(sc_z[70:220].mean()) >= mean_direct:
                    kps, sc = kps_z, sc_z
                    applied = "zoom_head"
                else:
                    applied = "zoom_kept_direct"
            else:
                applied = "zoom_skipped"

    kps, sc = G.apply_pupil_mode(kps, sc, mode=pupil_mode)
    G.sync_coarse_head(kps, sc)
    return kps, sc, applied


def make_pose_entry(kps: np.ndarray, sc: np.ndarray, width: int, height: int,
                    label: str, crop_tag: str = "direct") -> dict[str, Any]:
    """Pack a single extracted face pose into a plain-dict SYSTMS_POSE_BANK entry."""
    o, x_ax, y_ax, iod, roll = G.cranial_frame(kps, sc)
    yaw, pitch = G.estimate_head_yaw_pitch(kps, sc)
    return {
        "label": str(label),
        "width": int(width),
        "height": int(height),
        "kps": kps.astype(np.float32).tolist(),
        "scores": sc.astype(np.float32).tolist(),
        "face_mean_score": float(sc[70:220].mean()),
        "iod_px": float(iod),
        "roll_deg": float(np.degrees(roll)),
        "yaw_deg": float(yaw),
        "pitch_deg": float(pitch),
        "crop_applied": str(crop_tag),
    }


def entry_arrays(entry: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray(entry["kps"], dtype=np.float32),
        np.asarray(entry["scores"], dtype=np.float32),
    )


def build_face_bank(
    sapiens2_model: Any,
    images_list: list[tuple[str, torch.Tensor]],
    target_image: torch.Tensor | None = None,
    crop_mode: str = "auto_pad_tight",
    pupil_mode: str = "derive_from_iris",
    score_floor: float = 0.30,
    make_preview: bool = True,
    max_people: int = 4,
) -> tuple[dict[str, Any], list[dict[str, Any]], torch.Tensor | None, dict[str, Any]]:
    """Extract all expression images + optional target image into SYSTMS_POSE_BANK.
    Automatically detects and extracts multiple people (up to max_people, sorted left-to-right)
    into target_pose when multiple faces are present. Returns (bank, target_pose, preview, stats)."""
    if not images_list and target_image is None:
        raise ValueError("connect at least one expression image or a target_image")

    entries: list[dict[str, Any]] = []
    thumbs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, float]] = []
    warnings: list[str] = []

    target_entry: dict[str, Any] | None = None
    target_people: list[dict[str, Any]] = []
    if target_image is not None:
        Wg.check_interrupt()
        t_img = target_image[:1]
        H, W = int(t_img.shape[1]), int(t_img.shape[2])
        extracted = extract_multi_image(
            sapiens2_model, t_img, max_people=max(1, int(max_people)),
            crop_mode=crop_mode, pupil_mode=pupil_mode,
        )
        rgb = (t_img[0, :, :, :3].detach().cpu().float().clamp(0, 1).numpy() * 255.0).astype(np.uint8) if make_preview else None
        for p_i, (kps, sc, tag) in enumerate(extracted):
            lbl = "target" if len(extracted) == 1 else f"target[{p_i}]"
            ent = make_pose_entry(kps, sc, W, H, label=lbl, crop_tag=tag)
            target_people.append(ent)
            if ent["face_mean_score"] < float(score_floor):
                warnings.append(f"{lbl} low face conf ({ent['face_mean_score']:.2f})")
            if make_preview and rgb is not None:
                thumbs.append((lbl.upper(), rgb, kps, sc, ent["face_mean_score"]))
        target_entry = target_people[0]

    first_expr_people: list[dict[str, Any]] = []
    for slot_name, tensor in images_list:
        if tensor is None:
            continue
        B = int(tensor.shape[0])
        for b in range(B):
            Wg.check_interrupt()
            single = tensor[b:b + 1]
            H, W = int(single.shape[1]), int(single.shape[2])
            lbl = slot_name if B == 1 else f"{slot_name}[{b}]"
            # Expression refs default to primary face unless no target_image was given and this is the first image
            use_max = max(1, int(max_people)) if (target_image is None and not first_expr_people) else 1
            extracted = extract_multi_image(
                sapiens2_model, single, max_people=use_max,
                crop_mode=crop_mode, pupil_mode=pupil_mode,
            )
            rgb = (single[0, :, :, :3].detach().cpu().float().clamp(0, 1).numpy() * 255.0).astype(np.uint8) if make_preview else None
            for p_i, (kps, sc, tag) in enumerate(extracted):
                p_lbl = lbl if len(extracted) == 1 else f"{lbl}[{p_i}]"
                ent = make_pose_entry(kps, sc, W, H, label=p_lbl, crop_tag=tag)
                if p_i == 0:
                    entries.append(ent)
                if target_image is None and not first_expr_people:
                    first_expr_people.append(ent)
                elif target_image is None and len(extracted) > 1 and len(first_expr_people) == p_i:
                    first_expr_people.append(ent)
                if ent["face_mean_score"] < float(score_floor):
                    warnings.append(f"{p_lbl} low face conf ({ent['face_mean_score']:.2f})")
                if make_preview and rgb is not None:
                    thumbs.append((p_lbl, rgb, kps, sc, ent["face_mean_score"]))

    # Guard against all-None expression slots when no target_image was provided
    if target_entry is None and not entries:
        raise ValueError("connect at least one expression image or a target_image")

    # Determine target_pose output: all extracted target people (or first expression image's people)
    anchor_people = target_people if target_people else (first_expr_people if first_expr_people else [entries[0]])
    anchor = anchor_people[0]
    if len(anchor_people) == 1:
        ak, asc = entry_arrays(anchor)
        target_pose = [G.build_raw308_frame(ak, asc, anchor["width"], anchor["height"])]
    else:
        k_list, s_list = [], []
        for ent in anchor_people:
            ek, esc = entry_arrays(ent)
            k_list.append(ek)
            s_list.append(esc)
        target_pose = [G.build_raw308_multi_frame(k_list, s_list, anchor["width"], anchor["height"])]

    bank: dict[str, Any] = {
        "type": Wg.POSE_BANK,
        "version": 1,
        "crop_mode": crop_mode,
        "pupil_mode": pupil_mode,
        "score_floor": float(score_floor),
        "target": target_entry,
        "target_people": target_people,
        "poses": entries,
    }
    preview = Pl.plot_bank_contact_sheet(thumbs) if (make_preview and thumbs) else None
    all_ents = target_people + entries
    stats = {
        "n_poses": len(entries),
        "n_people": len(anchor_people),
        "has_target": target_entry is not None,
        "canvas": f"{anchor['width']}x{anchor['height']}",
        "mean_conf": float(np.mean([e["face_mean_score"] for e in entries])) if entries else float(np.mean([e["face_mean_score"] for e in anchor_people])),
        "padded": sum(1 for e in all_ents if "pad" in e["crop_applied"]),
        "warnings": warnings,
    }
    return bank, target_pose, preview, stats
