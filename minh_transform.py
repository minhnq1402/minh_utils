import os
import json
import shutil
import cv2
from tqdm import tqdm

# chỉ dùng các hàm trong common bạn đã có
from .common import create_folder, create_label_detect, box2poly

_IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.JPG', '.JPEG', '.PNG')


def _find_image(img_dir, stem):
    for ext in _IMG_EXTS:
        p = os.path.join(img_dir, stem + ext)
        if os.path.exists(p):
            return p, stem + ext
    return None, None


def _aabb_from_points(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _clip01(v):
    return 0.0 if v < 0 else (1.0 if v > 1 else v)


def _norm_xyxy(x1, y1, x2, y2, W, H):
    x1n = _clip01(x1 / W); y1n = _clip01(y1 / H)
    x2n = _clip01(x2 / W); y2n = _clip01(y2 / H)
    if x2n < x1n: x1n, x2n = x2n, x1n
    if y2n < y1n: y1n, y2n = y2n, y1n
    if (x2n - x1n) <= 1e-6 or (y2n - y1n) <= 1e-6:
        return None
    return x1n, y1n, x2n, y2n


def _norm_point(p, W, H):
    return [_clip01(p[0] / W), _clip01(p[1] / H)]


def _rect2poly_from_two_points(p0, p1):
    """LabelMe rectangle: 2 điểm chéo → 4 đỉnh polygon trục."""
    x1, y1 = p0; x2, y2 = p1
    x_min, x_max = (x1, x2) if x1 <= x2 else (x2, x1)
    y_min, y_max = (y1, y2) if y1 <= y2 else (y2, y1)
    return [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]]


def _write_segment_label(label_path, objs):
    """
    Ghi nhãn segmentation (polygon) theo format:
      class x1 y1 x2 y2 x3 y3 x4 y4 [ ... ]
    objs: [[class_id, [p1x,p1y], [p2x,p2y], ...], ...]  (toạ độ đã normalized)
    """
    lines = []
    for obj in objs:
        cls = obj[0]
        pts = obj[1:]
        flat = [str(cls)] + [f"{p[0]} {p[1]}" for p in pts]
        lines.append(" ".join(flat))
    with open(label_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))


def transform_data_two_stage_detect(
    input_path,
    output_stage1_path,   # number_box -> YOLO segmentation (polygon, class=0)
    output_stage2_path,   # digits (YOLO detect)
    output_stage3_path,   # signs  (YOLO detect)
    output_stage4_path,   # pass/fail (YOLO detect)
    output_stage5_path,   # R (YOLO detect)
    stage1_c,             # 'number_box'
    stage2_c_list_map,    # {'0':0,...,'9':9}
    stage3_c_list_map,    # {'tru':0,'dot':1}
    stage4_c_list_map,    # {'Pass':0,'Fail':1}
    stage5_c_list_map,    # {'R':0}
):
    # 1) Tạo khung thư mục output
    for root in [output_stage1_path, output_stage2_path, output_stage3_path, output_stage4_path, output_stage5_path]:
        create_folder(root)
        create_folder(os.path.join(root, 'images'))
        create_folder(os.path.join(root, 'labels'))

    imgs_dir   = os.path.join(input_path, 'images')
    labels_dir = os.path.join(input_path, 'labels')

    json_files = [f for f in os.listdir(labels_dir) if f.endswith('.json')]

    for jf in tqdm(json_files, desc='Transform per JSON'):
        stem = jf[:-5]

        # Tìm ảnh khớp tên JSON
        img_path, img_name = _find_image(imgs_dir, stem)
        if img_path is None:
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue
        H, W = img.shape[:2]

        # Đọc shapes từ LabelMe
        with open(os.path.join(labels_dir, jf), 'r', encoding='utf-8') as f:
            data = json.load(f)
        shapes = data.get('shapes', [])

        # --- Stage 1: number_box -> SEGMENT (polygon), không crop, class=0 ---
        s1_seg = []  # mỗi obj: [0, p1, p2, p3, p4, ...] đã normalized
        for sh in shapes:
            lab = sh.get('label')
            st  = sh.get('shape_type', 'polygon')
            if lab != stage1_c:
                continue
            if st not in ('polygon', 'rectangle'):
                # bỏ line/point để không tạo "mũi tên"
                continue

            pts = sh.get('points', [])
            if not pts:
                continue

            # lấy polygon gốc người gán (nếu rectangle → convert 4 đỉnh)
            if st == 'rectangle' and len(pts) == 2:
                poly = _rect2poly_from_two_points(pts[0], pts[1])
            else:
                poly = pts

            # chuẩn hoá từng điểm
            norm_poly = [_norm_point(p, W, H) for p in poly]
            # class stage1 = 0
            s1_seg.append([0] + norm_poly)

        if s1_seg:
            shutil.copy(img_path, os.path.join(output_stage1_path, 'images', img_name))
            _write_segment_label(os.path.join(output_stage1_path, 'labels', stem + '.txt'), s1_seg)

        # --- Stage 2..5: YOLO detection chuẩn trên ảnh gốc (không crop) ---
        s2_objs, s3_objs, s4_objs, s5_objs = [], [], [], []

        for sh in shapes:
            lab = sh.get('label')
            st  = sh.get('shape_type', 'polygon')
            if st not in ('polygon', 'rectangle'):
                continue
            pts = sh.get('points', [])
            if not pts:
                continue
            # bỏ number_box ra khỏi stage 2..5
            if lab == stage1_c:
                continue

            # lấy AABB từ polygon/rectangle
            if st == 'rectangle' and len(pts) == 2:
                poly = _rect2poly_from_two_points(pts[0], pts[1])
            else:
                poly = pts

            x1, y1, x2, y2 = _aabb_from_points(poly)
            nb = _norm_xyxy(x1, y1, x2, y2, W, H)
            if not nb:
                continue
            x1n, y1n, x2n, y2n = nb

            if lab in stage2_c_list_map:
                s2_objs.append([stage2_c_list_map[lab], x1n, y1n, x2n, y2n]); continue
            if lab in stage3_c_list_map:
                s3_objs.append([stage3_c_list_map[lab], x1n, y1n, x2n, y2n]); continue
            if lab in stage4_c_list_map:
                s4_objs.append([stage4_c_list_map[lab], x1n, y1n, x2n, y2n]); continue
            if lab in stage5_c_list_map:
                s5_objs.append([stage5_c_list_map[lab], x1n, y1n, x2n, y2n]); continue

        label_name = stem + '.txt'

        if s2_objs:
            shutil.copy(img_path, os.path.join(output_stage2_path, 'images', img_name))
            create_label_detect(os.path.join(output_stage2_path, 'labels', label_name), s2_objs)

        if s3_objs:
            shutil.copy(img_path, os.path.join(output_stage3_path, 'images', img_name))
            create_label_detect(os.path.join(output_stage3_path, 'labels', label_name), s3_objs)

        if s4_objs:
            shutil.copy(img_path, os.path.join(output_stage4_path, 'images', img_name))
            create_label_detect(os.path.join(output_stage4_path, 'labels', label_name), s4_objs)

        if s5_objs:
            shutil.copy(img_path, os.path.join(output_stage5_path, 'images', img_name))
            create_label_detect(os.path.join(output_stage5_path, 'labels', label_name), s5_objs)


# ---------------- MAIN (ví dụ) ----------------
if __name__ == '__main__':
    input_data = '/media/edabk/IOTK68/Working_space_phuc/quangminh/Tong_data'
    output_stage1_path = '/media/edabk/hoang_backup18/workspaces/monitor_number_box'
    output_stage2_path = '/media/edabk/hoang_backup18/workspaces/monitor_digits'
    output_stage3_path = '/media/edabk/hoang_backup18/workspaces/monitor_signs'
    output_stage4_path = '/media/edabk/hoang_backup18/workspaces/monitor_passfail'
    output_stage5_path = '/media/edabk/hoang_backup18/workspaces/monitor_letterR'

    stage1_c = 'number_box'
    stage2_c_list_map = {str(i): i for i in range(10)}
    stage3_c_list_map = {'tru': 0, 'dot': 1}
    stage4_c_list_map = {'Pass': 0, 'Fail': 1}
    stage5_c_list_map = {'R': 0}

    transform_data_two_stage_detect(
        input_path=input_data,
        output_stage1_path=output_stage1_path,
        output_stage2_path=output_stage2_path,
        output_stage3_path=output_stage3_path,
        output_stage4_path=output_stage4_path,
        output_stage5_path=output_stage5_path,
        stage1_c=stage1_c,
        stage2_c_list_map=stage2_c_list_map,
        stage3_c_list_map=stage3_c_list_map,
        stage4_c_list_map=stage4_c_list_map,
        stage5_c_list_map=stage5_c_list_map,
    )
