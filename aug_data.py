import os
import cv2
import shutil
import numpy as np
from tqdm import tqdm
import albumentations as A
from .common import create_folder

# ---- helper nhỏ, không thay đổi API ----
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
def _is_image_file(name: str) -> bool:
    return os.path.splitext(name)[1].lower() in IMG_EXTS

def _odd_at_least(n: int, minimum: int) -> int:
    n = int(max(n, minimum))
    return n if (n % 2) == 1 else n + 1

def blur_aug(img):
    # ảnh lỗi -> raise để caller xử lý
    if img is None:
        raise ValueError("blur_aug: img is None")

    h, w = img.shape[:2]
    max_imgsz = max(h, w)

    # scale theo 4K, kẹp để an toàn
    scale = max_imgsz / 4096.0
    scale = max(0.2, min(scale, 2.5))

    # giữ ý tưởng random gốc của bạn
    rb10_19 = (2 * np.random.randint(10, 20) + 1)  # 21..39 (lẻ)
    rb3_4   = (2 * np.random.randint(3, 5)  + 1)   # 7..9  (lẻ)

    # tính kernel, luôn lẻ và >=3, có trần để tránh quá lớn
    motion_k = _odd_at_least(int(7 * rb10_19 * scale), 3)
    motion_k = min(motion_k, 63)

    gaussian_min = _odd_at_least(int(3 * rb10_19 * scale), 3)
    gaussian_max = _odd_at_least(int(7 * rb10_19 * scale), gaussian_min)
    gaussian_min = min(gaussian_min, 31)
    gaussian_max = min(gaussian_max, 63)

    defocus_min = _odd_at_least(int(3 * rb3_4 * scale), 3)
    defocus_max = _odd_at_least(int(7 * rb3_4 * scale), defocus_min)
    defocus_min = min(defocus_min, 15)
    defocus_max = min(defocus_max, 31)

    alias_min = max(0.1 * defocus_min, 0.1)
    alias_max = max(0.5 * defocus_min, alias_min + 0.1)

    # danh sách blur như cũ (đảm bảo tham số hợp lệ)
    aug_blur_list = [
        A.MotionBlur(blur_limit=(motion_k, motion_k), allow_shifted=False, p=1.0),
        A.GaussianBlur(blur_limit=(gaussian_min, gaussian_max), p=1.0),
        A.Defocus(radius=(defocus_min, defocus_max), alias_blur=(alias_min, alias_max), p=1.0),
    ]


    random_aug_blur_idx = np.random.randint(0, len(aug_blur_list))


    transform = A.Compose([
        aug_blur_list[random_aug_blur_idx],
        A.RandomBrightnessContrast(brightness_limit=(-0.05, 0.05), contrast_limit=(-0.05, 0.05), p=0.5),
    ])

    transformed_img = transform(image=img)['image']
    return transformed_img

def aug_data_detect(input_path, output_path, label_ext='json'):
    input_imgs_path = os.path.join(input_path)
    input_labels_path = os.path.join(input_path)

    output_imgs_path = os.path.join(output_path)
    output_labels_path = os.path.join(output_path)
    create_folder(output_path)
    create_folder(output_imgs_path)
    create_folder(output_labels_path)


    all_names = os.listdir(input_imgs_path)
    img_names = [n for n in all_names if _is_image_file(n)]

    for img_name in tqdm(img_names):
        img_path = os.path.join(input_imgs_path, img_name)
        stem, _ = os.path.splitext(img_name)
        label_name = stem + '.' + label_ext
        label_path = os.path.join(input_labels_path, label_name)

        img = cv2.imread(img_path)
        if img is None:
            print(f"[WARN] Không đọc được ảnh: {img_path}. Bỏ qua.")
            continue

        transformed_img = None
        try:
            transformed_img = blur_aug(img)
        except Exception as e:
            print(f"[WARN] Lỗi augment {img_name}: {e}. Sẽ chỉ copy ảnh gốc.")

        output_img_path = os.path.join(output_imgs_path, img_name)
        shutil.copy2(img_path, output_img_path)

        if os.path.isfile(label_path):
            output_label_path = os.path.join(output_labels_path, label_name)
            shutil.copy2(label_path, output_label_path)
        else:
            print(f"[WARN] Thiếu label: {label_path} cho {img_name}.")


        if transformed_img is not None:
            aug_name = stem + '_aug'
            aug_img_name = aug_name + '.jpg'
            aug_img_path = os.path.join(output_imgs_path, aug_img_name)
            ok = cv2.imwrite(aug_img_path, transformed_img)
            if not ok:
                print(f"[WARN] Ghi ảnh augment thất bại: {aug_img_path}")
            if os.path.isfile(label_path):
                aug_label_name = aug_name + '.' + label_ext
                aug_label_path = os.path.join(output_labels_path, aug_label_name)
                shutil.copy2(label_path, aug_label_path)
