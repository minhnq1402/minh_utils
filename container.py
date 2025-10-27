import os
import cv2 
import numpy as np 
from ultralytics import YOLO

MODEL_PATH = '/media/edabk/IOTK68/Working_space_phuc/quangminh/trainning_src/models/Number_box6/weights/best.pt'
SOURCE_PATH = '/media/edabk/IOTK68/Working_space_phuc/quangminh/Tong_data/images/20250715_090452.jpg'
BASE_OUTPUT_DIR = 'results' 
IMAGE_OUTPUT_DIR = os.path.join(BASE_OUTPUT_DIR, 'images')
POSITION_OUTPUT_DIR = os.path.join(BASE_OUTPUT_DIR, 'position')

VALID_IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')

VIRTUAL_WIDTH = 1000.0
VIRTUAL_HEIGHT = 1000.0

VIRTUAL_ROW_THRESHOLD = VIRTUAL_HEIGHT / 15.0

def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.array([p[1] - p[0] for p in pts]) 
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def process_single_image(model, image_path, image_name_base):
    try:
        image_original = cv2.imread(image_path)
        if image_original is None:
            print(f"  [ERROR] Failed to read image file: {image_path}")
            return
    except Exception as e:
        print(f"  [ERROR] Image load exception on {image_path}: {e}")
        return

    print("  [INFO] stage 1: load model")
    results = model(image_original, verbose=False)

    original_boxes_data = []
    original_centers_list = []
    
    for result in results:
        if result.obb is None or len(result.obb) == 0:
            continue
            
        points_list = result.obb.xyxyxyxy.cpu().numpy()
        classes_list = result.obb.cls.cpu().numpy()
        
        for i, points_8 in enumerate(points_list):
            points_4x2 = points_8.reshape((4, 2)).astype(np.float32)
            center = np.mean(points_4x2, axis=0)
            class_id = int(classes_list[i])
            
            original_boxes_data.append( (points_4x2, class_id) )
            original_centers_list.append( center )

    if not original_centers_list:
        print("  [WARN] Không tìm thấy đối tượng nào.")
        return

    print("  [INFO] Stage 2: grid orientation...")
    centers_np = np.array(original_centers_list, dtype="float32")
    rect = cv2.minAreaRect(centers_np) 
    src_corners = cv2.boxPoints(rect)
    src_corners_sorted = order_points(src_corners)
    dst_corners = np.array([
        [0, 0], [VIRTUAL_WIDTH - 1, 0],
        [VIRTUAL_WIDTH - 1, VIRTUAL_HEIGHT - 1], [0, VIRTUAL_HEIGHT - 1]
    ], dtype="float32")
    M = cv2.getPerspectiveTransform(src_corners_sorted, dst_corners)
    print("  [INFO] Stage 3: transform position...")

    centers_np_reshaped = np.array([original_centers_list], dtype="float32")
    transformed_centers = cv2.perspectiveTransform(centers_np_reshaped, M)[0]
    combined_data = []

    for i, data in enumerate(original_boxes_data):
        points, cid = data
        trans_x, trans_y = transformed_centers[i]
        combined_data.append( (points, cid, trans_x, trans_y) )
    combined_data.sort(key=lambda box: box[3])
    all_rows = []
    current_row = []
    last_y_center = combined_data[0][3]
    
    for box_data in combined_data:
        current_y_center = box_data[3]
        if abs(current_y_center - last_y_center) < VIRTUAL_ROW_THRESHOLD:
            current_row.append(box_data)
        else:
            current_row.sort(key=lambda box: box[2])
            all_rows.append(current_row)
            current_row = [box_data]
            last_y_center = current_y_center
    if current_row:
        current_row.sort(key=lambda box: box[2])
        all_rows.append(current_row)
    print(f"  [INFO] Stage 3: đã sắp xếp {len(all_rows)} hàng.")

    object_count = 0

    for r_idx, row in enumerate(all_rows):
        h_index = r_idx + 1 
        for c_idx, box_data in enumerate(row):
            c_index = c_idx + 1
            object_count += 1
            points_4x2, class_id, trans_x, trans_y = box_data
            try:
                class_name = model.names[class_id]
            except Exception:
                class_name = f"id_{class_id}"
            src_points = order_points(points_4x2)
            (tl, tr, br, bl) = src_points
            widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
            widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
            max_width = int(max(widthA, widthB))
            heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
            heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
            max_height = int(max(heightA, heightB))
            if max_width <= 0 or max_height <= 0:
                print(f"    [WARN] Skipping H{h_index} C{c_index}: Invalid dimensions")
                continue
            dst_points_crop = np.array([
                [0, 0], [max_width - 1, 0],
                [max_width - 1, max_height - 1], [0, max_height - 1]
            ], dtype="float32")
            M_crop = cv2.getPerspectiveTransform(src_points, dst_points_crop)
            cropped_image = cv2.warpPerspective(image_original, M_crop, (max_width, max_height))
            base_filename = f"{image_name_base}_H{h_index}_C{c_index}_class_{class_name}"
            image_save_path = os.path.join(IMAGE_OUTPUT_DIR, f"{base_filename}.jpg")
            cv2.imwrite(image_save_path, cropped_image)
            coord_save_path = os.path.join(POSITION_OUTPUT_DIR, f"{base_filename}.txt")
            with open(coord_save_path, 'w') as f:
                f.write(f"{h_index} {c_index}")

    print(f"  [SUCCESS]  {object_count} đối tượng và tọa độ.")

def main():
    print(f"[BOOT] Loading model from: {MODEL_PATH}")
    try:
        model = YOLO(MODEL_PATH)
        print("[BOOT] Model loaded successfully.")
    except Exception as e:
        print(f"[FATAL] Model load failed: {e}")
        return

    os.makedirs(IMAGE_OUTPUT_DIR, exist_ok=True)
    print(f"[INIT] Image output directory set: {IMAGE_OUTPUT_DIR}")
    os.makedirs(POSITION_OUTPUT_DIR, exist_ok=True)
    print(f"[INIT] Position output directory set: {POSITION_OUTPUT_DIR}")

    processed_count = 0
    
    if os.path.isdir(SOURCE_PATH):
        print(f"\n[INIT] Scanning source directory: {SOURCE_PATH}")
        file_list = sorted(os.listdir(SOURCE_PATH))
        total_files = len(file_list)
        
        for i, image_name in enumerate(file_list):
            if image_name.lower().endswith(VALID_IMAGE_EXTENSIONS):
                full_image_path = os.path.join(SOURCE_PATH, image_name)
                image_name_base = os.path.splitext(image_name)[0]
                
                print(f"\n[PROCESS] Processing file {i+1}/{total_files}: {image_name}")
                
                try:
                    process_single_image(model, full_image_path, image_name_base)
                    processed_count += 1
                except Exception as e:
                    print(f"  [ERROR] Unhandled exception on {image_name}: {e}")
            else:
                print(f"[SKIP] Skipping non-image file: {image_name}")

    elif os.path.isfile(SOURCE_PATH):
        print(f"\n[INIT] Processing single file: {SOURCE_PATH}")
        image_name = os.path.basename(SOURCE_PATH)
        
        if image_name.lower().endswith(VALID_IMAGE_EXTENSIONS):
            full_image_path = SOURCE_PATH
            image_name_base = os.path.splitext(image_name)[0]
            
            print(f"\n[PROCESS] Processing file 1/1: {image_name}")
            
            try:
                process_single_image(model, full_image_path, image_name_base)
                processed_count += 1
            except Exception as e:
                print(f"  [ERROR] Unhandled exception on {image_name}: {e}")
        else:
            print(f"[SKIP] Skipping non-image file: {image_name}")
            
    else:
        print(f"[FATAL] Source path not found: {SOURCE_PATH}")
        return

    print(f"\n[END] Batch processing complete.")
    print(f"[INFO] Total images processed: {processed_count}")


if __name__ == "__main__":
    main()