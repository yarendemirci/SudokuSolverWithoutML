import cv2
import numpy as np
import os

TARGET_SIZE = (43, 43)

def smart_resize(img, target_size=(43, 43), padding=6):
    if img is None or img.size == 0:
        return np.zeros(target_size, dtype=np.uint8)

    t_h, t_w = target_size
    inner_h = t_h - (2 * padding)
    inner_w = t_w - (2 * padding)

    h, w = img.shape
    scale = min(inner_h / h, inner_w / w)
    new_h, new_w = int(h * scale), int(w * scale)

    if new_h <= 0: new_h = 1
    if new_w <= 0: new_w = 1

    resized = cv2.resize(img, (new_w, new_h))
    canvas = np.zeros(target_size, dtype=np.uint8)
    y_off = (t_h - new_h) // 2
    x_off = (t_w - new_w) // 2
    y_end = y_off + new_h
    x_end = x_off + new_w

    canvas[y_off:y_end, x_off:x_end] = resized

    return canvas
def find_empty(board):
    for i in range(9):
        for j in range(9):
            if board[i][j] == 0: return (i, j)
    return None


def is_valid(board, num, pos):
    # Row check
    for j in range(9):
        if board[pos[0]][j] == num and pos[1] != j: return False
    # Column check
    for i in range(9):
        if board[i][pos[1]] == num and pos[0] != i: return False
    # 3x3 Box check
    box_x, box_y = pos[1] // 3, pos[0] // 3
    for i in range(box_y * 3, box_y * 3 + 3):
        for j in range(box_x * 3, box_x * 3 + 3):
            if board[i][j] == num and (i, j) != pos: return False
    return True


def solve(board):
    find = find_empty(board)
    if not find: return True
    row, col = find
    for i in range(1, 10):
        if is_valid(board, i, (row, col)):
            board[row][col] = i
            if solve(board): return True
            board[row][col] = 0
    return False

def print_board(board):
    for i in range(9):
        if i % 3 == 0 and i != 0: print("- - - - - - - - - - - -")
        for j in range(9):
            if j % 3 == 0 and j != 0: print("| ", end="")
            if j == 8:
                print(board[i][j])
            else:
                print(str(board[i][j]) + " ", end="")

def load_templates():
    templates = {}
    template_dir = "Templates"  # Folder name

    if not os.path.exists(template_dir):
        print(f"ERROR: '{template_dir}' folder does not exist. Please create it and place 1.jpg...9.jpg inside.")
        return {}

    print(f"Processing templates...")

    for i in range(1, 10):
        path = os.path.join(template_dir, f"{i}.jpg")
     
        if not os.path.exists(path):
            path = os.path.join(template_dir, f"{i}.png")

        if not os.path.exists(path):
            print(f"WARNING: {i}.jpg or {i}.png is missing!")
            continue

        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if img[0, 0] > 127:
            _, img_thresh = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)
        else:
            _, img_thresh = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(img_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            img_thresh = img_thresh[y:y + h, x:x + w]  # Crop only the digit

        # SMART RESIZE (Adding padding)
        templates[i] = smart_resize(img_thresh, TARGET_SIZE, padding=6)

    return templates

def recognize_digit(cell, templates):

    if len(cell.shape) > 2:
        cell = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(cell, 100, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours: return 0

    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)

    if area < 60: return 0

    x, y, w, h = cv2.boundingRect(c)
    h_cell, w_cell = cell.shape

    if w > w_cell * 0.8 or h > h_cell * 0.8:
        return 0
    if x < 2 or y < 2:  # Too close to the edge
        return 0
  
    digit_roi = thresh[y:y + h, x:x + w]

    final_digit = smart_resize(digit_roi, TARGET_SIZE, padding=6)

    best_match_val = 1.0  # For SQDIFF, smaller value is better
    best_digit = 0

    for digit, template in templates.items():
        res = cv2.matchTemplate(final_digit, template, cv2.TM_SQDIFF_NORMED)
        min_val, _, _, _ = cv2.minMaxLoc(res)

        if min_val < best_match_val:
            best_match_val = min_val
            best_digit = digit
    if best_match_val < 0.45:
        return best_digit

    return 0

def preprocess_image(img_path):
    image = cv2.imread(img_path)
    if image is None:
        raise FileNotFoundError(f"File not found: {img_path}")

    image = cv2.copyMakeBorder(image, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(0, 0, 0))

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)  


    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)
    return image, thresh

def find_largest_contour(thresh):
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_area = 0
    best_cnt = None

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 1000:  # Min area filter
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if area > max_area and len(approx) == 4:
                best_cnt = approx
                max_area = area
    return best_cnt

def reorder(points):
    """Orders corner points as Top-Left, Top-Right, Bottom-Right, Bottom-Left"""
    points = points.reshape((4, 2))
    new_points = np.zeros((4, 2), dtype=np.float32)

    add = points.sum(1)
    new_points[0] = points[np.argmin(add)]  # Top-Left (Smallest sum)
    new_points[2] = points[np.argmax(add)]  # Bottom-Right (Largest sum)

    diff = np.diff(points, axis=1)
    new_points[1] = points[np.argmin(diff)]  # Top-Right (Smallest diff)
    new_points[3] = points[np.argmax(diff)]  # Bottom-Left (Largest diff)

    return new_points

def extract_warped_board(image, points):
    points = reorder(points)
    pts1 = np.float32(points)
    target = 450  # Output size (multiple of 9 for easy splitting)
    pts2 = np.float32([[0, 0], [target, 0], [target, target], [0, target]])

    matrix = cv2.getPerspectiveTransform(pts1, pts2)
    result = cv2.warpPerspective(image, matrix, (target, target))

    # Process warped image (to read digits)
    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)

    _, result_thresh = cv2.threshold(gray, 140, 255, cv2.THRESH_BINARY_INV)

    return result, result_thresh

def split_cells_and_recognize(warped_thresh, templates):
    board = []
    # Split image into 9x9 grid
    rows = np.vsplit(warped_thresh, 9)

    for r_idx, r in enumerate(rows):
        cols = np.hsplit(r, 9)
        row_data = []
        for c_idx, cell in enumerate(cols):
            h, w = cell.shape
            margin = 5 
            cell_clean = cell[margin:h - margin, margin:w - margin]
            num = recognize_digit(cell_clean, templates)
            row_data.append(num)
        board.append(row_data)
    return board

# --- MAIN ---
if __name__ == "__main__":
    templates = load_templates()

    if templates:
        try:
            path = "sudoku1.jpg"  # Write your image filename here

            if not os.path.exists(path):
                print(f"ERROR: '{path}' file not found in project folder!")
            else:
                # 2. Process Image
                img, thresh = preprocess_image(path)

                # 3. Find Sudoku Board
                biggest = find_largest_contour(thresh)

                if biggest is not None:
                    print("Sudoku board found, aligning...")
                    warped_color, warped_thresh = extract_warped_board(img, biggest)

                    # Show user what we see
                    cv2.imshow("Detected Board (Black & White)", warped_thresh)

                    # 4. Split Cells and Read Digits
                    print("Reading digits...")
                    board = split_cells_and_recognize(warped_thresh, templates)

                    print("\n--- DETECTED SUDOKU ---")
                    print_board(board)

                    # 5. Try Solution
                    print("\n--- SOLUTION ---")
                    # Make a copy before solving so original board isn't modified
                    board_to_solve = [row[:] for row in board]

                    if solve(board_to_solve):
                        print("SUCCESS: Sudoku solved!")
                        print_board(board_to_solve)
                    else:
                        print("ERROR: Solution not found. Likely a misread digit.")

                    cv2.destroyAllWindows()
                else:
                    print("ERROR: Sudoku grid not found! Check lighting.")

        except Exception as e:
            print(f"An unexpected error occurred: {e}")
    else:
        print("Process cancelled because templates could not be loaded.")