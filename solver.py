# solver.py

def find_empty(board):
    """Boş hücreyi bul (0 olan)."""
    for i in range(9):
        for j in range(9):
            if board[i][j] == 0:
                return (i, j)  # satır, sütun
    return None


def is_valid(board, num, pos):
    """Satır, sütun ve 3x3 kutu kuralını kontrol eder."""
    # Satır
    for j in range(9):
        if board[pos[0]][j] == num and pos[1] != j:
            return False

    # Sütun
    for i in range(9):
        if board[i][pos[1]] == num and pos[0] != i:
            return False

    # 3x3 kutu
    box_x = pos[1] // 3
    box_y = pos[0] // 3
    for i in range(box_y * 3, box_y * 3 + 3):
        for j in range(box_x * 3, box_x * 3 + 3):
            if board[i][j] == num and (i, j) != pos:
                return False

    return True


def solve(board):
    """Backtracking algoritması."""
    find = find_empty(board)
    if not find:
        return True  # tamamlandı
    row, col = find

    for i in range(1, 10):
        if is_valid(board, i, (row, col)):
            board[row][col] = i

            if solve(board):
                return True

            board[row][col] = 0  # geri dön (backtrack)

    return False


def print_board(board):
    """Sudoku'yu ekrana yazdır."""
    for i in range(9):
        if i % 3 == 0 and i != 0:
            print("- - - - - - - - - - - -")

        for j in range(9):
            if j % 3 == 0 and j != 0:
                print("| ", end="")

            if j == 8:
                print(board[i][j])
            else:
                print(str(board[i][j]) + " ", end="")
