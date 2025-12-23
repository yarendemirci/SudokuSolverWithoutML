# Sudoku Solver & Image Recognizer

A Python project that solves Sudoku puzzles programmatically or by recognizing them from images using OpenCV. This tool combines computer vision for board extraction with a backtracking algorithm for solving.

## Features

- **Backtracking Solver**: Efficiently solves standard 9x9 Sudoku puzzles.
- **Image Recognition**: Detects and extracts Sudoku boards from photos (using `sudoku1.jpg` as the default input).
- **Digit Recognition**: Uses template matching with smart resizing to identify digits in the grid.
- **Visual Feedback**: Displays the detected board, warped view, and the solved result.

## Prerequisites

Ensure you have Python 3.x installed along with the following libraries:

- **OpenCV** (`opencv-python`)
- **NumPy** (`numpy`)

## Installation

Install the required dependencies using pip:

```bash
pip install opencv-python numpy
```

## Setup

1.  **Project Files**:
    - `sudokuimagesolver.py`: The main script for image-based solving.
    - `solver.py`: Contains the core logic for checking validity and solving the grid (logic is also embedded in the main script).
    - `Templates/`: A directory containing digit images (`1.jpg` to `9.jpg`) used for template matching. **This folder is required.**

2.  **Input Image**:
    - Place your Sudoku image in the project root directory and name it `sudoku1.jpg` (or update line 307 in `sudokuimagesolver.py` to match your filename).

## Usage

Run the image solver script:

```bash
python sudokuimagesolver.py
```

### How it Works
1.  **Preprocessing**: The image is loaded, converted to grayscale, and thresholded.
2.  **Board Detection**: Finds the largest contour (the puzzle grid) and applies a perspective transform to flatten it.
3.  **Digit Recognition**: Splits the grid into 81 cells and matches each cell against the templates in the `Templates/` folder.
4.  **Solving**: Runs a backtracking algorithm to fill in the empty cells.
5.  **Result**: Prints the detected board and the solution to the terminal.

## Troubleshooting

- **"Templates folder does not exist"**: Ensure the `Templates` folder is in the same directory as the script.
- **"Sudoku grid not found"**: Ensure the image has good lighting and the board is clearly visible against the background.
- **Recognition Errors**: If digits are misread, ensure your `Templates` images are clear and match the font style of the puzzle as closely as possible.
