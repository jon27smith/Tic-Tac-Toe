import cv2 as cv
import numpy as np

BOARD_SIZE = 450  # Straightened board will be 450 x 450 pixels.

state = {
    "selecting": False,
    "corners": [],
    "snapshot": None,
    "transform": None,
}


def on_mouse(event, x, y, flags, userdata):
    """Record a corner when you click the camera window."""
    if event == cv.EVENT_LBUTTONDOWN and state["selecting"]:
        if len(state["corners"]) < 4:
            state["corners"].append((x, y))
            print(f"Corner {len(state['corners'])}: ({x}, {y})")


cap = cv.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open the camera. Try changing 0 to 1.")

cv.namedWindow("Camera")
cv.setMouseCallback("Camera", on_mouse)

try:
    while True:
        success, frame = cap.read()

        if not success:
            print("Could not read a camera frame")
            break

        board_image = None

        if state["selecting"]:
            # Show a frozen frame while you click the four corners.
            display = state["snapshot"].copy()

            for number, (x, y) in enumerate(state["corners"], start=1):
                cv.circle(display, (x, y), 5, (0, 255, 0), -1)
                cv.putText(
                    display,
                    str(number),
                    (x + 8, y - 8),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

            if len(state["corners"]) == 4:
                source = np.float32(state["corners"])

                destination = np.float32([
                    [0, 0],
                    [BOARD_SIZE - 1, 0],
                    [BOARD_SIZE - 1, BOARD_SIZE - 1],
                    [0, BOARD_SIZE - 1],
                ])

                state["transform"] = cv.getPerspectiveTransform(
                    source, destination
                )
                state["selecting"] = False

                selected_board = cv.warpPerspective(
                    state["snapshot"],
                    state["transform"],
                    (BOARD_SIZE, BOARD_SIZE),
                )

                saved = cv.imwrite("board_only.png", selected_board)
                print(
                    "Saved board_only.png"
                    if saved else "Could not save board image"
                )

        else:
            display = frame.copy()

            if state["transform"] is not None:
                # Straighten the board in each new camera frame.
                board_image = cv.warpPerspective(
                    frame,
                    state["transform"],
                    (BOARD_SIZE, BOARD_SIZE),
                )

                height, width = board_image.shape[:2]
                grid_display = board_image.copy()
                cells = []

                for row in range(3):
                    row_cells = []

                    for col in range(3):
                        x1 = col * width // 3
                        x2 = (col + 1) * width // 3
                        y1 = row * height // 3
                        y2 = (row + 1) * height // 3

                        # Keep the actual pixels of this square.
                        cell_image = board_image[y1:y2, x1:x2]
                        row_cells.append(cell_image)

                        # Draw on the display copy only.
                        cv.rectangle(
                            grid_display,
                            (x1, y1),
                            (x2 - 1, y2 - 1),
                            (0, 255, 0),
                            2,
                        )

                        square_number = row * 3 + col + 1
                        cv.putText(
                            grid_display,
                            str(square_number),
                            (x1 + 10, y1 + 27),
                            cv.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2,
                        )

                    cells.append(row_cells)

                cv.imshow("Board with 9 squares", grid_display)

                # Later:
                # cells[0][0] contains the top-left square's pixels.
                # cells[1][1] contains the center square's pixels.
                # cells[2][2] contains the bottom-right square's pixels.

        cv.imshow("Camera", display)
        key = cv.waitKey(1) & 0xFF

        if key == ord("b"):
            state["snapshot"] = frame.copy()
            state["corners"] = []
            state["transform"] = None
            state["selecting"] = True
            print("Click top-left, top-right, bottom-right, bottom-left.")

        elif key == ord("s"):
            if board_image is None:
                print("Select the board first by pressing B.")
            else:
                saved = cv.imwrite("board_only.png", board_image)
                print(
                    "Saved board_only.png"
                    if saved else "Could not save board image"
                )

        elif key == ord("q"):
            break

finally:
    cap.release()
    cv.destroyAllWindows()