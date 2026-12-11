# Tic-Tac-Toe
Robtoics Final Project: Uses computer vision and inverse kinematics to play tic tac toe with a robot leg. 

## Requirements
* Python 3.10 (conda env `rbt350_ho3`, see setup below), then `pip install -e .`
* OpenCV: `opencv-contrib-python==4.10.0.84` (installed by `setup.py`). It works with numpy 1.24 and 2.x.
  * Install **only** the contrib package. If `opencv-python` is also installed, the two overwrite each other's files and `cv2` breaks. Fix: `pip uninstall -y opencv-python opencv-contrib-python` then `pip install opencv-contrib-python==4.10.0.84`.
* A webcam (the laptop camera is the robot's only sensor).

## How a game goes
1. Put the board (black `#` grid on white paper) where the camera can see it. The program finds the board on its own (no markers) and outlines it in green.
2. The robot taps the 4 corners: top-left, top-right, bottom-right, bottom-left, as seen in the camera window. That means **your turn**. You always go first.
3. You play **blue** circles. The robot waits until the board has been still for about a second and shows one new blue piece.
4. The robot taps the square it wants. Put a **pink** circle there for it, then play your next blue piece.
5. The game ends at 3 in a row or a full board. Clear all the pieces; after 5 s of an empty board the robot taps the corners again and a new game starts.

Code lives in `reacher/tictactoe/`:
* `calibration.py` finds the board from its grid lines.
* `vision.py` reads blue and pink pieces.
* `game.py` holds the rules and the robot's moves (minimax, never loses).
* `arm.py` handles the corner registration and moves the tip with the course IK (`inverse_kinematics.calculate_inverse_kinematics`).
* `play.py` is the game loop.

All settings (camera index, colors, hover height, speeds, timings) are in `config.py`.

## Setup and running
Run everything from the repo root, in the conda env.

1. **Check the camera:** `python -m reacher.tictactoe.tools.test_camera [camera_index]`
2. **Check the board and tune colors:** `python -m reacher.tictactoe.tools.vision_demo [camera_index]`. The board should be outlined in green, and pieces should show as `H` (blue) and `R` (pink). If a color is missed, run `python -m reacher.tictactoe.tools.tune_hsv [camera_index]`: move the sliders until only the piece shows, press `p`, and paste the range into `BLUE_HSV_RANGES` / `PINK_HSV_RANGES` in `config.py`. If the board is not found, press `b` and click its 4 corners.
3. **Teach the robot where the board is** (each time the board or robot moves): `python -m reacher.tictactoe.tools.teach_corners`. The leg goes limp. Guide the foot tip onto each corner that the camera window circles in red, and press SPACE at each one. Then move the leg to a rest pose that doesn't block the camera, and press SPACE again. This saves `robot_calibration.json` and can test-tap the corners and the center with IK.
4. **Play:** `python -m reacher.tictactoe.play`. Options: `--camera 1`, `--mistake_rate 0.2` (the robot sometimes plays a random move so you can win), and `--sim` (PyBullet leg instead of the real one, real camera). Keys: `q` quit, `c` find the board again, `b` click the board corners by hand, `n` new game now.

---

# RBT350-Fall25-H03

### Prerequisites
* OS: Mac / Linux / Windows
* Python
* Git

##### Windows-only setup
The PyBullet simulator requires Microsoft Visual C++ to compile on Windows. You can find the download link for the build tools here. Once you have that installed, run the program and select the option for "Desktop development with C++". Leave all the "optional" downloads checked and download the packages. It will be quite a large download.

### Seup the codebase
```
git clone https://github.com/UT-Austin-RobIn/RBT350-Fall25-H03.git
cd RBT350-Fall25-H03
```

### Conda environment setup
Check if you already have conda. Type "conda" on the terminal and you should see an output similar to following:
```
usage: conda [-h] [-V] command ...

conda is a tool for managing and deploying applications, environments and packages.

Options:

positional arguments:
  command
    clean             Remove unused packages and caches.
    compare           Compare packages between conda environments.
    config            Modify configuration values in .condarc. This is modeled after the git config command. Writes to the user .condarc file
                      (/Users/arpit/.condarc) by default. Use the --show-sources flag to display all identified configuration locations on your
                      computer.
    create            Create a new conda environment from a list of specified packages.
    info              Display information about current conda install.
    init              Initialize conda for shell interaction.
    install           Installs a list of packages into a specified conda environment.
    list              List installed packages in a conda environment.
    package           Low-level conda package utility. (EXPERIMENTAL)
    remove (uninstall)
                      Remove a list of packages from a specified conda environment.
    rename            Renames an existing environment.
    run               Run an executable in a conda environment.
    search            Search for packages and display associated information.The input is a MatchSpec, a query language for conda packages. See
                      examples below.
    update (upgrade)  Updates conda packages to the latest compatible version.
    notices           Retrieves latest channel notifications.

options:
  -h, --help          Show this help message and exit.
  -V, --version       Show the conda version number and exit.

conda commands available from other packages (legacy):
  env
```

If you did not get an output similar to the above, install miniconda through [this link](https://docs.anaconda.com/miniconda/#quick-command-line-install). Once that's done, create a conda environment for the project by running the terminal commands below. If you're on Windows, you will need to do this in the Anaconda Prompt Terminal. Those on Linux and MacOS can run the commands in a regular terminal. 
```
conda create -n rbt350_ho3 python=3.10
conda activate rbt350_ho3
pip install -e .
```

### Running the code
```
python reacher/reacher_manual_control.py
```
