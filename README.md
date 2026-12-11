# Tic-Tac-Toe
Robtoics Final Project: Uses computer vision and inverse kinematics to play tic tac toe with a robot leg. 

## Requirements
* Python 3.10 (conda env `rbt350_ho3`, see setup below), then `pip install -e .`
* OpenCV: `opencv-contrib-python==4.10.0.84` (installed by `setup.py`). It works with numpy 1.24 and 2.x.
  * Install **only** the contrib package. If `opencv-python` is also installed, the two overwrite each other's `cv2` and `cv2.aruco` breaks. Fix: `pip uninstall -y opencv-python opencv-contrib-python` then `pip install opencv-contrib-python==4.10.0.84`.
* A webcam (the laptop camera is the robot's only sensor).

## Stage 1: Vision
Code lives in `reacher/tictactoe/` (`config.py`, `camera.py`, `calibration.py`, `vision.py`). Settings such as camera index, HSV ranges and thresholds are in `config.py`. Run every tool from the repo root, in this order:

1. **Print the markers:** `python -m reacher.tictactoe.tools.make_markers` saves `aruco_markers.png`. Print it at 100% scale, cut out the 4 markers (keep the white border), and put one at each board corner: ID 0 top-left, 1 top-right, 2 bottom-right, 3 bottom-left (from the camera's view). Each marker's inner corner should touch that corner of the grid.
2. **Check the camera:** `python -m reacher.tictactoe.tools.test_camera [camera_index]` shows the live feed with resolution and FPS.
3. **Tune piece colors:** `python -m reacher.tictactoe.tools.tune_hsv [camera_index]`. Move the sliders until only the piece shows in the mask, press `p`, and paste the printed range into `RED_HSV_RANGES` / `BLUE_HSV_RANGES` in `config.py`. Red needs two ranges (near hue 0 and near 179).
4. **Run the pipeline:** `python -m reacher.tictactoe.tools.vision_demo [camera_index]` shows the camera with detected markers, the top-down board with detected pieces (red = `H` human, blue = `R` robot), and STABLE/MOVING. It prints the board state when it changes. Keys: `q` quit, `c` recalibrate, `s` save a snapshot to `snapshots/`.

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
