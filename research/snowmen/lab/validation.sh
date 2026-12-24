set -eu
cd "$(dirname "$0")/.."
./py "$PWD/lab/seat_geometry.py" >runs/seat_geometry_final.log
./py "$PWD/lab/validate_rgb.py" >runs/validate_final.log
./py "$PWD/lab/calibration.py" >runs/calibration_final.log
