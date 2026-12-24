"""Winter bench estimates in SI units. No grip state or object attachment."""
import math

# Kelvin-Voigt normal contact per solver point. A single point on each jaw
# gives about 0.5 mm indentation at 10 N. These are hypotheses for calibration.
STALL_N = 10.0
STIFFNESS_N_M = 20000.0
DAMPING_NS_M = 25.0
# TGS uses sqrt(length * penetration) as the moment arm on a single anchor.
# Estimate the equivalent Coulomb moment arm of a Hertz pressure disk:
# (3 pi / 16) sqrt(R * indentation), with fixed reference curvature R=35 mm.
# Use the same rubber in all tasks, independent of the object being gripped.
TORSION_LENGTH_M = (3 * math.pi / 16)**2 * 0.035
MIN_ARM_M = 0.0
