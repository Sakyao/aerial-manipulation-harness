"""Measured in metres. Shared by the stills and the physical work orders."""
from random import Random


JOBS = ("R1", "R2", "R3")
WALL = (-.181, .45, 3.05)
SPARE = (-1.205, -1.445, .942)
RETURN = (-1.205, -.975, .942)
HOME = {"wall": WALL, "spare": SPARE, "return": RETURN}
OVERVIEW = ((-5.52, -2.85, 2.17), (-.90, -.07, 1.62))
FOCAL_MM = 17.2
PROFILES = ("fixed", "seeded")


def fixtures(seed, profile):
    """Choose the physical station before reset, independently of the work order.

    Keep the fitting on the same lintel and translate the entire trolley.
    Integer millimetres make the recorded positions unambiguous. This is
    independent of the expert camera perturbation used by the fixed suite.
    """
    if type(seed) is not int or seed < 0 or profile not in PROFILES:
        raise ValueError("Expected a registered industrial layout and nonnegative seed")
    if profile == "fixed":
        return HOME.copy()
    rng = Random(f"high-fixtures/{seed}")
    wall_y = rng.randint(-180, 180)
    cart_x, cart_y = rng.randint(-60, 60), rng.randint(-80, 80)

    def shift(point, dx, dy):
        return round(point[0]+dx/1000, 3), round(point[1]+dy/1000, 3), point[2]

    return {"wall": shift(WALL, 0, wall_y),
            "spare": shift(SPARE, cart_x, cart_y),
            "return": shift(RETURN, cart_x, cart_y)}
