"""Camera rig for the phone stand-in photos (2026-11-27, car on grass, front yard).

World frame: origin on the ground under the car's centre, x forward, y left, z up (metres).
SN95 convertible: 4.61 m long, 1.82 m wide, 2.57 m wheelbase. Positions are standard-placement
estimates (no tape measurements); tilts were read off each photo's horizon line.

Phone ultrawide (0.5x, shape correction on): 13 mm-equivalent -> ideal pinhole with
f = 13 / 43.27 * image diagonal (about 106 deg horizontal on 4:3).
"""
CAR = {"length": 4.61, "width": 1.82, "front": 2.30, "rear": -2.31, "body_z": (0.17, 0.95)}

# name: (file, x, y, z, yaw_deg [0 = forward, +90 = left], pitch_deg [negative = down])
CAMERAS = {
    "front":             ("front-grill.jpg",             2.27,  0.00, 0.55,    0, -27),
    "rear":              ("back.jpg",                   -2.25,  0.00, 0.88,  180, -37),
    "left":              ("driver-standard.jpg",         0.55,  0.97, 0.95,   90, -37),
    "left-fwd":          ("driver-forward-shift.jpg",    0.55,  0.97, 0.95,   45, -38),
    "left-back":         ("driver-back-shift.jpg",       0.55,  0.97, 0.95,  135, -39),
    "right":             ("passenger-standard.jpg",      0.55, -0.97, 0.95,  -90, -42),
    "right-fwd":         ("passenger-forward-shift.jpg", 0.55, -0.97, 0.95,  -45, -28),
    "right-back":        ("passenger-back-shift.jpg",    0.55, -0.97, 0.95, -135, -32),
    "dash":              ("dash-wide.jpg",               0.35,  0.00, 1.15,    0,   9),
}

# Rigs to compare: what the planned 4-camera fisheye rig covers vs all phone shots.
RIGS = {
    "4cam": ["front", "rear", "left", "right"],
    "all":  ["front", "rear", "left", "left-fwd", "left-back", "right", "right-fwd", "right-back", "dash"],
}

# Distance (m) from the car centre to the nearest tall stuff, by azimuth (deg, 0 = ahead, +90 = left),
# eyeballed from the photos: house/garage ahead, driveway cars close on the left, field behind.
WALL = [(0, 13), (35, 10), (70, 4.2), (110, 4.2), (150, 6), (180, 22), (215, 18), (250, 9),
        (290, 8), (325, 11), (360, 13)]
