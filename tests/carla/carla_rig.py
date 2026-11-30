"""CARLA testbed: the Mustang with YOUR 4-camera fisheye rig + a ground-truth chase camera, driving in traffic.

Synchronous mode at 10 Hz. Ego = vehicle.ford.mustang on autopilot (Traffic Manager), NPC cars + pedestrians.
Each fisheye = 6 pinhole cube faces (90°) stitched into a 190° equidistant fisheye (CARLA 0.9.15 has no fisheye
sensor). Mount points from tests/t4/rig.py (front grille, trunk lip, under each mirror). The chase camera is a real
CARLA camera at exactly the viewer's chase pose (9.1 m behind, 4.5 m up, looking at (0.5, 0, 0.4)), so every
pipeline can be scored against the truth. Also saved: chase depth (GT), ego pose per frame, rig calibration.

    python carla_rig.py <out_dir> [n_frames] [town] [seed]
"""
import json, math, os, queue, sys, time
import numpy as np, cv2
import carla

out = sys.argv[1]; NF = int(sys.argv[2]) if len(sys.argv) > 2 else 200
TOWN = sys.argv[3] if len(sys.argv) > 3 else "Town10HD_Opt"; SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 0
WEATHER = sys.argv[5] if len(sys.argv) > 5 else "ClearNoon"; N_NPC = int(os.environ.get("N_NPC", "80"))
os.makedirs(out, exist_ok=True)
FACE = 768                                    # cube face resolution
ROLL_SIGN = float(os.environ.get("ROLL_SIGN", "-1"))   # UE roll is left-handed: flip
FW, FH = 1280, 960                            # fisheye image size
FISH_FOV = 190.0
f_fish = (FW / 2) / math.radians(FISH_FOV / 2)  # equidistant: r = f * theta
CW, CH, CFOV_V = 1280, 720, 70.0              # chase camera (vertical fov as in the viewer)
CFOV_H = math.degrees(2 * math.atan(math.tan(math.radians(CFOV_V / 2)) * CW / CH))

# rig (our frame: x fwd, y LEFT, z up; yaw 0 = fwd, +90 = left; pitch negative = down) → CARLA (y RIGHT, yaw +right)
RIG = {"front": (2.27, 0.00, 0.55, 0, -27), "rear": (-2.25, 0.00, 0.88, 180, -37),
       "left": (0.55, 0.97, 0.95, 90, -37), "right": (0.55, -0.97, 0.95, -90, -42)}
FACES = {"f": (0, 0), "r": (90, 0), "b": (180, 0), "l": (-90, 0), "u": (0, 90), "d": (0, -90)}   # yaw, pitch offsets

client = carla.Client("localhost", 2000); client.set_timeout(120.0)
world = client.load_world(TOWN)
world.set_weather(getattr(carla.WeatherParameters, WEATHER))
settings = world.get_settings(); settings.synchronous_mode = True; settings.fixed_delta_seconds = 0.1
world.apply_settings(settings)
tm = client.get_trafficmanager(8000); tm.set_synchronous_mode(True); tm.set_random_device_seed(SEED)
bl = world.get_blueprint_library(); rng = np.random.default_rng(SEED)
spawns = world.get_map().get_spawn_points(); rng.shuffle(spawns)
ego = world.spawn_actor(bl.find("vehicle.ford.mustang"), spawns[0])
ego.set_autopilot(True, tm.get_port())
npcs = []
for sp in spawns[1:1 + N_NPC]:
    bp = rng.choice(bl.filter("vehicle.*"))
    a = world.try_spawn_actor(bp, sp)
    if a: a.set_autopilot(True, tm.get_port()); npcs.append(a)
walkers = []
for _ in range(40):
    loc = world.get_random_location_from_navigation()
    if loc:
        w = world.try_spawn_actor(rng.choice(bl.filter("walker.pedestrian.*")), carla.Transform(loc))
        if w: walkers.append(w)
ctrl_bp = bl.find("controller.ai.walker"); ctrls = []
for w in walkers:
    c = world.spawn_actor(ctrl_bp, carla.Transform(), w); ctrls.append(c)
world.tick()
for c in ctrls: c.start(); c.go_to_location(world.get_random_location_from_navigation())

PHOTO = {"exposure_mode": "manual", "shutter_speed": os.environ.get("SHUTTER", "160"), "iso": os.environ.get("ISO", "400"),
         "fstop": os.environ.get("FSTOP", "4.0"), "bloom_intensity": "0",
         "lens_flare_intensity": "0", "lens_circle_multiplier": "0", "lens_k": "0", "lens_kcube": "0",
         "chromatic_aberration_intensity": "0", "motion_blur_intensity": "0"}
def photo(bp):                                 # identical, manual photometry on every RGB camera (no auto exposure,
    for k, v in PHOTO.items():                 # bloom, flare, vignette or lens distortion) → seamless cube faces, GT matches
        if bp.has_attribute(k): bp.set_attribute(k, v)
    return bp
def cam(bp_name, w, h, fov, x, y, z, yaw, pitch, q):
    bp = bl.find(bp_name); bp.set_attribute("image_size_x", str(w)); bp.set_attribute("image_size_y", str(h))
    bp.set_attribute("fov", str(fov))
    photo(bp)
    s = world.spawn_actor(bp, carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(yaw=yaw, pitch=pitch)),
                          attach_to=ego)
    s.listen(q.put); return s

bb = ego.bounding_box; ex, ey = bb.extent.x, bb.extent.y; bx = bb.location.x
print(f"ego bbox: length {2 * ex:.2f} m, width {2 * ey:.2f} m, height {2 * bb.extent.z:.2f} m, centre x {bx:.2f}")
RIG = {"front": (bx + ex + 0.05, 0.00, 0.55, 0, -27), "rear": (bx - ex - 0.05, 0.00, 0.88, 180, -37),
       "left": (0.55, ey + 0.08, 0.95, 90, -37), "right": (0.55, -(ey + 0.08), 0.95, -90, -42)}
sensors, queues = [], {}
for name, (x, y, z, yaw, pitch) in RIG.items():
    for fk, (dy, dp) in FACES.items():
        # face orientation = rig orientation then the face offset in the rig camera's own frame (approx. by angles)
        q = queue.Queue(); queues[(name, fk)] = q
        # compose rotations properly: build matrix for rig, then face, convert back to CARLA yaw/pitch/roll
        sensors.append((name, fk, x, -y, z, -yaw, pitch, dy, dp, q))
def rot(yaw, pitch, roll=0.0):                # CARLA convention (deg): yaw about z (right-handed in UE's left-handed), pitch about y
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw)); cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    return np.array([[cp * cy, -sy, -sp * cy], [cp * sy, cy, -sp * sy], [sp, 0, cp]])   # columns: fwd, right, up (UE axes)
def to_ypr(M):                                 # inverse of rot() for roll = 0 matrices (faces have no roll here)
    fwd = M[:, 0]; yaw = math.degrees(math.atan2(fwd[1], fwd[0])); pitch = math.degrees(math.asin(np.clip(fwd[2], -1, 1)))
    R0 = rot(yaw, pitch); up = M[:, 2]; roll = math.degrees(math.atan2(-np.dot(up, R0[:, 1]), np.dot(up, R0[:, 2])))
    return yaw, pitch, roll
actors = []; dqueues = {}
for name, fk, x, y, z, yaw, pitch, dy, dp, q in sensors:
    Rr = rot(yaw, pitch)                                                    # rig camera in vehicle (UE axes)
    Rf = rot(dy, dp)                                                        # face in rig-camera frame
    M = Rr @ Rf; fy_, fp_, fr_ = to_ypr(M)
    bp = bl.find("sensor.camera.rgb"); bp.set_attribute("image_size_x", str(FACE)); bp.set_attribute("image_size_y", str(FACE))
    bp.set_attribute("fov", "90"); photo(bp)
    s = world.spawn_actor(bp, carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(yaw=fy_, pitch=fp_, roll=ROLL_SIGN * fr_)), attach_to=ego)
    s.listen(q.put); actors.append(s)
    dbp = bl.find("sensor.camera.depth"); dbp.set_attribute("image_size_x", str(FACE)); dbp.set_attribute("image_size_y", str(FACE)); dbp.set_attribute("fov", "90")
    dq = queue.Queue(); dqueues[(name, fk)] = dq
    ds = world.spawn_actor(dbp, carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(yaw=fy_, pitch=fp_, roll=ROLL_SIGN * fr_)), attach_to=ego)
    ds.listen(dq.put); actors.append(ds)
# chase camera (GT) + its depth
ch_pitch = -math.degrees(math.atan2(4.5 - 0.4, 9.1 + 0.5))
qc, qd = queue.Queue(), queue.Queue()
actors.append(cam("sensor.camera.rgb", CW, CH, CFOV_H, -9.1, 0, 4.5, 0, ch_pitch, qc))
actors.append(cam("sensor.camera.depth", CW, CH, CFOV_H, -9.1, 0, 4.5, 0, ch_pitch, qd))
qs = queue.Queue(); actors.append(cam("sensor.camera.semantic_segmentation", CW, CH, CFOV_H, -9.1, 0, 4.5, 0, ch_pitch, qs))

# fisheye stitch lookup: for each fisheye pixel, direction in the rig camera frame (UE: x fwd, y right, z up)
u, v = np.meshgrid(np.arange(FW) + 0.5 - FW / 2, np.arange(FH) + 0.5 - FH / 2)
r = np.hypot(u, v); th = r / f_fish; ph = np.arctan2(v, u)
d = np.stack([np.cos(th), np.sin(th) * np.cos(ph), -np.sin(th) * np.sin(ph)], -1)        # fwd, right, up
valid = th <= math.radians(FISH_FOV / 2)
maps = []
for fk, (dy, dp) in FACES.items():
    Rf = rot(dy, dp); dl = d @ Rf                                                          # direction in face frame
    m = (dl[..., 0] > 1e-6) & valid
    fx = FACE / 2                                                                          # 90° face: f = W/2
    mx = (FACE / 2 + fx * dl[..., 1] / np.maximum(dl[..., 0], 1e-6) - 0.5).astype(np.float32)
    my = (FACE / 2 - fx * dl[..., 2] / np.maximum(dl[..., 0], 1e-6) - 0.5).astype(np.float32)
    m &= (mx >= -0.5) & (mx < FACE - 0.5) & (my >= -0.5) & (my < FACE - 0.5)
    maps.append((fk, mx, my, m, np.maximum(dl[..., 0], 1e-6).astype(np.float32)))

calib = {"fisheye": {"model": "equidistant", "W": FW, "H": FH, "f": f_fish, "cx": FW / 2, "cy": FH / 2, "fov_deg": FISH_FOV},
         "rig_ourframe": RIG, "chase": {"W": CW, "H": CH, "fov_v": CFOV_V, "eye": [-9.1, 0, 4.5], "target": [0.5, 0, 0.4]},
         "town": TOWN, "seed": SEED, "hz": 10, "weather": WEATHER, "n_npc": N_NPC}
json.dump(calib, open(f"{out}/calib.json", "w"), indent=1)
for name in RIG: os.makedirs(f"{out}/{name}", exist_ok=True)
os.makedirs(f"{out}/chase", exist_ok=True)
poses = []
for _ in range(30): world.tick()                                                          # let traffic start moving
for q in list(queues.values()) + list(dqueues.values()) + [qc, qd, qs]:
    while not q.empty(): q.get()
t0 = time.time()
for i in range(NF):
    frame = world.tick()
    def get(q):
        while True:
            im = q.get(timeout=60)
            if im.frame == frame: return im
    tr = ego.get_transform(); poses.append({"frame": i, "loc": [tr.location.x, tr.location.y, tr.location.z],
                                            "rot": [tr.rotation.yaw, tr.rotation.pitch, tr.rotation.roll],
                                            "speed": ego.get_velocity().length()})
    for name in RIG:
        img = np.zeros((FH, FW, 3), np.uint8); rngm = np.zeros((FH, FW), np.float32)
        for fk, mx, my, m, cosf in maps:
            im = get(queues[(name, fk)]); a = np.frombuffer(im.raw_data, np.uint8).reshape(FACE, FACE, 4)[..., :3]
            s = cv2.remap(np.ascontiguousarray(a), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            img[m] = s[m]
            dd = np.frombuffer(get(dqueues[(name, fk)]).raw_data, np.uint8).reshape(FACE, FACE, 4).astype(np.float32)
            zf = (dd[..., 2] + dd[..., 1] * 256 + dd[..., 0] * 65536) / (256 ** 3 - 1) * 1000.0      # planar depth of the face
            zr = cv2.remap(zf, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
            rngm[m] = (zr / cosf)[m]                                                               # → range along the fisheye ray
        cv2.imwrite(f"{out}/{name}/{i:04d}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 93])
        cv2.imwrite(f"{out}/{name}/{i:04d}_range.png", np.clip(rngm * 100, 0, 65535).astype(np.uint16))   # cm, GT
    c = get(qc); cv2.imwrite(f"{out}/chase/{i:04d}.jpg", np.frombuffer(c.raw_data, np.uint8).reshape(CH, CW, 4)[..., :3], [cv2.IMWRITE_JPEG_QUALITY, 93])
    dd = np.frombuffer(get(qd).raw_data, np.uint8).reshape(CH, CW, 4).astype(np.float32)
    depth = (dd[..., 2] + dd[..., 1] * 256 + dd[..., 0] * 65536) / (256 ** 3 - 1) * 1000.0
    np.save(f"{out}/chase/{i:04d}_depth.npy", depth.astype(np.float16))
    sg = np.frombuffer(get(qs).raw_data, np.uint8).reshape(CH, CW, 4)[..., 2]
    cv2.imwrite(f"{out}/chase/{i:04d}_seg.png", sg)                                                # CARLA semantic tags (raw)
    if i % 20 == 0: print(f"frame {i}/{NF} ({(time.time() - t0) / (i + 1):.2f} s/frame), speed {poses[-1]['speed']:.1f} m/s", flush=True)
json.dump(poses, open(f"{out}/poses.json", "w"))
for s_ in actors:                              # stop sensor streams first (live callbacks abort the client at exit)
    try: s_.stop()
    except Exception: pass
for c in ctrls:
    try: c.stop()
    except Exception: pass
world.tick()
client.apply_batch_sync([carla.command.DestroyActor(a) for a in actors + ctrls + walkers + npcs + [ego]])
world.tick()
settings.synchronous_mode = False; world.apply_settings(settings); tm.set_synchronous_mode(False)
print("done", flush=True)
os._exit(0)
