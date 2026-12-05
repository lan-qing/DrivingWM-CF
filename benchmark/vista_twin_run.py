"""CARLA twin-run driver for Vista.

Phase A capture protocol — produce a (factual, counterfactual) pair of
Vista-format inputs from a deterministic CARLA scenario:

  • 25 front-cam RGB frames stored every 0.1 s (10 fps)
  • Per-frame ego world XYZ + yaw (used to derive Vista's `trajectory`
    in the ego-current-frame at sample time, matching the [2:] portion
    of `traj` in nuScenes_val.json)
  • Cond frame = frame 0; cond_aug = 0.0

Twin-run determinism:
  • synchronous_mode + fixed_delta_seconds = 0.05
  • Traffic Manager set_random_device_seed(seed)
  • load_world reset between runs
  • ego trajectory is *prescribed* via set_transform — same first
    `n_shared_frames` waypoints for both runs, divergent after.

Usage:
    # CARLA server must be running on port 2000
    python benchmark/vista_twin_run.py --seed 42 --edit lateral_left \
        --out out/vista_twin_001
"""

import argparse, os, os.path as osp, json
from queue import Queue, Empty
import numpy as np
import carla

# -- protocol constants matching Vista's nuScenes training --
N_FRAMES = 25
N_SHARED = 4          # frames 0..3 identical between twin runs (history)
# May be overridden by --n-shared CLI arg (e.g. 15 for DrivingWorld's
# 15-cond-frame requirement).
DT = 0.5 / 6          # per-frame scripting unit; frames are stored every 2 x 0.05 s (10 fps)
SUB_TICKS = max(1, int(round(DT / 0.05)))
SPEED_MPS = 7.0       # nominal ego speed
HEIGHT, WIDTH = 320, 576
EGO_BLUEPRINT = 'vehicle.tesla.model3'

# ----------------------------------------------------------------------------
def _spawn_ego(world, spawn):
    bp = world.get_blueprint_library().filter(EGO_BLUEPRINT)[0]
    bp.set_attribute('role_name', 'hero')
    return world.spawn_actor(bp, spawn)


def _attach_rgb_cam(world, ego, height=HEIGHT, width=WIDTH, fov=70.0):
    bp = world.get_blueprint_library().find('sensor.camera.rgb')
    bp.set_attribute('image_size_x', str(width))
    bp.set_attribute('image_size_y', str(height))
    bp.set_attribute('fov', str(fov))
    bp.set_attribute('sensor_tick', '0.0')
    tf = carla.Transform(carla.Location(x=1.5, z=1.5))
    return world.spawn_actor(bp, tf, attach_to=ego)


def _world_offset(yaw_deg, dx_local, dy_local):
    th = np.deg2rad(yaw_deg)
    return (dx_local * np.cos(th) - dy_local * np.sin(th),
            dx_local * np.sin(th) + dy_local * np.cos(th))


def _make_trajectory(start_loc, start_yaw, edit: str,
                     n_total: int = N_FRAMES,
                     n_shared: int = None):
    if n_shared is None:
        n_shared = N_SHARED
    """Build (loc, yaw) waypoints. Frames < n_shared use the factual base
    trajectory regardless of `edit` so twin runs share the same history.

    Lateral semantics for `lateral_left_1m`/`lateral_right_1m` use
    **cumulative** post-anchor offset (1 m total, ≈0.05 m/frame), tuned
    to a moderate lane-change scale within nuScenes training support.
    Legacy `lateral_left`/`lateral_right` retain per-frame ±0.5 m as a
    known-extreme stress test.
    """
    base_step = SPEED_MPS * DT       # m/frame
    n_post = n_total - n_shared      # post-anchor frame count
    factor = 1.0; lateral = 0.0
    if   edit == 'brake':            factor = 0.4
    elif edit == 'accel':            factor = 1.6
    elif edit == 'brake_full_stop':  factor = 0.0
    elif edit == 'accel_2x':         factor = 2.0
    elif edit == 'lateral_left':     lateral = +0.5       # legacy, per-frame extreme
    elif edit == 'lateral_right':    lateral = -0.5       # legacy, per-frame extreme
    elif edit == 'lateral_left_1m':  lateral = +1.0 / n_post   # cumulative 1 m
    elif edit == 'lateral_right_1m': lateral = -1.0 / n_post   # cumulative -1 m
    elif edit == 'factual':          pass
    else: raise ValueError(f'unknown edit {edit!r}')

    pts = [(start_loc, start_yaw)]
    cur_x, cur_y, cur_z = start_loc.x, start_loc.y, start_loc.z
    cur_yaw = start_yaw
    for t in range(1, n_total):
        if t < n_shared:
            step, lat = base_step, 0.0
        else:
            step, lat = base_step * factor, lateral
        dxw, dyw = _world_offset(cur_yaw, step, lat)
        cur_x += dxw; cur_y += dyw
        pts.append((carla.Location(x=cur_x, y=cur_y, z=cur_z), cur_yaw))
    return pts


def _ego_to_vista_traj(ego_xy: np.ndarray, ego_yaw_deg: np.ndarray) -> list:
    """Build Vista-style 8-dim trajectory feature from a 25-frame ego path.
    Per `vista/sample.py:get_sample`, `trajectory = sample_dict["traj"][2:]`
    where `traj` has 10 floats. The convention is per-frame future ego
    position in the ego frame at the *anchor* timestep, sampled at 4 future
    timesteps (8 numbers).

    We compute the displacement of frames [N_SHARED, N_SHARED+2, …] (4
    samples) relative to the anchor frame N_SHARED-1, expressed in the
    anchor's local frame.
    """
    anchor = N_SHARED - 1
    anchor_yaw = np.deg2rad(ego_yaw_deg[anchor])
    anchor_xy = ego_xy[anchor]

    # pick 4 future samples beyond the anchor; use indices spread evenly
    fut_idx = np.linspace(anchor + 1, len(ego_xy) - 1, 4).round().astype(int)
    feats = []
    for j in fut_idx:
        dxw = ego_xy[j, 0] - anchor_xy[0]
        dyw = ego_xy[j, 1] - anchor_xy[1]
        # rotate world delta into anchor's local frame (CARLA: +x forward, +y right)
        cos_a, sin_a = np.cos(anchor_yaw), np.sin(anchor_yaw)
        dx_local =  dxw * cos_a + dyw * sin_a   # forward (CARLA)
        dy_local = -dxw * sin_a + dyw * cos_a   # right (CARLA)
        # Vista's `traj[2:]` convention (verified vs nuScenes_val.json
        # mean [.022, 2.63, .048, 5.26, ...]: slot 1 of each pair is the
        # large forward component, slot 0 is small lateral). nuScenes ego
        # frame uses +y=LEFT, while CARLA local +y=RIGHT, so flip sign.
        vista_lateral = -dy_local    # +left
        vista_forward = dx_local
        feats += [float(vista_lateral), float(vista_forward)]
    return feats   # 8 numbers — [lat, fwd, lat, fwd, lat, fwd, lat, fwd]


def _drain(q: Queue) -> list:
    out = []
    while True:
        try: out.append(q.get_nowait())
        except Empty: break
    return out


def _capture_one_frame(world, ego, cam, cam_q):
    """Tick SUB_TICKS times → one captured RGB frame + ego pose."""
    for _ in range(SUB_TICKS):
        world.tick()
    latest = None
    for m in _drain(cam_q):
        latest = m
    if latest is None:
        world.tick()
        latest = cam_q.get(timeout=2.0)
    arr = np.frombuffer(latest.raw_data, dtype=np.uint8)
    bgra = arr.reshape(latest.height, latest.width, 4)
    rgb = bgra[:, :, [2, 1, 0]].copy()
    tr = ego.get_transform()
    return rgb, np.array([tr.location.x, tr.location.y, tr.location.z]), tr.rotation.yaw


def _run_one(client, town: str, seed: int, edit: str, tm_port: int = 8000,
             n_shared: int = None):
    world = client.load_world(town) if town else client.get_world()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)
    tm = client.get_trafficmanager(tm_port)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(seed)

    spawn_pts = world.get_map().get_spawn_points()
    n_spawn = len(spawn_pts)
    ego = None
    used_idx = None
    last_err = None
    for k in range(min(n_spawn, 8)):  # up to 8 fallback attempts
        idx = (seed + k) % n_spawn
        spawn = spawn_pts[idx]
        try:
            ego = _spawn_ego(world, spawn)
            used_idx = idx
            if k > 0:
                print(f'    [spawn] fallback to idx {idx} (orig seed%N={seed % n_spawn} failed)')
            break
        except RuntimeError as e:
            last_err = e
            continue
    if ego is None:
        raise RuntimeError(f'no usable spawn point in {n_spawn} candidates: {last_err}')
    cam = _attach_rgb_cam(world, ego)
    cam_q: Queue = Queue()
    cam.listen(cam_q.put)

    # warm up
    for _ in range(20):
        world.tick()
    while True:
        try: cam_q.get_nowait()
        except Empty: break

    waypoints = _make_trajectory(spawn.location, spawn.rotation.yaw, edit,
                                 n_shared=n_shared)
    rgbs = np.zeros((N_FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8)
    ego_xy = np.zeros((N_FRAMES, 2), dtype=np.float64)
    yaws = np.zeros((N_FRAMES,), dtype=np.float64)

    try:
        for t in range(N_FRAMES):
            loc, yaw = waypoints[t]
            ego.set_transform(carla.Transform(loc, carla.Rotation(yaw=yaw)))
            rgb, xyz, yaw_t = _capture_one_frame(world, ego, cam, cam_q)
            rgbs[t] = rgb
            ego_xy[t] = xyz[:2]
            yaws[t] = yaw_t
            if t in (0, N_SHARED - 1, N_SHARED, N_FRAMES - 1):
                print(f'    t={t:2d}  loc=({loc.x:+.2f},{loc.y:+.2f}) yaw={yaw:+.1f}')
    finally:
        cam.stop(); cam.destroy(); ego.destroy()
        settings.synchronous_mode = False
        world.apply_settings(settings)
        tm.set_synchronous_mode(False)
    return rgbs, ego_xy, yaws, used_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=2000)
    ap.add_argument('--tm-port', type=int, default=8000,
                    help='Traffic Manager port — use distinct value per parallel CARLA worker')
    ap.add_argument('--town', default='',
                    help='if empty, use the server\'s currently-loaded world '
                         '(avoids the 0.9.15 load_world segfault on restart)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--edit', default='lateral_left',
                    choices=['factual', 'brake', 'accel',
                             'brake_full_stop', 'accel_2x',
                             'lateral_left', 'lateral_right',
                             'lateral_left_1m', 'lateral_right_1m'])
    ap.add_argument('--out', default='out/vista_twin_001')
    ap.add_argument('--n-shared', type=int, default=None,
                    help='override N_SHARED (default 4; use 15 for DrivingWorld)')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print(f'[connect] {args.host}:{args.port}')
    client = carla.Client(args.host, args.port)
    client.set_timeout(120.0)
    print(f'[server] {client.get_server_version()}  '
          f'  capture rate {1/DT:.1f} Hz  ({SUB_TICKS} sub-ticks/frame)')

    print(f'\n=== Run 1: factual, seed={args.seed} ===')
    fact_rgbs, fact_xy, fact_yaw, fact_spawn_idx = _run_one(
        client, args.town, args.seed, 'factual',
        tm_port=args.tm_port, n_shared=args.n_shared)
    print(f'\n=== Run 2: counterfactual={args.edit}, seed={args.seed} ===')
    cf_rgbs, cf_xy, cf_yaw, cf_spawn_idx = _run_one(
        client, args.town, args.seed, args.edit,
        tm_port=args.tm_port, n_shared=args.n_shared)

    np.save(osp.join(args.out, 'rgbs_factual.npy'), fact_rgbs)
    np.save(osp.join(args.out, 'rgbs_counterfactual.npy'), cf_rgbs)

    # save individual frames for easy loading by Vista pipeline
    from PIL import Image
    fact_dir = osp.join(args.out, 'factual_frames')
    cf_dir = osp.join(args.out, 'counterfactual_frames')
    os.makedirs(fact_dir, exist_ok=True)
    os.makedirs(cf_dir, exist_ok=True)
    for i in range(N_FRAMES):
        Image.fromarray(fact_rgbs[i]).save(osp.join(fact_dir, f'{i:03d}.png'))
        Image.fromarray(cf_rgbs[i]).save(osp.join(cf_dir, f'{i:03d}.png'))

    fact_traj = _ego_to_vista_traj(fact_xy, fact_yaw)
    cf_traj = _ego_to_vista_traj(cf_xy, cf_yaw)

    meta = dict(
        seed=args.seed, edit=args.edit, town=args.town or '<current>',
        n_frames=N_FRAMES,
        n_shared=(args.n_shared if args.n_shared is not None else N_SHARED),
        capture_hz=1.0 / (SUB_TICKS * 0.05),
        sub_ticks=SUB_TICKS, height=HEIGHT, width=WIDTH,
        spawn_idx_factual=fact_spawn_idx,
        spawn_idx_counterfactual=cf_spawn_idx,
        ego_xy_factual=fact_xy.tolist(),
        ego_xy_counterfactual=cf_xy.tolist(),
        yaws_factual=fact_yaw.tolist(),
        yaws_counterfactual=cf_yaw.tolist(),
        vista_traj_factual=fact_traj,
        vista_traj_counterfactual=cf_traj,
    )
    with open(osp.join(args.out, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    # gt twin-run divergence sanity check
    ns = args.n_shared if args.n_shared is not None else N_SHARED
    pixel_diff = float(np.abs(fact_rgbs[ns:].astype(np.float32)
                              - cf_rgbs[ns:].astype(np.float32)).mean())
    print(f'\n[gt-divergence] mean abs pixel diff (post-anchor): '
          f'{pixel_diff:.2f} / 255  ({pixel_diff/255*100:.1f}%)')
    print(f'[traj-diff] factual: {[f"{x:+.2f}" for x in fact_traj]}')
    print(f'[traj-diff] cf:      {[f"{x:+.2f}" for x in cf_traj]}')
    print(f'[saved] {args.out}/')


if __name__ == '__main__':
    main()
