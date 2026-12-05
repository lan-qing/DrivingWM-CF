"""Scripted hidden-NPC CARLA scenarios for rung-3 CF testing.

Reads from a JSON catalog of (spawn_idx, npc_xy, npc_yaw) tuples produced by
discover_all_scenarios.py (each case's meta.json also records its full
scenario dict). Runs three rollouts per case:
  1. Factual (edit=factual, NPC scripted-active)
  2. Paired CF  (edit=<arg>, NPC scripted-active)  → same N_obs as factual
  3. Unpaired CF (edit=<arg>, null-behavior: NPC present, event suppressed) → no-event control

NPC behavior: parked on side street during anchor; starts moving across
intersection at start_frame (default = first prediction frame). Constant
velocity, deterministic for all runs.

Output layout (per case):
    <out>/<scenario_id>/factual_frames/{0..N-1}.png
    <out>/<scenario_id>/counterfactual_frames/{0..N-1}.png
    <out>/<scenario_id>/unpaired_frames/{0..N-1}.png
    <out>/<scenario_id>/meta.json
"""
import argparse, os, os.path as osp, json
from queue import Queue, Empty
import numpy as np
import carla

import sys
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from vista_twin_run import (N_FRAMES, N_SHARED, DT, HEIGHT, WIDTH, _make_trajectory,
                            _attach_rgb_cam, _capture_one_frame, _spawn_ego)
from scripted_scenarios_lib import compute_npc_waypoints


def _spawn_npc(world, blueprint_name: str, transform: carla.Transform):
    bp_lib = world.get_blueprint_library()
    try:
        bp = bp_lib.find(blueprint_name)
    except IndexError:
        # Try generic (some blueprints differ by CARLA version)
        bp = bp_lib.filter(blueprint_name)
        if not bp: raise RuntimeError(f'no blueprint matching {blueprint_name}')
        bp = bp[0]
    actor = world.try_spawn_actor(bp, transform)
    if actor is None:
        transform.location.z += 0.5
        actor = world.try_spawn_actor(bp, transform)
    if actor is None:
        raise RuntimeError(f'failed to spawn NPC {blueprint_name} at {transform}')
    return actor


def _run_one_scripted(client, town, spawn_idx, edit, npc_cfg,
                       tm_port=8000, n_shared=None, ego_xy=None, ego_yaw=None):
    """Run one rollout. npc_cfg=None → no NPC (unpaired). Otherwise dict with
    npc_xy, npc_yaw, blueprint, speed, start_frame.

    Ego pose: if ego_xy/ego_yaw are given (from the catalog), the ego is placed
    at those ABSOLUTE world coordinates. This is REQUIRED for correctness — the
    NPC is placed by absolute npc_xy, so the ego must use the same frame of
    reference. Falling back to get_spawn_points()[spawn_idx] is unsafe because
    the spawn-point list depends on the currently-loaded map/variant (e.g.
    Town10HD vs Town10HD_Opt), which previously caused ego/NPC to be 100m+ apart
    when a recapture ran against a different map state.
    """
    world = client.load_world(town) if town else client.get_world()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)
    tm = client.get_trafficmanager(tm_port)
    tm.set_synchronous_mode(True)
    # background traffic is effectively off in these scripted scenes; the TM seed
    # is non-essential and its RPC can hang on a degraded server — never let it
    # abort the capture.
    try:
        tm.set_random_device_seed(spawn_idx)
    except Exception as e:
        print(f'  [warn] tm.set_random_device_seed skipped: {str(e)[:60]}')

    cmap = world.get_map()

    def _ground_z(x, y, fallback=0.3):
        """Actual road-surface z at (x,y) so actors sit on the ground rather than
        float (CARLA terrain z varies by location; a fixed z=0.3 floated NPCs)."""
        wp = cmap.get_waypoint(carla.Location(x=x, y=y, z=0.0),
                               project_to_road=True, lane_type=carla.LaneType.Any)
        return wp.transform.location.z if wp is not None else fallback

    if ego_xy is not None and ego_yaw is not None:
        base_z = _ground_z(ego_xy[0], ego_xy[1])
        # spawn_actor hard-fails on collision; some spots collide at ground+0.3,
        # so retry at increasing heights (physics-off ego is set per-frame anyway)
        ego = None
        for dz in (0.3, 0.6, 1.0, 1.5):
            spawn = carla.Transform(
                carla.Location(x=ego_xy[0], y=ego_xy[1], z=base_z + dz),
                carla.Rotation(yaw=ego_yaw))
            try:
                ego = _spawn_ego(world, spawn)
                break
            except RuntimeError:
                continue
        if ego is None:
            raise RuntimeError(f'ego spawn collided at all heights ({ego_xy})')
        # Use requested pose directly: in synchronous mode a newly spawned
        # actor reports the world origin until the next tick.
    else:
        # legacy fallback (map-dependent — only safe if the loaded map matches
        # the one the catalog was discovered on)
        spawn = world.get_map().get_spawn_points()[spawn_idx]
        ego = _spawn_ego(world, spawn)
    cam = _attach_rgb_cam(world, ego)
    cam_q: Queue = Queue()
    cam.listen(cam_q.put)

    ns = n_shared if n_shared is not None else N_SHARED
    waypoints = _make_trajectory(spawn.location, spawn.rotation.yaw, edit, n_shared=ns)

    npc = None
    npc_wp = None
    if npc_cfg is not None:
        # npc_cfg is now a full scenario dict from scripted_scenarios_lib
        scenario_type = npc_cfg.get('scenario_type', 'side_street_emerge')
        npc_xy = npc_cfg['npc_xy']
        npc_yaw = npc_cfg['npc_yaw']
        # sit the NPC on the ground AT ITS OWN (x,y). The map waypoint z is the
        # road centerline height, not the wheel-contact point, so a fixed offset
        # left a small residual float on sloped/curbed spots. Instead: spawn a
        # bit high, let physics settle the car onto the road for a few ticks,
        # read back the rest pose, THEN freeze physics. This self-calibrates the
        # true ground z per spot (no guessed offset).
        npc_z = _ground_z(npc_xy[0], npc_xy[1]) + 0.5
        npc_loc = carla.Location(x=npc_xy[0], y=npc_xy[1], z=npc_z)
        npc_tf = carla.Transform(npc_loc, carla.Rotation(yaw=npc_yaw))
        blueprint = npc_cfg.get('npc_blueprint', 'vehicle.audi.tt')
        try:
            npc = _spawn_npc(world, blueprint, npc_tf)
            # settle onto the ground under gravity (physics ON), then freeze
            npc.set_simulate_physics(True)
            for _ in range(8):
                world.tick()
            settled = npc.get_transform().location
            npc.set_simulate_physics(False)
            npc_loc = carla.Location(x=npc_xy[0], y=npc_xy[1], z=settled.z)
            print(f'  [npc] type={scenario_type}  bp={blueprint}  '
                   f'at ({npc_loc.x:+.1f},{npc_loc.y:+.1f}) z={npc_loc.z:.2f} yaw={npc_yaw:+.0f}')
            # Generate per-frame waypoints using the library
            cfg_with_z = dict(npc_cfg)
            cfg_with_z['npc_xy'] = [npc_loc.x, npc_loc.y]
            wp_list = compute_npc_waypoints(cfg_with_z, N_FRAMES, DT)
            # compute_npc_waypoints returns Locations with z=0; preserve our spawn z
            npc_wp = [(carla.Location(loc.x, loc.y, npc_loc.z), yw)
                      for loc, yw in wp_list]
        except RuntimeError as e:
            print(f'  [warn] NPC spawn failed: {e}')

    # Warm up
    for _ in range(20):
        world.tick()
    while True:
        try: cam_q.get_nowait()
        except Empty: break

    rgbs = np.zeros((N_FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8)
    ego_xy = np.zeros((N_FRAMES, 2), dtype=np.float64)
    yaws = np.zeros((N_FRAMES,), dtype=np.float64)
    try:
        for t in range(N_FRAMES):
            loc, yaw = waypoints[t]
            ego.set_transform(carla.Transform(loc, carla.Rotation(yaw=yaw)))
            if npc is not None and npc_wp is not None:
                np_loc, np_yaw = npc_wp[t]
                npc.set_transform(carla.Transform(np_loc, carla.Rotation(yaw=np_yaw)))
            rgb, xyz, yaw_t = _capture_one_frame(world, ego, cam, cam_q)
            rgbs[t] = rgb
            ego_xy[t] = xyz[:2]
            yaws[t] = yaw_t
    finally:
        cam.stop(); cam.destroy(); ego.destroy()
        if npc is not None:
            try: npc.destroy()
            except Exception: pass
        settings.synchronous_mode = False
        world.apply_settings(settings)
        tm.set_synchronous_mode(False)
    return rgbs, ego_xy, yaws


def run_one_case(client, scenario, edit, out_root, tm_port, n_shared,
                  u_only=False):
    from PIL import Image
    import copy
    stype = scenario.get('scenario_type', 'side_street_emerge')
    cid = f"{scenario['town']}_{stype}_spawn{scenario['spawn_idx']:03d}_{edit}"
    out = osp.join(out_root, cid)

    # u_only: regenerate ONLY the unpaired_frames with null-behavior NPC,
    # keeping existing factual/counterfactual. Used to retrofit clean-t0 U.
    if u_only:
        if not osp.exists(osp.join(out, 'factual_frames', '024.png')):
            print(f'  [u_only skip] no existing F/P: {cid}'); return
        npc_cfg_null = copy.deepcopy(scenario)
        motion = npc_cfg_null.get('npc_motion', {})
        for k in ('start_frame', 'brake_frame', 'swerve_frame'):
            if k in motion: motion[k] = N_FRAMES + 100
        print(f'  [u_only] {cid}: regenerating null-behavior U')
        rgbs, _, _ = _run_one_scripted(client, '', scenario['spawn_idx'], edit,
                                        npc_cfg_null, tm_port, n_shared,
                                        ego_xy=scenario.get('ego_xy'), ego_yaw=scenario.get('ego_yaw'))
        os.makedirs(osp.join(out, 'unpaired_frames'), exist_ok=True)
        for t in range(N_FRAMES):
            Image.fromarray(rgbs[t]).save(osp.join(out, 'unpaired_frames', f'{t:03d}.png'))
        print(f'  [u_only done] {cid}')
        return

    if osp.exists(osp.join(out, 'meta.json')):
        print(f'  [skip] already done: {cid}')
        return
    os.makedirs(osp.join(out, 'factual_frames'), exist_ok=True)
    os.makedirs(osp.join(out, 'counterfactual_frames'), exist_ok=True)
    os.makedirs(osp.join(out, 'unpaired_frames'), exist_ok=True)

    # Use the full scenario dict (includes scenario_type + npc_motion)
    npc_cfg = scenario

    print(f'\n=== {cid} ===')
    print(f'  [1/3] Factual (edit=factual, NPC ON)')
    rgbs, xy_f, yaws_f = _run_one_scripted(client, '', scenario['spawn_idx'], 'factual',
                              npc_cfg, tm_port, n_shared,
                              ego_xy=scenario.get('ego_xy'), ego_yaw=scenario.get('ego_yaw'))
    for t in range(N_FRAMES):
        Image.fromarray(rgbs[t]).save(osp.join(out, 'factual_frames', f'{t:03d}.png'))

    print(f'  [2/3] Paired CF (edit={edit}, NPC ON, same N)')
    rgbs, xy_p, yaws_p = _run_one_scripted(client, '', scenario['spawn_idx'], edit,
                              npc_cfg, tm_port, n_shared,
                              ego_xy=scenario.get('ego_xy'), ego_yaw=scenario.get('ego_yaw'))
    for t in range(N_FRAMES):
        Image.fromarray(rgbs[t]).save(osp.join(out, 'counterfactual_frames', f'{t:03d}.png'))

    # U (unpaired/alternative N): NPC PRESENT but follows a null behavior
    # (never triggers the scripted event) so that t=0 is a clean shared base
    # state across F/P/U. Implemented by pushing the behavior-change frame
    # beyond the capture window.
    npc_cfg_null = copy.deepcopy(scenario)
    motion = npc_cfg_null.get('npc_motion', {})
    for k in ('start_frame', 'brake_frame', 'swerve_frame'):
        if k in motion:
            motion[k] = N_FRAMES + 100   # never happens within the window
    print(f'  [3/3] Unpaired CF (edit={edit}, NPC present + NULL behavior, diff N)')
    rgbs, xy_u, yaws_u = _run_one_scripted(client, '', scenario['spawn_idx'], edit,
                              npc_cfg_null, tm_port, n_shared,
                              ego_xy=scenario.get('ego_xy'), ego_yaw=scenario.get('ego_yaw'))
    for t in range(N_FRAMES):
        Image.fromarray(rgbs[t]).save(osp.join(out, 'unpaired_frames', f'{t:03d}.png'))

    meta = dict(
        scenario_id=cid, **scenario, edit=edit,
        n_frames=N_FRAMES, n_shared=n_shared or N_SHARED,
        # Required by DW dataset_carla
        ego_xy_factual=xy_f.tolist(),
        ego_xy_counterfactual=xy_p.tolist(),
        ego_xy_unpaired=xy_u.tolist(),
        yaws_factual=yaws_f.tolist(),
        yaws_counterfactual=yaws_p.tolist(),
        yaws_unpaired=yaws_u.tolist(),
    )
    # human-readable scene description (generated from the case parameters)
    try:
        from add_descriptions import make_description
        meta['description'] = make_description(meta)
    except Exception as e:
        print(f'  [warn] could not add description: {e}')
    with open(osp.join(out, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print(f'  [saved] {out}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=2000)
    ap.add_argument('--tm-port', type=int, default=8000)
    ap.add_argument('--catalog', required=True, help='JSON of scenario dicts')
    ap.add_argument('--filter-town', default=None,
                    help='only process scenarios whose town == this')
    ap.add_argument('--max-cases', type=int, default=None)
    ap.add_argument('--edits', nargs='+', default=['accel', 'brake', 'brake_full_stop'],
                    help='which cf edits to run per scenario')
    ap.add_argument('--n-shared', type=int, default=15,
                    help='DW protocol = 15; Vista native = 4')
    ap.add_argument('--start-frame', type=int, default=None,
                    help='override npc_motion.start_frame in catalog')
    ap.add_argument('--npc-speed', type=float, default=None,
                    help='override npc_motion.speed in catalog')
    ap.add_argument('--u-only', action='store_true',
                    help='only regenerate unpaired_frames (null-behavior NPC); keep F/P')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    with open(args.catalog) as f: catalog = json.load(f)
    if args.filter_town:
        catalog = [s for s in catalog if s['town'] == args.filter_town]
    if args.max_cases:
        catalog = catalog[:args.max_cases]
    print(f'Processing {len(catalog)} scenarios × {len(args.edits)} edits = '
          f'{len(catalog) * len(args.edits)} runs')

    client = carla.Client(args.host, args.port)
    client.set_timeout(120.0)
    print(f'[server] {client.get_server_version()}')

    # Rollouts reuse the server's currently loaded map (town='' avoids the
    # CARLA 0.9.15 load_world crash), while ego/NPC are placed by ABSOLUTE
    # catalog coordinates. A map mismatch would silently misplace both, so
    # refuse to run unless every scenario's town matches the loaded map.
    cur_map = client.get_world().get_map().name.split('/')[-1]      # e.g. Town10HD_Opt
    bad = sorted({s['town'] for s in catalog if s.get('town') and s['town'] not in cur_map})
    if bad:
        raise SystemExit(f'CARLA server has map {cur_map!r} loaded, but the catalog contains '
                         f'scenarios for {bad}. Load the matching map on the server first '
                         f'and/or pass --filter-town <town>.')

    for s in catalog:
        # Apply optional overrides to npc_motion
        if args.start_frame is not None and 'npc_motion' in s:
            s['npc_motion']['start_frame'] = args.start_frame
        if args.npc_speed is not None and 'npc_motion' in s:
            if 'speed' in s['npc_motion']:
                s['npc_motion']['speed'] = args.npc_speed
        for edit in args.edits:
            try:
                run_one_case(client, s, edit, args.out, args.tm_port,
                              args.n_shared, u_only=args.u_only)
            except Exception as e:
                print(f'  [ERROR] {s.get("town","?")}/{s.get("spawn_idx","?")}/{edit}: {e}')


if __name__ == '__main__':
    main()
