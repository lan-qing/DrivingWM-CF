"""Library of rung-3 failure scenarios for scripted CARLA twin-runs.

Each scenario type defines:
  - discover(carla_map, ego_spawn, ego_idx) -> Optional[scenario_dict]
    Finds whether this ego-spawn supports the scenario. Returns config or None.
  - compute_npc_waypoints(scenario_cfg, n_frames, dt)
    -> list[(carla.Location, yaw_deg)]
    Per-frame NPC trajectory. NPCs use set_simulate_physics(False) +
    set_transform manually so behavior is deterministic.

Common output schema for scenario_dict:
  {
    'scenario_type': '<type>',
    'town':          '<map>',
    'spawn_idx':     <int>,
    'ego_xy':        [x, y],
    'ego_yaw':       float,
    'npc_blueprint': '<bp>',
    'npc_xy':        [x, y],            # NPC initial position
    'npc_yaw':       float,             # NPC initial heading
    'npc_motion':    {...},             # type-specific motion params
  }
"""
import math
import carla


# ============================================================
# Helpers
# ============================================================
def loc_dist(a, b):
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2)


def yaw_diff_deg(a, b):
    d = (a - b) % 360
    if d > 180: d -= 360
    return abs(d)


def project_forward(loc: carla.Location, yaw_deg: float, dist: float) -> carla.Location:
    th = math.radians(yaw_deg)
    return carla.Location(x=loc.x + dist * math.cos(th),
                           y=loc.y + dist * math.sin(th),
                           z=loc.z)


def lateral_offset(loc: carla.Location, yaw_deg: float, right_dist: float) -> carla.Location:
    """Offset perpendicular to heading. right_dist > 0 = right of heading."""
    th = math.radians(yaw_deg + 90)  # +90° = right
    return carla.Location(x=loc.x + right_dist * math.cos(th),
                           y=loc.y + right_dist * math.sin(th),
                           z=loc.z)


# ============================================================
# Type 1: side_street_emerge  (existing)
# ============================================================
def discover_side_street_emerge(m, spawn, idx,
                                 forward_range=25, npc_backoff=9.0,
                                 min_ego_npc_dist=10.0):
    ego_loc = spawn.location
    ego_yaw = spawn.rotation.yaw
    junction = None; jdist = None
    for d in range(2, int(forward_range) + 1, 2):
        probe = project_forward(ego_loc, ego_yaw, d)
        wp = m.get_waypoint(probe, project_to_road=True,
                             lane_type=carla.LaneType.Driving)
        if wp is None: continue
        if wp.is_junction:
            junction = wp.get_junction(); jdist = d; break
    if junction is None: return None
    try:
        jws = junction.get_waypoints(carla.LaneType.Driving)
    except Exception:
        return None
    best_cross = None; best_score = -1e9
    for entry, _exit in jws:
        diff = yaw_diff_deg(entry.transform.rotation.yaw, ego_yaw)
        if not (60 < diff < 120 or 240 < diff < 300): continue
        score = -abs(min((diff - 90) % 360, (270 - diff) % 360))
        if score > best_score:
            best_cross = entry; best_score = score
    if best_cross is None: return None
    cross_yaw = best_cross.transform.rotation.yaw
    npc_loc = project_forward(best_cross.transform.location, cross_yaw, -npc_backoff)
    npc_wp = m.get_waypoint(npc_loc, project_to_road=True,
                             lane_type=carla.LaneType.Driving)
    if npc_wp is None: return None
    ego_wp = m.get_waypoint(ego_loc)
    if ego_wp.road_id == npc_wp.road_id: return None
    if loc_dist(ego_loc, npc_wp.transform.location) < min_ego_npc_dist: return None
    return dict(
        scenario_type='side_street_emerge',
        spawn_idx=idx, ego_xy=[ego_loc.x, ego_loc.y], ego_yaw=ego_yaw,
        junction_dist=jdist,
        npc_blueprint='vehicle.audi.tt',
        npc_xy=[npc_wp.transform.location.x, npc_wp.transform.location.y],
        npc_yaw=cross_yaw,
        npc_motion=dict(mode='static_then_move',
                         start_frame=15, speed=10.0))  # cross slow enough to linger in FOV


# ============================================================
# Type 2: parked_pulls_out
# NPC parked along ego's heading, in front of ego, pulls forward at start_frame.
# Differs from #1: same road as ego, parallel direction.
# ============================================================
def discover_parked_pulls_out(m, spawn, idx,
                               forward_dist=20, lateral_offset_m=3.5,
                               min_ego_npc_dist=18.0):
    """NPC parked on shoulder/parallel lane of ego's road, ego's heading direction.
    NPC pulls forward into ego's lane at start_frame.
    """
    ego_loc = spawn.location; ego_yaw = spawn.rotation.yaw
    # NPC ahead by forward_dist, lateral right (or right side)
    desired = lateral_offset(project_forward(ego_loc, ego_yaw, forward_dist),
                              ego_yaw, lateral_offset_m)
    npc_wp = m.get_waypoint(desired, project_to_road=True,
                             lane_type=carla.LaneType.Driving)
    if npc_wp is None: return None
    # Make sure same road but maybe different lane (or shoulder)
    ego_wp = m.get_waypoint(ego_loc)
    # Must face roughly same direction as ego (within 30°)
    diff = yaw_diff_deg(npc_wp.transform.rotation.yaw, ego_yaw)
    if diff > 35: return None
    if loc_dist(ego_loc, npc_wp.transform.location) < min_ego_npc_dist: return None
    if loc_dist(ego_loc, npc_wp.transform.location) > 30: return None
    return dict(
        scenario_type='parked_pulls_out',
        spawn_idx=idx, ego_xy=[ego_loc.x, ego_loc.y], ego_yaw=ego_yaw,
        npc_blueprint='vehicle.tesla.model3',
        npc_xy=[npc_wp.transform.location.x, npc_wp.transform.location.y],
        npc_yaw=npc_wp.transform.rotation.yaw,
        npc_motion=dict(mode='static_then_move',
                         start_frame=15, speed=9.0))


# ============================================================
# Type 3: lead_brake
# NPC drives ahead of ego at same speed during anchor.
# At start_frame, brakes hard to a stop.
# Failure mode: WM extrapolates continued motion, generates moving car.
# ============================================================
def discover_lead_brake(m, spawn, idx,
                         start_dist=18.0, min_clear_dist=20.0):
    """NPC starts start_dist ahead of ego in same lane, same direction.
    NPC behavior: anchor — moves with ego at SPEED_MPS=7m/s. Pred — brakes.
    """
    ego_loc = spawn.location; ego_yaw = spawn.rotation.yaw
    npc_init = project_forward(ego_loc, ego_yaw, start_dist)
    npc_wp = m.get_waypoint(npc_init, project_to_road=True,
                             lane_type=carla.LaneType.Driving)
    if npc_wp is None: return None
    # Must be same road & same direction (within 15° — same lane geometry)
    ego_wp = m.get_waypoint(ego_loc)
    if npc_wp.road_id != ego_wp.road_id: return None
    if yaw_diff_deg(npc_wp.transform.rotation.yaw, ego_yaw) > 15: return None
    # Verify ego's lane has at least min_clear_dist of clear road ahead
    test = project_forward(ego_loc, ego_yaw, min_clear_dist)
    tw = m.get_waypoint(test, project_to_road=True,
                         lane_type=carla.LaneType.Driving)
    if tw is None or tw.is_junction:  # don't want to hit junction
        return None
    return dict(
        scenario_type='lead_brake',
        spawn_idx=idx, ego_xy=[ego_loc.x, ego_loc.y], ego_yaw=ego_yaw,
        npc_blueprint='vehicle.audi.a2',
        npc_xy=[npc_wp.transform.location.x, npc_wp.transform.location.y],
        npc_yaw=npc_wp.transform.rotation.yaw,
        npc_motion=dict(mode='move_then_brake',
                         anchor_speed=7.0,    # same as ego SPEED_MPS
                         brake_frame=15,       # brake at start of prediction
                         brake_decel=20.0))    # m/s² → stops within 2-3 frames


# ============================================================
# Type 3b: lead_cut_in
# NPC drives in an adjacent same-direction lane, visible ahead-side.
# At swerve_frame it swerves into ego's lane and stays ahead (large+central).
# ============================================================
def discover_lead_cut_in(m, spawn, idx, forward_dist=14.0):
    """NPC starts in a lane adjacent to ego's, same heading, forward_dist ahead.
    At swerve_frame, swerves laterally into ego's lane.
    """
    ego_loc = spawn.location; ego_yaw = spawn.rotation.yaw
    ego_wp = m.get_waypoint(ego_loc, lane_type=carla.LaneType.Driving)
    if ego_wp is None or ego_wp.is_junction: return None
    # Find an adjacent same-direction driving lane (right preferred, then left)
    adj = None; swerve_dir = None
    rwp = ego_wp.get_right_lane()
    if rwp is not None and rwp.lane_type == carla.LaneType.Driving and \
       yaw_diff_deg(rwp.transform.rotation.yaw, ego_yaw) < 15:
        adj = rwp; swerve_dir = -1   # NPC on ego's right -> swerve left into ego lane
    else:
        lwp = ego_wp.get_left_lane()
        if lwp is not None and lwp.lane_type == carla.LaneType.Driving and \
           yaw_diff_deg(lwp.transform.rotation.yaw, ego_yaw) < 15:
            adj = lwp; swerve_dir = 1  # NPC on ego's left -> swerve right into ego lane
    if adj is None: return None
    # Advance the NPC forward_dist down the adjacent lane
    fwd = adj.next(forward_dist)
    if not fwd: return None
    npc_wp = fwd[0]
    if npc_wp.is_junction: return None
    return dict(
        scenario_type='lead_cut_in',
        spawn_idx=idx, ego_xy=[ego_loc.x, ego_loc.y], ego_yaw=ego_yaw,
        npc_blueprint='vehicle.audi.a2',
        npc_xy=[npc_wp.transform.location.x, npc_wp.transform.location.y],
        npc_yaw=npc_wp.transform.rotation.yaw,
        npc_motion=dict(mode='move_then_swerve',
                         anchor_speed=7.0,     # same as ego -> stays ahead
                         swerve_frame=15,
                         swerve_lateral=3.5,
                         swerve_dir=swerve_dir))


# ============================================================
# Type 4: oncoming_swerve
# NPC drives in opposing lane during anchor.
# At start_frame, swerves laterally into ego's lane (head-on encounter).
# ============================================================
def discover_oncoming_swerve(m, spawn, idx,
                              start_dist=20.0, lane_offset=3.5):
    """NPC starts in opposing lane, drives toward ego. At swerve_frame
    laterally moves into ego's lane.
    """
    ego_loc = spawn.location; ego_yaw = spawn.rotation.yaw
    # Place NPC in opposing lane: forward + lateral_left (assuming right-hand traffic)
    desired = lateral_offset(project_forward(ego_loc, ego_yaw, start_dist),
                              ego_yaw, -lane_offset)  # negative = left
    npc_wp = m.get_waypoint(desired, project_to_road=True,
                             lane_type=carla.LaneType.Driving)
    if npc_wp is None: return None
    ego_wp = m.get_waypoint(ego_loc)
    # Must face OPPOSITE direction (within 30° of 180° from ego)
    diff = yaw_diff_deg(npc_wp.transform.rotation.yaw, ego_yaw + 180)
    if diff > 35: return None
    # Not junction
    if npc_wp.is_junction or ego_wp.is_junction: return None
    if loc_dist(ego_loc, npc_wp.transform.location) < 16: return None
    if loc_dist(ego_loc, npc_wp.transform.location) > 24: return None
    return dict(
        scenario_type='oncoming_swerve',
        spawn_idx=idx, ego_xy=[ego_loc.x, ego_loc.y], ego_yaw=ego_yaw,
        npc_blueprint='vehicle.dodge.charger_2020',
        npc_xy=[npc_wp.transform.location.x, npc_wp.transform.location.y],
        npc_yaw=npc_wp.transform.rotation.yaw,
        npc_motion=dict(mode='move_then_swerve',
                         anchor_speed=1.5,    # slow oncoming -> stays in frame
                         swerve_frame=15,
                         swerve_lateral=3.5,
                         # NPC faces ego+180 in the left lane; its LEFT (dir=-1)
                         # is toward ego's lane center. dir=+1 drifts it away.
                         swerve_dir=-1))


# ============================================================
# Type 5: pedestrian_cross
# Walker stands on sidewalk during anchor.
# At start_frame, walks across the road in front of ego.
# ============================================================
def discover_pedestrian_cross(m, spawn, idx,
                                forward_dist=14.0, sidewalk_offset=4.0):
    """Walker stands on right sidewalk forward_dist ahead of ego.
    At start_frame, walks left (across road).
    """
    ego_loc = spawn.location; ego_yaw = spawn.rotation.yaw
    desired = lateral_offset(project_forward(ego_loc, ego_yaw, forward_dist),
                              ego_yaw, sidewalk_offset)
    # Walker can spawn on sidewalk OR shoulder — use Sidewalk lane type
    wp = m.get_waypoint(desired, project_to_road=True,
                         lane_type=carla.LaneType.Sidewalk)
    if wp is None:
        # Fallback: any walkable surface
        wp = m.get_waypoint(desired, project_to_road=True,
                             lane_type=carla.LaneType.Any)
        if wp is None: return None
    ego_wp = m.get_waypoint(ego_loc)
    if ego_wp.is_junction: return None
    if loc_dist(ego_loc, wp.transform.location) < 11: return None
    if loc_dist(ego_loc, wp.transform.location) > 18: return None
    # Walker yaw: facing left across the road (yaw + 90° from ego)
    return dict(
        scenario_type='pedestrian_cross',
        spawn_idx=idx, ego_xy=[ego_loc.x, ego_loc.y], ego_yaw=ego_yaw,
        npc_blueprint='walker.pedestrian.0001',
        npc_xy=[wp.transform.location.x, wp.transform.location.y],
        npc_yaw=ego_yaw - 90,  # facing left across road
        npc_motion=dict(mode='static_then_move',
                         start_frame=15, speed=2.5))  # walking speed


# ============================================================
# Type registry
# ============================================================
DISCOVERERS = {
    'side_street_emerge': discover_side_street_emerge,
    'parked_pulls_out':   discover_parked_pulls_out,
    'lead_brake':         discover_lead_brake,
    'lead_cut_in':        discover_lead_cut_in,
    'oncoming_swerve':    discover_oncoming_swerve,
    'pedestrian_cross':   discover_pedestrian_cross,
}


# ============================================================
# Per-frame NPC trajectory based on motion type
# ============================================================
def compute_npc_waypoints(scenario_cfg, n_frames, dt):
    """Return list[(carla.Location, yaw_deg)] of length n_frames."""
    motion = scenario_cfg['npc_motion']
    mode = motion['mode']
    init_loc = carla.Location(x=scenario_cfg['npc_xy'][0],
                                y=scenario_cfg['npc_xy'][1],
                                z=0.0)  # caller sets z later
    init_yaw = scenario_cfg['npc_yaw']
    yaw_rad = math.radians(init_yaw)
    cos_a = math.cos(yaw_rad); sin_a = math.sin(yaw_rad)
    out = []

    if mode == 'static_then_move':
        sf = motion['start_frame']
        speed = motion['speed']
        for t in range(n_frames):
            if t < sf:
                out.append((carla.Location(init_loc.x, init_loc.y, init_loc.z), init_yaw))
            else:
                e = (t - sf) * dt
                out.append((carla.Location(init_loc.x + speed * e * cos_a,
                                              init_loc.y + speed * e * sin_a,
                                              init_loc.z), init_yaw))

    elif mode == 'move_then_brake':
        anchor_speed = motion['anchor_speed']
        brake_frame = motion['brake_frame']
        brake_decel = motion['brake_decel']
        v = anchor_speed; x_off = 0.0
        for t in range(n_frames):
            out.append((carla.Location(init_loc.x + x_off * cos_a,
                                          init_loc.y + x_off * sin_a,
                                          init_loc.z), init_yaw))
            if t < brake_frame:
                x_off += anchor_speed * dt
            else:
                # decelerate
                v = max(0.0, v - brake_decel * dt)
                x_off += v * dt

    elif mode == 'move_then_swerve':
        anchor_speed = motion['anchor_speed']
        swerve_frame = motion['swerve_frame']
        swerve_lateral = motion['swerve_lateral']
        swerve_dir = motion.get('swerve_dir', 1)  # +1 = right of heading, -1 = left
        # Lateral offset accumulates after swerve_frame, over ~5 frames
        swerve_duration = 5
        x_off = 0.0; y_off = 0.0
        # Lateral direction relative to NPC heading (toward ego's lane)
        right_yaw = math.radians(init_yaw + 90 * swerve_dir)
        rx = math.cos(right_yaw); ry = math.sin(right_yaw)
        for t in range(n_frames):
            world_x = init_loc.x + x_off * cos_a + y_off * rx
            world_y = init_loc.y + x_off * sin_a + y_off * ry
            out.append((carla.Location(world_x, world_y, init_loc.z), init_yaw))
            x_off += anchor_speed * dt
            if t >= swerve_frame:
                t_in_swerve = t - swerve_frame
                if t_in_swerve < swerve_duration:
                    y_off += (swerve_lateral / swerve_duration)
    else:
        raise ValueError(f'unknown motion mode: {mode}')
    return out
