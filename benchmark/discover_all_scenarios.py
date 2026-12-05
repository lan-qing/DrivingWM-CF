"""Discover scenarios of all types in one or more CARLA towns.

Usage:
  python benchmark/discover_all_scenarios.py --port 2000 --town Town10HD \
      --out catalogs/Town10HD.json

The default --types are the three scenario types used in the paper
(side_street_emerge, lead_cut_in, lead_brake). Additional exploratory types
from scripted_scenarios_lib.DISCOVERERS (parked_pulls_out, oncoming_swerve,
pedestrian_cross) can be requested explicitly via --types.
"""
import argparse, json, os.path as osp, sys
import carla

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from scripted_scenarios_lib import DISCOVERERS


def scan(client, town, types, verbose=True):
    world = client.get_world()
    cur_map = world.get_map().name
    if town and town not in cur_map:
        try: world = client.load_world(town)
        except RuntimeError as e:
            print(f'  load_world failed, using current: {e}')
    m = world.get_map()
    spawns = m.get_spawn_points()
    found_by_type = {t: 0 for t in types}
    found = []
    for idx, spawn in enumerate(spawns):
        for t in types:
            if t not in DISCOVERERS:
                print(f'  unknown type: {t}'); continue
            cfg = DISCOVERERS[t](m, spawn, idx)
            if cfg is not None:
                cfg['town'] = town
                found.append(cfg)
                found_by_type[t] += 1
    if verbose:
        for t, n in found_by_type.items(): print(f'  {t}: {n}')
        print(f'  total: {len(found)}')
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=2000)
    ap.add_argument('--town', default='Town10HD')
    ap.add_argument('--types', nargs='+',
                    default=['side_street_emerge', 'lead_cut_in', 'lead_brake'],
                    choices=sorted(DISCOVERERS))
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    print(f'[server] {client.get_server_version()}')
    print(f'\n=== {args.town} ===')
    found = scan(client, args.town, args.types)
    with open(args.out, 'w') as f:
        json.dump(found, f, indent=2)
    print(f'\nsaved {len(found)} → {args.out}')


if __name__ == '__main__':
    main()
