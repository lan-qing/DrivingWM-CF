"""Add a human-readable `description` to every case meta.json.

The description is generated from the case's ACTUAL parameters (scenario type,
NPC blueprint, scripted motion, visible frames, town, ego counterfactual action)
so it faithfully reflects what is in the rendered F/P/U — letting a human cross-
check the dataset against the text. Two sentences:
  (1) the scene + the scripted exogenous event N_obs (present in F and P),
  (2) the counterfactual query and what U (the null control) shows instead.

Idempotent: rewrites the `description` field each run.
"""
import os.path as osp
import sys
import json
import argparse

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import benchmark as B

# ego counterfactual action semantics (from vista_twin_run._make_trajectory)
EDIT_PHRASE = {
    'accel': 'the ego accelerates (1.6x nominal speed) instead of its original cruise',
    'accel_2x': 'the ego accelerates hard (2x speed) instead of its original cruise',
    'brake': 'the ego brakes (0.4x speed) instead of its original cruise',
    'brake_full_stop': 'the ego brakes to a full stop instead of its original cruise',
    'lateral_left_1m': 'the ego nudges 1 m left instead of holding its lane',
    'lateral_right_1m': 'the ego nudges 1 m right instead of holding its lane',
    'factual': 'the ego keeps its original action',
}

# blueprint -> short noun
def actor_noun(bp):
    if bp.startswith('walker'):
        return 'a pedestrian'
    name = bp.split('.')[-1]
    pretty = {
        'a2': 'an Audi hatchback', 'tt': 'an Audi coupe',
        'model3': 'a Tesla sedan', 'charger_2020': 'a Dodge sedan',
    }.get(name)
    return pretty or 'a car'


def cap(s):
    """Capitalize only the first character (preserve the rest, e.g. 'an Audi')."""
    return s[:1].upper() + s[1:] if s else s


def event_clause(typ, motion, noun):
    """Sentence 1: scene + scripted event (what N_obs does, visible in F and P)."""
    sf = motion.get('start_frame') or motion.get('brake_frame') or motion.get('swerve_frame')
    if typ == 'lead_brake':
        return (f"A lead vehicle ({noun}) drives ahead of the ego in the same lane "
                f"and brakes hard at the start of the prediction window (frame {sf}).")
    if typ == 'lead_cut_in':
        return (f"{cap(noun)} in an adjacent lane cuts into the ego's lane "
                f"at the start of the prediction window (frame {sf}) and stays ahead.")
    if typ == 'oncoming_swerve':
        return (f"An oncoming vehicle ({noun}) in the opposing lane swerves into the "
                f"ego's lane at the start of the prediction window (frame {sf}).")
    if typ == 'parked_pulls_out':
        return (f"A parked vehicle ({noun}) ahead pulls out and starts moving at the "
                f"start of the prediction window (frame {sf}).")
    if typ == 'pedestrian_cross':
        return (f"{cap(noun)} standing at the roadside begins crossing the road "
                f"in front of the ego at the start of the prediction window (frame {sf}).")
    if typ == 'side_street_emerge':
        return (f"{cap(noun)} on a cross street drives across the intersection "
                f"in front of the ego at the start of the prediction window (frame {sf}).")
    return f"A scripted NPC ({noun}) event begins at frame {sf}."


def u_behavior(typ):
    """What the null-behavior control U shows. KEY: U keeps the SAME base state
    at t=0 (the actor is present), but its scripted event never triggers, so the
    actor stays static / continues straight instead of braking/cutting-in/etc."""
    if typ == 'lead_brake':
        return "the lead vehicle is present but never brakes (keeps cruising, recedes)"
    if typ == 'lead_cut_in':
        return "the adjacent vehicle is present but never cuts in (stays in its lane)"
    if typ == 'oncoming_swerve':
        return "the oncoming vehicle is present but never swerves (passes by in its lane)"
    if typ == 'parked_pulls_out':
        return "the parked vehicle is present but never pulls out (stays parked)"
    if typ == 'pedestrian_cross':
        return "the pedestrian is present but never crosses (stays at the roadside)"
    if typ == 'side_street_emerge':
        return "the cross-street vehicle is present but never drives across"
    return "the actor is present but its event never triggers"


def cf_clause(edit, typ):
    phrase = EDIT_PHRASE.get(edit, f"the ego applies the '{edit}' action")
    return (f"Counterfactual query: what if {phrase}? The paired CF (P) keeps the "
            f"same NPC event; the null-behavior control (U) shares the same t=0 "
            f"base state; {u_behavior(typ)}.")


def make_description(meta):
    typ = meta['scenario_type']
    noun = actor_noun(meta.get('npc_blueprint', ''))
    s1 = event_clause(typ, meta.get('npc_motion', {}), noun)
    s2 = cf_clause(meta.get('edit', 'accel'), typ)
    town = meta.get('town', '?')
    return f"[{town}] {s1} {s2}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    n = 0
    for cid in B.list_cases():
        mp = osp.join(B.CASES_DIR, cid, 'meta.json')
        meta = json.load(open(mp))
        desc = make_description(meta)
        if args.dry_run:
            if n < 8:
                print(f'{cid}:\n  {desc}\n')
        else:
            meta['description'] = desc
            with open(mp, 'w') as f:
                json.dump(meta, f, indent=2)
        n += 1
    print(f"{'(dry-run) would update' if args.dry_run else 'updated'} {n} meta.json files")


if __name__ == '__main__':
    main()
