"""Offline J4/J6 replay planning. Never connects to a robot."""
import argparse
import hashlib
import json
import math
from pathlib import Path

J6_MAX_RAD = math.radians(255.0)


def vector(value, n, label):
    if not isinstance(value, list) or len(value) != n:
        raise ValueError(label + ': wrong length')
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in value):
        raise ValueError(label + ': finite numbers required')
    return list(value)


def human_points(document):
    if document.get('kind') != 'unmapped_human_angles' or document.get('units') != {'angle': 'radian', 'time': 'second'}:
        raise ValueError('Only explicit unmapped human radians/seconds accepted; no Gazebo joint commands')
    points = document.get('points', [])
    if len(points) < 2 or len(points) > 50000:
        raise ValueError('Require 2..50000 points')
    result = []
    for point in points:
        row = vector([point.get('time_s'), point.get('human_shoulder_target_rad'), point.get('human_elbow_target_rad')], 3, 'human point')
        if row[0] < 0 or (result and row[0] <= result[-1][0]):
            raise ValueError('Times must be nonnegative and strictly increasing')
        if any(x < -1e-8 or x > math.pi for x in row[1:]):
            raise ValueError('Human target outside 0..pi')
        result.append(row)
    if result[0][0] != 0 or max(abs(x) for x in result[0][1:]) > math.radians(.05):
        raise ValueError('Require t=0 and neutral first human point; no automatic rebasing')
    if max(abs(x) for x in result[-1][1:]) > math.radians(.05):
        raise ValueError('Require neutral final human point; no fabricated return')
    return result


def map_points(points, q0, signs, gains, caps_deg=None):
    vector(q0, 7, 'q0')
    if q0[5] > J6_MAX_RAD:
        raise ValueError('J6 zero exceeds absolute 255deg application ceiling')
    vector(signs, 2, 'signs')
    vector(gains, 2, 'gains')
    caps = None
    if caps_deg is not None:
        caps = [math.radians(x) for x in vector(caps_deg, 2, 'robot increment caps')]
        if any(x <= 0 or x > math.pi/2 for x in caps):
            raise ValueError('Robot increment caps must be in (0,90] degrees')
    maximum_gain = 1.0 if caps is not None else .5
    if any(s not in (-1, 1) for s in signs) or any(g <= 0 or g > maximum_gain for g in gains):
        raise ValueError('Explicit directions required; unit gain only allowed with <=90deg robot increment cap')
    rows = []
    for t, shoulder, elbow in points:
        q = list(q0)
        deltas = [gains[0]*(shoulder-points[0][1]), gains[1]*(elbow-points[0][2])]
        if caps is not None:
            deltas = [max(0., min(x, cap)) for x, cap in zip(deltas, caps)]
        q[3] += signs[0] * deltas[0]
        q[5] = min(J6_MAX_RAD, q[5] + signs[1] * deltas[1])
        rows.append((t, q))
    return rows


def certify(rows, config):
    if config.get('robot_system_limits_verified') is not True:
        raise ValueError('BLOCKED: physical limits must match the verified robot system version')
    source = config.get('limits_source')
    if config.get('robot_model_verified') is not True or config.get('onsite_envelope_verified') is not True or not isinstance(source, str) or not source.strip():
        raise ValueError('BLOCKED: robot model, sourced physical limits and onsite envelope must be verified')
    lo = vector(config.get('physical_min_rad'), 7, 'physical_min_rad')
    hi = vector(config.get('physical_max_rad'), 7, 'physical_max_rad')
    slo = vector(config.get('session_min_rad'), 7, 'session_min_rad')
    shi = vector(config.get('session_max_rad'), 7, 'session_max_rad')
    margin = config.get('physical_margin_rad')
    if not isinstance(margin, (int, float)) or isinstance(margin, bool) or not math.isfinite(margin) or margin <= 0:
        raise ValueError('Positive physical margin required')
    lower = [max(a + margin, b) for a, b in zip(lo, slo)]
    upper = [min(a - margin, b) for a, b in zip(hi, shi)]
    upper[5] = min(upper[5], J6_MAX_RAD)
    if any(a >= b for a, b in zip(lower, upper)):
        raise ValueError('Empty physical/session limit intersection')
    for index, (_, q) in enumerate(rows):
        for j in range(7):
            if not lower[j] <= q[j] <= upper[j]:
                raise ValueError(f'BLOCKED: point {index}, J{j+1}={q[j]:.6f}, allowed [{lower[j]:.6f},{upper[j]:.6f}]; no clipping')
    speed = vector(config.get('max_velocity_rad_s'), 7, 'speed')
    accel = vector(config.get('max_acceleration_rad_s2'), 7, 'acceleration')
    jerk = vector(config.get('max_jerk_rad_s3'), 7, 'jerk')
    if any(x <= 0 for x in speed + accel + jerk) or max(speed) > .2 or max(accel) > .5 or max(jerk) > 2:
        raise ValueError('Initial replay software ceilings: v<=.2, a<=.5, jerk<=2; also obey robot-specific limits')
    # Each interval is a monotone quintic with ZERO velocity/acceleration at knots.
    # Exact maxima: 1.875*d/T, (10/sqrt(3))*d/T^2, 60*d/T^3.
    minimum_scale = max(1., float(config.get('minimum_time_scale', 1.)))
    if not math.isfinite(minimum_scale):
        raise ValueError('Nonfinite time scale')
    output = [(rows[0][0] * minimum_scale, rows[0][1])]
    for (ta, qa), (tb, qb) in zip(rows, rows[1:]):
        dt = tb - ta
        if dt <= 0:
            raise ValueError('Retiming requires increasing timestamps')
        interval = dt * minimum_scale
        for j, (a, b) in enumerate(zip(qa, qb)):
            d = abs(b - a)
            interval = max(interval, 1.875*d/speed[j], math.sqrt((10/math.sqrt(3))*d/accel[j]), (60*d/jerk[j])**(1/3))
        output.append((output[-1][0] + interval * 1.01, qb))
    factor = (output[-1][0]-output[0][0])/(rows[-1][0]-rows[0][0])
    if output[-1][0] > 300:
        raise ValueError('Retimed duration exceeds initial 300s ceiling; choose a shorter segment')
    return output, lower, upper, speed, accel, jerk, factor


def mapping_audit(points, rows, config):
    gains = vector(config.get('gains_J4_J6'), 2, 'gains')
    caps_deg = vector(config.get('max_robot_delta_deg_J4_J6'), 2, 'caps')
    cap_rows = []
    for index, (t, shoulder, elbow) in enumerate(points):
        raw = [shoulder-points[0][1], elbow-points[0][2]]
        requested = [math.degrees(g*x) for g,x in zip(gains,raw)]
        limited = [math.degrees(rows[index][1][j]-rows[0][1][j])*config['signs_J4_J6'][k]
                   for k,j in enumerate((3,5))]
        if any(abs(a-b)>1e-9 for a,b in zip(requested,limited)):
            cap_rows.append({'source_index':index,'source_time_s':t,
                             'requested_robot_increment_deg':requested,'limited_robot_increment_deg':limited})
    return {'raw_human_peaks_deg':[max(math.degrees(p[k]) for p in points) for k in (1,2)],
            'robot_increment_caps_deg':caps_deg,'absolute_J6_ceiling_deg':255.0,'capped_point_count':len(cap_rows),
            'capped_points':cap_rows,
            'robot_joint_ranges_deg':[[math.degrees(min(q[j] for _,q in rows)),math.degrees(max(q[j] for _,q in rows))] for j in range(7)],
            'source_unchanged':True,'warning':'Limited robot targets are NOT raw model outputs or accuracy evidence.'}


def home_points(state, reference):
    """Explicit all-seven-joint return candidate, not an automatic startup move."""
    start = vector(state.get('q_rad', state.get('q')), 7, 'current q')
    target = vector(reference.get('q_rad'), 7, 'reference q')
    velocity = vector(state.get('dq_rad_s', state.get('dq')), 7, 'current dq')
    if state.get('current_errors_empty') is not True or state.get('last_motion_errors_empty') is not True:
        raise ValueError('Robot errors or missing error status; no automatic recovery')
    if max(abs(x) for x in velocity) > .005:
        raise ValueError('Robot not stationary')
    return [(0., start), (5., target)]


def write_plan(path, rows, config, certified, provenance, kind='replay'):
    if kind not in ('replay', 'home'):
        raise ValueError('Unknown plan kind')
    output, lo, hi, v, a, jerk, scale = certified
    with path.open('x', encoding='ascii') as f:
        f.write('FRANKA_HOME_V1\n' if kind == 'home' else 'FRANKA_POSITIVE_CAPPED_V3\n')
        for values in (rows[0][1], lo, hi, v, a, jerk):
            f.write(' '.join(format(x, '.17g') for x in values) + '\n')
        f.write(str(len(output)) + '\n')
        for t, q in output:
            f.write(' '.join(format(x, '.17g') for x in [t, *q]) + '\n')
    return {'execution_plan_generated': True, 'kind': kind, 'time_scale': scale, 'retiming_method':'per_interval_quintic; time_scale is effective duration ratio, not uniform', 'duration_s': output[-1][0],
            'provenance': provenance, 'config': config,
            'plan_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'note': 'Joint-space mathematical checks only; not collision/workspace/onsite safety certification. Offline replay, not realtime decoding.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True, type=Path)
    p.add_argument('--config', required=True, type=Path)
    p.add_argument('--starting-pose', required=True, type=Path)
    p.add_argument('--output', type=Path, help='Explicit separate new .plan path; never overwrite')
    args = p.parse_args()
    report = {'execution_plan_generated': False}
    try:
        c = json.loads(args.config.read_text(encoding='utf-8-sig'))
        snapshot = json.loads(args.starting_pose.read_text(encoding='utf-8-sig'))
        points = human_points(json.loads(args.input.read_text(encoding='utf-8-sig')))
        q0 = vector(snapshot['q_rad'], 7, 'snapshot q')
        report.update(points=len(points), starting_q_rad=q0, old_J4_min_rad=-2.70,
                      old_J4_envelope_accepts_start=q0[3] >= -2.70,
                      old_limit_is_not_a_robot_specification=True)
        rows = map_points(points, q0, c.get('signs_J4_J6'), c.get('gains_J4_J6'), c.get('max_robot_delta_deg_J4_J6'))
        report['mapped_joint_range_rad'] = [[min(q[j] for _, q in rows), max(q[j] for _, q in rows)] for j in range(7)]
        checked = certify(rows, c)
        report.update(validation_passed=True, duration_s=checked[0][-1][0], time_scale=checked[-1])
        if args.output:
            provenance = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in [('human_source_sha256', args.input), ('config_sha256', args.config), ('starting_snapshot_sha256', args.starting_pose)]}
            report.update(write_plan(args.output, rows, c, checked, provenance))
            with args.output.with_suffix(args.output.suffix + '.audit.json').open('x', encoding='utf-8') as audit:
                audit.write(json.dumps(report, indent=2))
    except (ValueError, KeyError, OSError, TypeError) as exc:
        report.update(validation_passed=False, reason=str(exc))
        print(json.dumps(report, indent=2))
        return 2
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
