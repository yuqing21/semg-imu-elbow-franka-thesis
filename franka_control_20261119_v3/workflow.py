#!/usr/bin/env python3
"""Interactive return-to-reference then path-selected offline replay. Preview by default."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from planner import certify, home_points, human_points, map_points, mapping_audit, vector, write_plan

ROOT = Path(__file__).resolve().parent
POSE_TOLERANCE_RAD = .001


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def check_at_home(state, reference):
    # Validate status, velocity, complete shape BEFORE numerical closeness.
    home_points(state, reference)
    q = vector(state.get('q_rad', state.get('q')), 7, 'actual q')
    ref = vector(reference['q_rad'], 7, 'home reference')
    if max(abs(a-b) for a, b in zip(q, ref)) > POSE_TOLERANCE_RAD:
        raise ValueError('Robot not at recorded zero. Run return-to-reference again; no automatic jump.')


def read_state(options):
    if options.offline_state:
        if options.allow_motion:
            raise ValueError('Offline test state cannot be used with motion permission')
        return read_json(options.offline_state)
    result = subprocess.run([str(options.state_reader), options.robot_ip],
                            capture_output=True, text=True, timeout=12, check=True)
    state = json.loads(result.stdout.strip())
    if state.get('schema') != 'franka-state-once/v1' or state.get('robot_ip') != options.robot_ip:
        raise ValueError('Unexpected read-only robot-state identity')
    return state


def build_candidate(kind, state, reference, config, trajectory=None):
    if kind not in ('home', 'replay'):
        raise ValueError('Unknown operation')
    if config.get(kind + '_path_verified') is not True:
        raise ValueError(kind + ' path has NOT been verified onsite; refuse planning/execution')
    if kind == 'home':
        rows = home_points(state, reference)
    elif kind == 'replay':
        check_at_home(state, reference)
        rows = map_points(human_points(trajectory), reference['q_rad'],
                          config.get('signs_J4_J6'), config.get('gains_J4_J6'), config.get('max_robot_delta_deg_J4_J6'))
    else:
        raise ValueError('Unknown operation')
    return rows, certify(rows, config)


def analyze_path(config, reference, path):
    """Mapping-only preview independent of robot state; never certifies/executes."""
    path = Path(path).expanduser().resolve(strict=True)
    points = human_points(read_json(path))
    rows = map_points(points, vector(reference['q_rad'],7,'reference'),
                      config.get('signs_J4_J6'),config.get('gains_J4_J6'),config.get('max_robot_delta_deg_J4_J6'))
    report = mapping_audit(points,rows,config)
    report.update(trajectory_path=str(path),human_source_sha256=digest(path),
                  reference=reference,config=config,execution_permitted=False,
                  robot_connection_attempted=False)
    print('仅映射预览，不检查或移动实际机器人。')
    print('原始肩/肘峰值:',report['raw_human_peaks_deg'])
    print('限幅点数:',report['capped_point_count'])
    print('七关节目标范围（度）:',report['robot_joint_ranges_deg'])
    print('注意：该结果不是系统版本/物理限位/碰撞/动态检查通过。')
    return report


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def preview_summary(kind, rows, certified):
    print('\n操作:', '归零（七关节均可能运动）' if kind == 'home' else '轨迹播放（只允许J4/J6变化）')
    print('首点（度）:', [round(x*180/3.141592653589793, 3) for x in rows[0][1]])
    print('末点（度）:', [round(x*180/3.141592653589793, 3) for x in rows[-1][1]])
    print('目标范围（度）:', [[round(min(q[j] for _,q in rows)*180/3.141592653589793,3),
                                  round(max(q[j] for _,q in rows)*180/3.141592653589793,3)] for j in range(7)])
    print('逐段重定时后时长:', round(certified[0][-1][0],3), '秒；有效总时长比:', round(certified[-1],3))
    print('以上只是关节空间检查，不是碰撞或安全认证。')


def operation(options, kind, trajectory_path=None, ask=input):
    config = read_json(options.config)  # Reload each operation; never silently override.
    reference = read_json(options.reference)
    state = read_state(options)
    trajectory = None
    if trajectory_path is not None:
        trajectory_path = Path(trajectory_path).expanduser().resolve(strict=True)
        trajectory = read_json(trajectory_path)
    rows, certified = build_candidate(kind, state, reference, config, trajectory)
    preview_summary(kind, rows, certified)
    if not options.allow_motion:
        print('仅预览，未归零、未播放。需现场验收后显式使用 --allow-motion。')
        return False
    word = 'CONFIRM_HOME' if kind == 'home' else 'CONFIRM_PLAY'
    if ask('现场已确认当前整段路径安全、人员离开且有人看守急停。输入 '+word+' 才执行：').strip() != word:
        print('已取消；未运动。')
        return False
    # A new state read in the C++ executor checks posture/velocity again before control.
    # No shell interpolation: paths are passed as argv, not commands.
    output_dir = options.session_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%fZ')
    plan = output_dir / (kind+'_'+stamp+'.plan')
    provenance = {'reference_sha256': digest(options.reference), 'config_sha256': digest(options.config),
                  'actual_state': state, 'kind': kind}
    if trajectory_path is not None:
        provenance.update(human_source=str(trajectory_path), human_source_sha256=digest(trajectory_path))
        provenance['mapping_audit'] = mapping_audit(human_points(trajectory),rows,config)
    # Detect local configuration edits during the confirmation prompt.
    if (read_json(options.config) != config or read_json(options.reference) != reference
        or (trajectory_path is not None and read_json(trajectory_path) != trajectory)):
        raise ValueError('Configuration/reference changed during confirmation; restart operation')
    audit = write_plan(plan, rows, config, certified, provenance, kind=kind)
    with plan.with_suffix('.audit.json').open('x', encoding='utf-8') as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    token = ('I_CONFIRM_HOME_ALL_7_JOINTS_AND_CLEAR_PATH' if kind == 'home'
             else 'I_CONFIRM_PHYSICAL_LIMITS_MAPPING_AND_CLEAR_WORKSPACE')
    result = subprocess.run([str(options.binary.resolve()), '--execute', options.robot_ip,
                             str(plan), str(plan.with_suffix('.feedback.csv')), token, '--confirm-onsite'])
    with plan.with_suffix('.result.json').open('x', encoding='utf-8') as f:
        json.dump({'kind':kind, 'returncode':result.returncode,
                   'completed_at_utc':datetime.now(timezone.utc).isoformat()},f,indent=2)
    if result.returncode:
        raise ValueError('Execution stopped/failed. No automatic retry, recovery or return.')
    if kind == 'home':
        check_at_home(read_state(options), reference)
        print('归零完成，并已重新读取七关节验证。')
    return True


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robot-ip', default='172.16.0.2')
    parser.add_argument('--config', type=Path, default=ROOT/'session_config.json')
    parser.add_argument('--reference', type=Path, default=ROOT/'home_reference.json')
    parser.add_argument('--binary', type=Path, default=ROOT/'build/franka_offline_replay')
    parser.add_argument('--state-reader', type=Path, default=Path('/opt/semg-fr3/bin/robot_state_once'))
    parser.add_argument('--session-dir', type=Path, default=ROOT/'sessions')
    parser.add_argument('--allow-motion', action='store_true', help='Allows per-operation confirmation; does not itself start movement')
    parser.add_argument('--offline-state', type=Path, help='Preview/test only; cannot be combined with --allow-motion')
    parser.add_argument('--analyze', type=Path, help='Analyze one human trajectory and exit, no robot connection')
    opts = parser.parse_args(argv)
    if opts.allow_motion and opts.offline_state:
        parser.error('--offline-state cannot be used for motion')
    if opts.analyze:
        if opts.allow_motion:
            parser.error('--analyze cannot be used with --allow-motion')
        try:
            analyze_path(read_json(opts.config),read_json(opts.reference),opts.analyze)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            parser.error(str(exc))
        return 0
    active_reference = read_json(opts.reference)
    active_config = read_json(opts.config)
    print('当前零位（七关节，度）：', [round(x*180/3.141592653589793, 3) for x in active_reference['q_rad']])
    print('J4/J6方向、增益、增量上限（度）：', active_config.get('signs_J4_J6'), active_config.get('gains_J4_J6'), active_config.get('max_robot_delta_deg_J4_J6'))
    print('运动模式:', '需每次现场确认' if opts.allow_motion else '关闭：仅预览')
    home_verified = False
    while True:
        try:
            choice = input('\n1 准备归零；2 输入路径并播放（须先归零成功）；3 仅检查轨迹路径；0 退出\n> ').strip()
            if choice == '0':
                return 0
            if choice == '1':
                home_verified = False
                home_verified = operation(opts, 'home')
            elif choice == '2':
                if not home_verified:
                    print('拒绝：本次入口尚未完成并验证归零。先选1。')
                    continue
                home_verified = False  # Any interrupted/failed playback invalidates readiness.
                path = input('人体角度JSON的路径：').strip()
                operation(opts, 'replay', path)
                check_at_home(read_state(opts), read_json(opts.reference))
                home_verified = True
            elif choice == '3':
                path = input('人体角度JSON的路径：').strip()
                analyze_path(read_json(opts.config),read_json(opts.reference),path)
            else:
                print('请选择0/1/2/3。')
        except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
            home_verified = False
            print('已拦截：', exc)
        except (KeyboardInterrupt, EOFError):
            print('\n已退出，不自动回位或重启。')
            return 0


if __name__ == '__main__':
    raise SystemExit(main())
