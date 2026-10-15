from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Action:
    key: str
    title: str
    instruction: str
    caution: str
    required_motion: tuple[str, ...]


ACTIONS = (
    Action(
        "shoulder_flexion", "1 / 8  肩前平举",
        "右臂自然下垂、肘伸直；向正前方抬到肩高，再回到原位。",
        "躯干不动，身体不要转向；肩、肘、腕始终面向相机。",
        ("shoulder",),
    ),
    Action(
        "elbow_flexion_down", "2 / 8  下垂位屈肘",
        "大臂贴近躯干不动，前臂屈到约90°，再完全伸回。",
        "掌心朝上或朝内均可，但全组保持一致；不要抬肩。",
        ("elbow",),
    ),
    Action(
        "elbow_flexion_front", "3 / 8  前平举位屈肘",
        "先将大臂前平举至肩高并保持，再屈肘约90°后伸直。",
        "肘点容易遮挡：身体略侧向相机，但不要转动躯干。",
        ("elbow",),
    ),
    Action(
        "shoulder_elbow_combined", "4 / 8  肩肘同步",
        "从自然下垂开始，同时前平举和屈肘到约90°，再同时返回。",
        "动作放慢，肘不要挡住肩点或腕点。",
        ("shoulder", "elbow"),
    ),
    Action(
        "shoulder_abduction", "5 / 8  肩侧平举",
        "右臂从身体右侧抬到肩高，再沿原路返回。",
        "肘尽量伸直；手臂不要离开相机画面右侧。",
        ("wrist",),
    ),
    Action(
        "horizontal_sweep", "6 / 8  肩高水平扫动",
        "右臂保持肩高，从正前方扫向身体右侧，再回到正前方。",
        "肘伸直、躯干不转；起始位就要确保三个关节可见。",
        ("wrist",),
    ),
    Action(
        "diagonal_reach", "7 / 8  三维对角线触达",
        "右手从身体右下方移动到右前上方，再沿原路返回。",
        "不要跨过躯干，避免手臂遮住肩；同时改变高、宽、深度。",
        ("wrist",),
    ),
    Action(
        "tilted_ellipse", "8 / 8  三维倾斜椭圆",
        "右手在身体右前方画一个大倾斜椭圆，一整圈算一次。",
        "椭圆尽量大而慢，躯干不动，肩肘腕始终留在画面内。",
        ("wrist_2d",),
    ),
)


def phase_text(elapsed_s: float, cycle_s: float) -> str:
    phase = elapsed_s % cycle_s
    if phase < 2.0:
        return "去程"
    if phase < 2.5:
        return "到位保持"
    if phase < 4.5:
        return "返回"
    return "原位保持"

