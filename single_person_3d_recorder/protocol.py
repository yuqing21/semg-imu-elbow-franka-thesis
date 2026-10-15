"""Recording protocol definitions independent from the GUI and hardware."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MotionStep:
    key: str
    title: str
    instruction: str
    duration_s: float
    color: str


@dataclass(frozen=True, slots=True)
class Action:
    key: str
    title: str
    instruction: str
    caution: str


ACTIONS: tuple[Action, ...] = (
    Action(
        "shoulder_flexion",
        "肩前平举",
        "肘伸直，右臂从自然下垂向正前方抬至肩高，再返回。",
        "躯干正对相机，不后仰，不耸肩。",
    ),
    Action(
        "elbow_flexion_down",
        "下垂位屈肘",
        "大臂贴近躯干保持不动，屈肘至约90度再伸直。",
        "只动前臂，不要抬肩；全组保持相同掌心方向。",
    ),
    Action(
        "elbow_flexion_front",
        "前平举位屈肘",
        "大臂保持正前方肩高，屈肘至约90度再伸直。",
        "肩高保持稳定；身体略侧向相机，避免腕点被肘遮挡。",
    ),
    Action(
        "shoulder_elbow_combined",
        "前平举同时屈肘",
        "右大臂向正前方抬至肩高，同时屈肘至约90度，再同步返回自然下垂、肘伸直。",
        "肩和肘同时平稳运动；躯干不后仰、不转动。",
    ),
    Action(
        "shoulder_abduction",
        "肩侧平举",
        "肘伸直，右臂从身体右侧抬到肩高，再沿原路返回。",
        "躯干不侧倾；手臂全程不要离开画面右侧。",
    ),
    Action(
        "horizontal_sweep",
        "肩高水平扫动",
        "右臂保持肩高、肘伸直，从正前方扫向身体右侧，再回到正前方。",
        "躯干不转动；本动作的起始位是正前方肩高。",
    ),
    Action(
        "diagonal_reach",
        "三维对角线触达",
        "右手从身体右下方移动到右前上方，再沿原路返回。",
        "不要跨过躯干；同时产生高度、横向和深度变化。",
    ),
    Action(
        "tilted_ellipse",
        "三维倾斜椭圆",
        "右手在身体右前方缓慢画一个大倾斜椭圆，一整圈后回到起点。",
        "躯干不动；肩、肘、腕始终保留在相机画面内。",
    ),
    Action(
        "elbow_flexion_abducted",
        "侧平举位屈肘",
        "右大臂保持在身体侧方约60至90度，前臂屈至约90度，再伸回本动作起始位置。",
        "保持大臂高度和方向稳定，只屈伸肘；躯干不侧倾，并确保腕部不被肘部遮挡。",
    ),
)


def repetition_steps(
    move_s: float,
    hold_s: float,
    return_s: float,
    rest_s: float,
) -> tuple[MotionStep, ...]:
    return (
        MotionStep("move", "移动", "缓慢移动到目标位置", move_s, "#f4b942"),
        MotionStep("hold", "保持", "保持当前位置，不要晃动", hold_s, "#2ab7ca"),
        MotionStep("return", "返回", "缓慢回到本动作的起始位置", return_s, "#7bc96f"),
        MotionStep("rest", "稳定", "保持起始位置，准备下一次", rest_s, "#8f9bb3"),
    )


def total_repetitions(actions: int, sets_per_action: int, repetitions_per_set: int) -> int:
    if min(actions, sets_per_action, repetitions_per_set) <= 0:
        raise ValueError("actions, sets and repetitions must be positive")
    return actions * sets_per_action * repetitions_per_set
