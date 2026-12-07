"""The car stops at the goal only when the final speed is 0 and goal_point is the real goal."""

import json
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np

from avlite.c20_planning.c21_planning_model import GlobalPlan
from avlite.c20_planning.c24_global_hdmap_planners import (
    HDMapGlobalPlanner,
    smoothen_path_savgol,
    velocity_profile_by_arclength,
)
from avlite.c40_execution.c47_execution_tasks import GoalArrivalMonitor

REPO_ROOT = Path(__file__).resolve().parents[2]
SHIPPED_PLAN = REPO_ROOT / "avlite" / "data" / "20260702_045340_global_plan.json"


def _dense_plan(n=60, spacing=0.3):
    path = [(i * spacing, 0.0) for i in range(n)]
    velocity = list(np.linspace(10.0, 0.0, n))
    return GlobalPlan(
        path=path,
        velocity=velocity,
        left_boundary_d=[1.0] * n,
        right_boundary_d=[-1.0] * n,
    )


def test_smoothen_keeps_terminal_point_and_velocity():
    plan = _dense_plan()
    n_before = len(plan.path)
    last_point, last_v = plan.path[-1], plan.velocity[-1]
    assert last_v == 0.0
    out = smoothen_path_savgol(plan, min_spacing=0.5, window_length=7, polyorder=3)
    assert len(out.path) < n_before
    # Savgol shifts the goal by about 0.02 m. Dropping it used to land near x=17.4.
    assert abs(float(out.path[-1][0]) - last_point[0]) < 0.05
    assert abs(float(out.path[-1][1]) - last_point[1]) < 0.05
    assert out.velocity[-1] == 0.0


def test_velocity_profile_short_plan_tapers_to_zero():
    # 4.5 m is shorter than two 10 m ramps, so the peak stays under max speed.
    path = [(i * 0.5, 0.0) for i in range(10)]
    v = velocity_profile_by_arclength(path, max_velocity=10.0, min_v=3.0, ramp_m=10.0)
    assert len(v) == 10
    assert v[0] == 3.0
    assert max(v) < 10.0
    assert v[-1] == 0.0


def test_velocity_profile_long_plan_ramps_cruises_and_stops():
    path = [(i * 0.5, 0.0) for i in range(101)]
    v = velocity_profile_by_arclength(path, max_velocity=10.0, min_v=3.0, ramp_m=10.0)
    assert len(v) == 101
    assert v[0] == 3.0
    assert max(v) == 10.0
    assert v[-1] == 0.0
    tail = v[-21:]
    assert all(b < a for a, b in zip(tail, tail[1:]))


def test_velocity_profile_degenerate_paths():
    assert velocity_profile_by_arclength([], 10.0, 3.0) == []
    assert velocity_profile_by_arclength([(0.0, 0.0)], 10.0, 3.0) == [0.0]
    assert velocity_profile_by_arclength([(0.0, 0.0), (0.0, 0.0)], 10.0, 3.0) == [0.0, 0.0]


def _write_plan(directory, name, speed, n=4):
    data = {
        "ReferenceLine": [[float(i), 0.0, 0.0] for i in range(n)],
        "LeftBound": [1.0] * n,
        "RightBound": [-1.0] * n,
    }
    if speed is not None:
        data["ReferenceSpeed"] = speed
    path = directory / name
    path.write_text(json.dumps(data))
    return path


def test_from_file_shipped_plan_ends_at_standstill():
    plan = GlobalPlan.from_file(str(SHIPPED_PLAN))
    assert plan.velocity[-1] == 0.0
    assert plan.goal_point == plan.path[-1]
    assert plan.start_point == plan.path[0]
    assert len(plan.velocity) == len(plan.path)


def test_from_file_decel_tail_never_raises_speed(tmp_path):
    saved = [10.0, 10.0, 1.0, 0.5, 0.2]
    plan = GlobalPlan.from_file(str(_write_plan(tmp_path, "slow_tail.json", saved, n=5)))
    assert plan.velocity[-1] == 0.0
    assert all(new <= old for new, old in zip(plan.velocity, saved))
    assert plan.velocity[2] == 1.0


def test_from_file_bad_velocity_does_not_crash(tmp_path):
    missing = GlobalPlan.from_file(str(_write_plan(tmp_path, "missing.json", None)))
    assert missing.velocity is None
    number = GlobalPlan.from_file(str(_write_plan(tmp_path, "number.json", 5.0)))
    assert number.velocity == 5.0
    empty = GlobalPlan.from_file(str(_write_plan(tmp_path, "empty.json", [])))
    assert empty.velocity == []
    one = GlobalPlan.from_file(str(_write_plan(tmp_path, "one.json", [4.0], n=1)))
    assert one.velocity == [0.0]


def _stub_plan():
    xs = np.arange(0.0, 100.5, 0.5)
    lane = SimpleNamespace(
        uid="lane-1",
        id="-1",
        road_id="road-1",
        lane_section_idx=0,
        width=3.5,
        center_line=np.vstack([xs, np.zeros_like(xs)]),
        reverse=None,
    )
    graph = nx.DiGraph()
    graph.add_node("lane-1")
    hdmap = SimpleNamespace(
        road_network={"road-1": True},
        lane_network=graph,
        lane_by_uid={"lane-1": lane},
        find_nearest_road=lambda *xy: SimpleNamespace(uid="road-1"),
        find_nearest_lane_and_idx=lambda x, y: (
            lane,
            int(np.argmin(np.abs(xs - x))),
        ),
    )
    planner = HDMapGlobalPlanner(hdmap, max_velocity=10.0, wp_to_full_velocity=20)
    planner.set_start_goal((5.0, 0.0), (95.0, 0.0))
    return planner.plan()


def test_plan_keeps_goal_metadata_and_stops():
    plan = _stub_plan()
    assert plan.start_point == (5.0, 0.0)
    assert plan.goal_point == (95.0, 0.0)
    assert len(plan.velocity) == len(plan.path)
    assert plan.velocity[-1] == 0.0
    assert abs(float(plan.path[-1][0]) - 95.0) < 0.1
    assert plan.race_mode is False


def _executer(goal, ego_xy):
    notified = []
    task_runner = SimpleNamespace(notify=lambda event: notified.append(event))
    local_planner = SimpleNamespace(global_plan=GlobalPlan(goal_point=goal))
    ego_state = SimpleNamespace(x=ego_xy[0], y=ego_xy[1])
    executer = SimpleNamespace(
        local_planner=local_planner, ego_state=ego_state, task_runner=task_runner
    )
    return executer, notified


def test_goal_arrival_monitor_fires_at_real_goal():
    executer, notified = _executer(goal=(100.0, 100.0), ego_xy=(100.0, 100.0))
    GoalArrivalMonitor().execute(executer)
    assert len(notified) == 1


def test_goal_arrival_monitor_ignores_origin_when_goal_is_elsewhere():
    executer, notified = _executer(goal=(100.0, 100.0), ego_xy=(0.0, 0.0))
    GoalArrivalMonitor().execute(executer)
    assert notified == []


def test_goal_arrival_monitor_symptom_of_reset_goal():
    executer, notified = _executer(goal=(0.0, 0.0), ego_xy=(100.0, 100.0))
    GoalArrivalMonitor().execute(executer)
    assert notified == []
