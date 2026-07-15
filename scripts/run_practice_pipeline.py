"""Minimal Problem/Method/run() pipeline demonstrating the human-in-the-loop
reset mechanism from the "Design Doc: Initial Pipeline Setup" (Human in the
Loop Practice Makes Perfect), using the Tossing Room environment and the
oracle approach.

This is deliberately separate from predicators/main.py rather than a
modification of it: main.py's episode loop gives every approach a free
env.reset() before each episode, which is exactly the assumption this
design doc's Problem/Method framework rejects ("the environment does not
'auto-reset', which is necessary for continual learning as a whole").
Changing that in main.py would change behavior for every environment and
approach in the repo; this script instead implements the doc's run(problem,
method) loop standalone, scoped to this one demo.

v0 simplification (per the doc's own "Human Cost estimation" section being
future work): Problem.send_command_to_human does not do any real cost
estimation or planning over a fixed skill set. It always succeeds at a
constant cost, and only handles moving the robot (not general re-stating
of arbitrary goal atoms) -- everything else in the state (bucket
fullness, item positions) is left as-is, since a human physically walking
the robot back doesn't undo whatever the robot already accomplished.

Usage:
    python scripts/run_practice_pipeline.py [--make_video]
"""

import argparse
import logging
from typing import Callable, Dict, List, Optional, Tuple

from predicators import utils
from predicators.approaches import ApproachFailure, ApproachTimeout
from predicators.approaches.oracle_approach import OracleApproach
from predicators.envs.tossing_room import TossingRoomEnv
from predicators.ground_truth_models import get_gt_nsrts, get_gt_options
from predicators.settings import CFG
from predicators.structs import Action, EnvironmentTask, GroundAtom, State, \
    Task

# v0 stub: send_command_to_human always succeeds at this fixed cost,
# regardless of the actual start/goal states. Replacing this with a real
# cost model (e.g. a hand-coded search over a fixed skill set, per the
# design doc's "Human Cost estimation" section) is future work.
HUMAN_RESET_COST = 10.0


class Problem:
    """Owns the ground-truth state and the (stubbed) human-cost oracle.

    Mirrors the design doc's `Problem` class: `get_current_state`,
    `transition_function`, `reset_environment` (the wrapper's own hard
    reset, not meant to be invoked by the robot), and
    `send_command_to_human` (the "ask a human to do something" function).
    """

    def __init__(self, env: TossingRoomEnv, initial_state: State) -> None:
        self._env = env
        self._initial_state = initial_state
        self._state = initial_state.copy()

    def get_current_state(self) -> State:
        """The ground-truth state right now."""
        return self._state

    def get_initial_state(self) -> State:
        """The state this Problem was constructed with."""
        return self._initial_state

    def transition_function(self, action: Action) -> State:
        """Applies action and updates (and returns) the current state."""
        self._state = self._env.simulate(self._state, action)
        return self._state

    def reset_environment(self) -> None:
        """Hard reset to the initial state distribution. Per the design
        doc, this isn't something the robot invokes -- it's just used by
        the wrapper before train time, distinct from send_command_to_human
        below."""
        self._state = self._initial_state.copy()

    def send_command_to_human(self, goal_atoms: set) -> float:
        """v0 stub: no real cost model, feasibility check, or general
        goal-directed replanning -- always succeeds at a constant cost.
        Only handles RobotInRoom goal atoms, moving the robot to that
        room's x while leaving everything else in the state untouched
        (buckets stay full, items stay wherever they landed, etc.) --
        this is specifically NOT the same as Problem.reset_environment(),
        which reverts everything. A real implementation would need the
        "plan/search over a fixed set of skills" the design doc's Human
        Cost Estimation section calls for, to actually move whatever the
        goal_atoms describe rather than just the robot."""
        robot_type, = [t for t in self._env.types if t.name == "robot"]
        room_type, = [t for t in self._env.types if t.name == "room"]
        RobotInRoom, = [
            p for p in self._env.predicates if p.name == "RobotInRoom"
        ]
        new_state = self._state.copy()
        for atom in goal_atoms:
            if atom.predicate == RobotInRoom:
                robot, room = atom.objects
                assert robot.type == robot_type and room.type == room_type
                new_state.set(robot, "x", new_state.get(room, "x"))
        self._state = new_state
        return HUMAN_RESET_COST

    def run_task_episode(
            self,
            task: Task,
            policy: Callable[[State], Action],
            horizon: int,
            step_recorder: Optional[Callable[[State], None]] = None) -> bool:
        """Runs policy from the current state until the goal holds or the
        horizon is exceeded. Unlike main.py, this does NOT reset the
        environment first -- it continues from wherever the robot
        currently is, which is the whole point of this demo."""
        for _ in range(horizon):
            if task.goal_holds(self._state):
                return True
            action = policy(self._state)
            self.transition_function(action)
            if step_recorder is not None:
                step_recorder(self._state)
        return task.goal_holds(self._state)


class Method:
    """Wraps the oracle NSRT/SeSamE planner. Mirrors the design doc's
    `Method` class: `get_task_policy` and `reset_environment`."""

    def __init__(self, approach: OracleApproach, timeout: int) -> None:
        self._approach = approach
        self._timeout = timeout

    def get_task_policy(self,
                        task: Task) -> Optional[Callable[[State], Action]]:
        """Plans a policy for task, or None if no plan is found within the
        timeout."""
        try:
            return self._approach.solve(task, self._timeout)
        except (ApproachFailure, ApproachTimeout):
            return None

    def reset_environment(
            self, state: State,
            reset_goal: set) -> Optional[Callable[[State], Action]]:
        """Tries to have the robot navigate itself to a state satisfying
        reset_goal, using only its own skills (no ledge-crossing help).
        Returns a policy if a plan was found, else None. If the goal
        already holds, the planner returns a trivial (empty) plan, and
        Problem.run_task_episode's own goal check short-circuits before
        the policy is ever called."""
        reset_task = Task(state, reset_goal)
        return self.get_task_policy(reset_task)


def _make_step_recorder(frame_recorder: Optional[Callable[[State, str], None]],
                        caption: str) -> Optional[Callable[[State], None]]:
    """Binds a fixed caption to a per-step recorder, so the actual
    execution (not just the narrated before/after keyframes) shows up in
    the video."""
    if frame_recorder is None:
        return None
    return lambda s: frame_recorder(s, caption)


def run(
    problem: Problem,
    method: Method,
    bouts: List[Tuple[str, Task]],
    reset_goal: set,
    horizon: int,
    frame_recorder: Optional[Callable[[State, str], None]] = None
) -> Dict[str, float]:
    """The design doc's run(problem, method) loop, specialized to a fixed
    sequence of practice "bouts" instead of the full RoI-driven skill
    selection (which is explicitly a non-goal for this initial setup)."""
    metrics: Dict[str, float] = {
        "num_complete_environment_resets": 0,
        "num_human_interventions": 0,
        "summed_human_cost": 0.0,
        "num_bouts_solved": 0,
    }
    for bout_name, task in bouts:
        # First, try to have the robot get itself back to the reset state
        # on its own -- exactly the doc's run() pseudocode:
        #   if not Method.reset_environment(Problem.get_initial_state()):
        #       Problem.reset_environment()
        state = problem.get_current_state()
        if frame_recorder is not None:
            frame_recorder(
                state, f"Before '{bout_name}': attempting "
                "self-reset to room 0")
        self_reset_policy = method.reset_environment(state, reset_goal)
        if self_reset_policy is not None:
            reset_task = Task(state, reset_goal)
            step_recorder = _make_step_recorder(
                frame_recorder, f"[{bout_name}] self-reset in progress")
            problem.run_task_episode(reset_task, self_reset_policy, horizon,
                                     step_recorder)
            logging.info(f"[{bout_name}] Self-reset succeeded.")
        else:
            logging.info(f"[{bout_name}] Self-reset failed (robot is "
                         "stuck) -- invoking human.")
            if frame_recorder is not None:
                frame_recorder(
                    state, "Self-reset failed -- robot is "
                    "stuck past the ledge. HUMAN INTERVENTION "
                    "requested.")
            cost = problem.send_command_to_human(reset_goal)
            metrics["num_human_interventions"] += 1
            metrics["summed_human_cost"] += cost
            metrics["num_complete_environment_resets"] += 1
            if frame_recorder is not None:
                frame_recorder(problem.get_current_state(),
                               f"Human reset complete (cost={cost}).")

        # Now attempt the actual bout.
        if frame_recorder is not None:
            frame_recorder(problem.get_current_state(),
                           f"Starting bout '{bout_name}'")
        policy = method.get_task_policy(task)
        if policy is None:
            logging.info(f"[{bout_name}] Could not find a plan.")
            solved = False
        else:
            step_recorder = _make_step_recorder(frame_recorder, bout_name)
            solved = problem.run_task_episode(task, policy, horizon,
                                              step_recorder)
            logging.info(f"[{bout_name}] {'SOLVED' if solved else 'FAILED'}")
        if solved:
            metrics["num_bouts_solved"] += 1
        if frame_recorder is not None:
            frame_recorder(
                problem.get_current_state(), f"End of bout '{bout_name}': "
                f"{'SOLVED' if solved else 'FAILED'}")
    return metrics


def _make_bouts(env: TossingRoomEnv) -> Tuple[List[Tuple[str, Task]], set]:
    """Builds a fixed 2-bout practice sequence: practice throwing recycling
    (forces crossing the ledge), then practice throwing trash (needs the
    robot back at room 0-5, i.e. back across the blocked ledge). Practice
    goals deliberately do NOT include a return-to-room-0 requirement --
    unlike the test tasks in the base environment, resetting between bouts
    is this script's job, not the task's.
    """
    test_tasks = env.get_test_tasks()
    robot_type, = [t for t in env.types if t.name == "robot"]
    room_type, = [t for t in env.types if t.name == "room"]

    def _strip_return_home(task: Task) -> Task:
        goal = {a for a in task.goal if a.predicate.name != "RobotInRoom"}
        return Task(task.init, goal)

    by_type: Dict[str, Task] = {}
    for env_task in test_tasks:
        task = env_task.task
        pred_names = {a.predicate.name for a in task.goal}
        if pred_names == {"RecyclingBucketFull", "RobotInRoom"}:
            by_type["throw_recycling"] = _strip_return_home(task)
        elif pred_names == {"TrashBucketFull", "RobotInRoom"}:
            by_type["throw_trash"] = _strip_return_home(task)
    assert "throw_recycling" in by_type and "throw_trash" in by_type, (
        "Expected both a throw_recycling and a throw_trash task among the "
        "test tasks.")

    initial_state = by_type["throw_recycling"].init
    robot = initial_state.get_objects(robot_type)[0]
    room0 = [
        r for r in initial_state.get_objects(room_type) if r.name == "room0"
    ][0]
    RobotInRoom, = [p for p in env.predicates if p.name == "RobotInRoom"]
    reset_goal = {GroundAtom(RobotInRoom, [robot, room0])}

    bouts = [("practice throw_recycling", by_type["throw_recycling"]),
             ("practice throw_trash", by_type["throw_trash"])]
    return bouts, reset_goal


def main() -> None:
    """Runs the 2-bout practice demo and, if --make_video, records it."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--make_video", action="store_true")
    parser.add_argument("--video_outfile",
                        type=str,
                        default="practice_pipeline_demo.mp4")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=60)
    args = parser.parse_args()

    utils.reset_config({
        "env": "tossing_room",
        "seed": args.seed,
        "num_test_tasks": 4,
        "num_train_tasks": 4,
        "tossing_room_num_rooms": 11,
        "strips_learner": "oracle",
        "sampler_learner": "oracle",
        # Unlike the PR #1 baselines (which used bilevel_plan_without_sim
        # True, matching the paper's Spot-oriented config), this demo needs
        # the throw force to actually be verified against real simulate()
        # during planning refinement -- without_sim trusts a sampled force
        # blindly (no numeric check that it lands within tolerance), so
        # a committed plan can and does fail deterministically at execution
        # time regardless of seed.
        "bilevel_plan_without_sim": False,
        # utils.reset_config() defaults render_state_dpi to a tiny value
        # meant for fast test runs; use a real resolution for the video.
        "render_state_dpi": 120,
    })
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    env = TossingRoomEnv(use_gui=False)
    options = get_gt_options(env.get_name())
    nsrts = get_gt_nsrts(env.get_name(), env.predicates, options)
    approach = OracleApproach(env.predicates,
                              options,
                              env.types,
                              env.action_space, [],
                              nsrts=nsrts)
    method = Method(approach, args.timeout)

    bouts, reset_goal = _make_bouts(env)
    problem = Problem(env, bouts[0][1].init)
    # render_state_plt doesn't actually use the task argument (goal isn't
    # drawn), so any EnvironmentTask with the right init state works for
    # rendering every frame.
    render_task = EnvironmentTask(bouts[0][1].init, bouts[0][1].goal)

    video = []

    def frame_recorder(state: State, caption: str) -> None:
        video.extend(env.render_state(state, render_task, caption=caption))
        logging.info(f"  ({caption})")

    metrics = run(problem, method, bouts, reset_goal, args.horizon,
                  frame_recorder if args.make_video else None)

    print("\n=== Final metrics ===")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    if args.make_video:
        utils.save_video(args.video_outfile, video)
        print(f"\nWrote video to {CFG.video_dir}/{args.video_outfile} "
              f"({len(video)} frames)")


if __name__ == "__main__":
    main()
