"""Test cases for the Tossing Room environment."""

import matplotlib.pyplot as plt
import numpy as np

from predicators import utils
from predicators.envs.tossing_room import TossingRoomEnv
from predicators.ground_truth_models import get_gt_nsrts, get_gt_options
from predicators.settings import CFG
from predicators.structs import Action


def _make_env(**extra_flags):
    flags = {
        "env": "tossing_room",
        "num_train_tasks": 4,
        "num_test_tasks": 4,
        "tossing_room_num_rooms": 11,
    }
    flags.update(extra_flags)
    utils.reset_config(flags)
    return TossingRoomEnv()


def test_tossing_room_structure():
    """Tests env construction: types, predicates, action space, NSRTs."""
    env = _make_env()
    assert env.get_name() == "tossing_room"
    assert env.action_space.shape == (6, )

    assert len(env.types) == 7
    type_names = {t.name for t in env.types}
    assert type_names == {
        "robot", "room", "trash", "recycling", "button", "trash_bucket",
        "recycling_bucket"
    }

    pred_names = {p.name for p in env.predicates}
    assert pred_names == {
        "RobotInRoom", "TrashInRoom", "RecyclingInRoom", "ButtonInRoom",
        "TrashBucketInRoom", "RecyclingBucketInRoom", "HoldingTrash",
        "HoldingRecycling", "TrashBucketFull", "TrashBucketEmpty",
        "RecyclingBucketFull", "RecyclingBucketEmpty", "Adjacent"
    }
    assert env.goal_predicates == {
        p
        for p in env.predicates
        if p.name in ("RobotInRoom", "TrashBucketFull", "RecyclingBucketFull",
                      "TrashBucketEmpty", "RecyclingBucketEmpty")
    }

    options = get_gt_options(env.get_name())
    nsrts = get_gt_nsrts(env.get_name(), env.predicates, options)
    option_names = {o.name for o in options}
    nsrt_names = {n.name for n in nsrts}
    assert option_names == nsrt_names
    assert nsrt_names == {
        "MoveRobot", "PickupTrash", "PickupRecycling", "ThrowTrash",
        "ThrowRecycling", "Press"
    }


def test_tossing_room_one_way_ledge():
    """The ledge between room 7 and room 8 is one-way: 7->8 ok, 8->7
    blocked."""
    env = _make_env()
    Adjacent, = [p for p in env.predicates if p.name == "Adjacent"]
    room_type, = [t for t in env.types if t.name == "room"]
    task = env.get_train_tasks()[0].task
    rooms = sorted(task.init.get_objects(room_type),
                   key=lambda o: int(o.name[len("room"):]))
    assert Adjacent.holds(task.init, [rooms[7], rooms[8]])
    assert not Adjacent.holds(task.init, [rooms[8], rooms[7]])
    # Sanity check a normal (non-ledge) pair is symmetric.
    assert Adjacent.holds(task.init, [rooms[2], rooms[3]])
    assert Adjacent.holds(task.init, [rooms[3], rooms[2]])


def test_tossing_room_tasks():
    """Tasks should be well-formed: one of each task type, every goal
    requiring a return to room 0."""
    env = _make_env()
    RobotInRoom, = [p for p in env.predicates if p.name == "RobotInRoom"]
    for env_task in env.get_train_tasks() + env.get_test_tasks():
        task = env_task.task
        for obj in task.init:
            assert len(obj.type.feature_names) == len(task.init[obj])
        assert any(a.predicate == RobotInRoom for a in task.goal)
    # One of each task type, deterministic.
    goal_preds_per_task = [
        tuple(sorted(a.predicate.name for a in t.task.goal))
        for t in env.get_test_tasks()
    ]
    assert goal_preds_per_task == [
        ("RobotInRoom", "TrashBucketFull"),
        ("RecyclingBucketFull", "RobotInRoom"),
        ("RobotInRoom", "TrashBucketEmpty"),
        ("RecyclingBucketEmpty", "RobotInRoom"),
    ]


def test_tossing_room_throw_trash_rollout():
    """End-to-end NSRT rollout: pick up trash in room 0, walk to the trash
    bucket's room, throw with retries (a miss drops the trash on the floor,
    requiring a re-pickup), then walk back to room 0."""
    env = _make_env()
    options = get_gt_options(env.get_name())
    nsrts = get_gt_nsrts(env.get_name(), env.predicates, options)
    nsrt_by_name = {n.name: n for n in nsrts}
    MoveRobot = nsrt_by_name["MoveRobot"]
    PickupTrash = nsrt_by_name["PickupTrash"]
    ThrowTrash = nsrt_by_name["ThrowTrash"]
    Press = nsrt_by_name["Press"]

    robot_type, = [t for t in env.types if t.name == "robot"]
    room_type, = [t for t in env.types if t.name == "room"]
    trash_type, = [t for t in env.types if t.name == "trash"]
    button_type, = [t for t in env.types if t.name == "button"]
    trash_bucket_type, = [t for t in env.types if t.name == "trash_bucket"]
    recycling_bucket_type, = [
        t for t in env.types if t.name == "recycling_bucket"
    ]

    task = env.get_train_tasks()[0].task
    state = task.init.copy()
    rng = np.random.default_rng(123)

    robot, = state.get_objects(robot_type)
    trash, = state.get_objects(trash_type)
    button, = state.get_objects(button_type)
    trash_bucket, = state.get_objects(trash_bucket_type)
    recycling_bucket, = state.get_objects(recycling_bucket_type)
    rooms = sorted(state.get_objects(room_type),
                   key=lambda o: int(o.name[len("room"):]))
    bucket_room_idx = CFG.tossing_room_trash_bucket_room
    bucket_room = rooms[bucket_room_idx]

    def run(ground_nsrt, state):
        assert all(a.holds(state) for a in ground_nsrt.preconditions)
        option = ground_nsrt.sample_option(state, set(), rng)
        assert option.initiable(state)
        action = option.policy(state)
        state = env.simulate(state, action)
        assert option.terminal(state)
        return state

    # Pick up the trash in room 0.
    state = run(PickupTrash.ground([robot, rooms[0], trash]), state)
    assert state.get(trash, "held") == 1.0

    # Walk to the trash bucket's room. Throwing is within-room only, so
    # the robot must be in the same room as the bucket.
    for cur, nxt in zip(rooms[0:bucket_room_idx],
                        rooms[1:bucket_room_idx + 1]):
        state = run(MoveRobot.ground([robot, cur, nxt]), state)

    # Throw until it lands. A miss drops the trash on the floor of this
    # room (it is no longer held), so each retry requires a re-pickup.
    for _ in range(200):
        state = run(ThrowTrash.ground([robot, bucket_room, trash,
                                       trash_bucket]), state)
        if state.get(trash_bucket, "full") == 1.0:
            break
        # Miss: trash dropped on the floor of this room; pick it back up.
        assert state.get(trash, "held") == 0.0
        assert abs(state.get(trash, "x") - (bucket_room_idx + 0.5)) < 1e-3
        state = run(PickupTrash.ground([robot, bucket_room, trash]), state)
    assert state.get(trash_bucket, "full") == 1.0
    # Trash in the bucket cannot be picked back up.
    assert state.get(trash, "x") < 0

    # Walk back to the button (room 3) and press it to empty the bucket.
    for cur, nxt in zip(rooms[bucket_room_idx:3:-1],
                        rooms[bucket_room_idx - 1:2:-1]):
        state = run(MoveRobot.ground([robot, cur, nxt]), state)
    state = run(
        Press.ground(
            [robot, rooms[3], button, trash_bucket, recycling_bucket]),
        state)
    assert state.get(trash_bucket, "full") == 0.0


def test_tossing_room_throw_wrong_room_noop():
    """Throwing from a room that does not contain the bucket does
    nothing (the item stays in hand)."""
    env = _make_env()
    options = get_gt_options(env.get_name())
    robot_type, = [t for t in env.types if t.name == "robot"]
    trash_type, = [t for t in env.types if t.name == "trash"]
    trash_bucket_type, = [t for t in env.types if t.name == "trash_bucket"]

    task = env.get_train_tasks()[0].task
    state = task.init.copy()
    robot, = state.get_objects(robot_type)
    trash, = state.get_objects(trash_type)
    trash_bucket, = state.get_objects(trash_bucket_type)

    # Directly hold the trash, keep the robot in room 0 (bucket is in
    # room 5), and try to throw with the correct force: nothing happens.
    state.set(trash, "held", 1.0)
    state.set(trash, "x", -1.0)
    target = state.get(trash_bucket, "throw_target")
    action_arr = np.zeros(6, dtype=np.float32)
    action_arr[3] = target
    next_state = env.simulate(state, Action(action_arr))
    assert next_state.get(trash, "held") == 1.0
    assert next_state.get(trash_bucket, "full") == 0.0


def test_tossing_room_render():
    """The renderer produces figures for floor/held/in-bucket item states."""
    env = _make_env()
    robot_type, = [t for t in env.types if t.name == "robot"]
    trash_type, = [t for t in env.types if t.name == "trash"]

    env_task = env.get_test_tasks()[0]
    state = env_task.task.init.copy()
    # Floor state.
    imgs = env.render_state(state, env_task, caption="floor")
    assert isinstance(imgs, list)
    # Held state.
    trash, = state.get_objects(trash_type)
    state.set(trash, "held", 1.0)
    state.set(trash, "x", -1.0)
    imgs = env.render_state(state, env_task, caption="held")
    assert isinstance(imgs, list)
    # In-bucket state.
    state.set(trash, "held", 0.0)
    state.set(trash, "x", -2.0)
    imgs = env.render_state(state, env_task, caption="in bucket")
    assert isinstance(imgs, list)
    plt.close("all")
