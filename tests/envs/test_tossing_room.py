"""Test cases for the Tossing Room environment."""

import numpy as np
import pytest

from predicators import utils
from predicators.envs.tossing_room import TossingRoomEnv
from predicators.ground_truth_models import get_gt_nsrts, get_gt_options
from predicators.settings import CFG


def _make_env(**extra_flags):
    flags = {
        "env": "tossing_room",
        "num_train_tasks": 5,
        "num_test_tasks": 5,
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
        "RecyclingBucketFull", "RecyclingBucketEmpty", "Adjacent",
        "NearTrashBucket", "NearRecyclingBucket"
    }
    assert env.goal_predicates == {
        p
        for p in env.predicates
        if p.name in ("TrashInRoom", "RecyclingInRoom", "TrashBucketEmpty",
                      "RecyclingBucketEmpty")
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
    """Tasks should be well-formed and have the expected feature counts."""
    env = _make_env()
    for env_task in env.get_train_tasks() + env.get_test_tasks():
        task = env_task.task
        for obj in task.init:
            assert len(obj.type.feature_names) == len(task.init[obj])
        assert task.goal
    assert len(env.get_train_tasks()) == 5
    assert len(env.get_test_tasks()) == 5
    env.reset("test", 0)
    with pytest.raises(NotImplementedError):
        env.render(caption="Test")


def test_tossing_room_throw_trash_rollout():
    """End-to-end NSRT rollout: walk to the pile, pick up trash, walk to the
    throw spot, calibrate force via repeated sampling, throw it into the
    trash bucket, then press the button to empty it."""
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

    task = env.get_train_tasks()[0].task
    state = task.init.copy()
    rng = np.random.default_rng(123)

    robot, = state.get_objects(robot_type)
    trash, = state.get_objects(trash_type)
    button, = state.get_objects(button_type)
    trash_bucket, = state.get_objects(trash_bucket_type)
    rooms = sorted(state.get_objects(room_type),
                   key=lambda o: int(o.name[len("room"):]))

    def run(ground_nsrt, state, num_tries=1):
        for _ in range(num_tries):
            assert all(a.holds(state) for a in ground_nsrt.preconditions)
            option = ground_nsrt.sample_option(state, set(), rng)
            assert option.initiable(state)
            action = option.policy(state)
            state = env.simulate(state, action)
            assert option.terminal(state)
            if all(a.holds(state) for a in ground_nsrt.add_effects):
                break
        return state

    # Robot starts in room 0, same as the trash pile.
    state = run(PickupTrash.ground([robot, rooms[0], trash]), state)
    assert state.get(trash, "held") == 1.0

    # Throwing has a short range (tossing_room_throw_force_scale), so the
    # robot must walk closer to the bucket before it's within range.
    for cur, nxt in zip(rooms[0:4], rooms[1:5]):
        state = run(MoveRobot.ground([robot, cur, nxt]), state)

    # Throw the trash: repeatedly re-sample the force until it lands.
    bucket_room = rooms[CFG.tossing_room_trash_bucket_room]
    ground_throw = ThrowTrash.ground(
        [robot, rooms[4], trash, trash_bucket, bucket_room])
    state = run(ground_throw, state, num_tries=200)
    assert state.get(trash, "held") == 0.0
    assert state.get(trash_bucket, "full") == 1.0

    # Walk back to the button (room 3, robot is currently in room 4) and
    # press it to empty the bucket.
    state = run(MoveRobot.ground([robot, rooms[4], rooms[3]]), state)
    recycling_bucket_type, = [
        t for t in env.types if t.name == "recycling_bucket"
    ]
    recycling_bucket, = state.get_objects(recycling_bucket_type)
    state = run(
        Press.ground(
            [robot, rooms[3], button, trash_bucket, recycling_bucket]),
        state)
    assert state.get(trash_bucket, "full") == 0.0


def test_tossing_room_ledge_blocks_planning():
    """MoveRobot's precondition requires Adjacent(current, target), which is
    false for room8 -> room7, so no plan can cross the ledge backward."""
    env = _make_env()
    room_type, = [t for t in env.types if t.name == "room"]
    task = env.get_train_tasks()[0].task
    rooms = sorted(task.init.get_objects(room_type),
                   key=lambda o: int(o.name[len("room"):]))
    Adjacent, = [p for p in env.predicates if p.name == "Adjacent"]
    assert not Adjacent.holds(task.init, [rooms[8], rooms[7]])
