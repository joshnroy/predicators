"""Tossing Room environment.

A robot lives in a line of `n` rooms (room 0 to room n-1). Room 0 has a
(single, for simplicity) piece of trash and a single piece of recycling.
There is an "empty" button (which empties both buckets) and a trash bucket
and a recycling bucket further down the line. Between room 7 and room 8
there is a one-way ledge: the robot can go from room 7 to room 8, but not
back, without help that this environment does not yet model.

This is a simplified instantiation of the "Environment: Tossing Room" design
doc: rather than "limitless piles" of trash/recycling, there is exactly one
of each, mirroring how grid_row.py has exactly one light. The robot can hold
both a piece of trash and a piece of recycling at once (no shared "hand"
resource). A throw lands `force * tossing_room_throw_force_scale` rooms away
from wherever the robot currently is; a throw that misses its bucket leaves
the item in hand (rather than dropping it on the floor somewhere) so the
sampler can recalibrate and retry, mirroring how grid_row's light level can
be repeatedly nudged until it lands within tolerance.

Every task also requires the robot to end up back in room 0. This is what
makes the one-way ledge load-bearing: the recycling bucket (room 10) is only
in throwing range from room 8+, so any task that needs recycling thrown away
also forces a return trip back across the blocked ledge -- making every such
task genuinely unsolvable by a baseline that can't reverse it. Tasks that
never need to go past the ledge (throwing trash away, or pressing the
button, both of which happen before room 7) remain solvable.
"""

from typing import Dict, List, Optional, Sequence, Set

import matplotlib
import numpy as np
from gym.spaces import Box

from predicators import utils
from predicators.envs import BaseEnv
from predicators.settings import CFG
from predicators.structs import Action, EnvironmentTask, GroundAtom, Object, \
    Predicate, State, Type

# Sentinel x-value used for an item while it is held (guaranteed to not
# coincide with any room's x, since room x values are always >= 0.5).
_HELD_X = -1.0


class TossingRoomEnv(BaseEnv):
    """The Tossing Room environment (see module docstring)."""

    def __init__(self, use_gui: bool = True) -> None:
        super().__init__(use_gui)

        # Types
        self._robot_type = Type("robot", ["x"])
        self._room_type = Type("room", ["x"])
        self._trash_type = Type("trash", ["x", "held"])
        self._recycling_type = Type("recycling", ["x", "held"])
        self._button_type = Type("button", ["x"])
        self._trash_bucket_type = Type("trash_bucket", ["x", "full"])
        self._recycling_bucket_type = Type("recycling_bucket",
                                           ["x", "full"])

        # Predicates
        self._RobotInRoom = Predicate("RobotInRoom",
                                      [self._robot_type, self._room_type],
                                      self._In_holds)
        self._TrashInRoom = Predicate("TrashInRoom",
                                      [self._trash_type, self._room_type],
                                      self._In_holds)
        self._RecyclingInRoom = Predicate(
            "RecyclingInRoom", [self._recycling_type, self._room_type],
            self._In_holds)
        self._ButtonInRoom = Predicate("ButtonInRoom",
                                       [self._button_type, self._room_type],
                                       self._In_holds)
        self._TrashBucketInRoom = Predicate(
            "TrashBucketInRoom",
            [self._trash_bucket_type, self._room_type], self._In_holds)
        self._RecyclingBucketInRoom = Predicate(
            "RecyclingBucketInRoom",
            [self._recycling_bucket_type, self._room_type], self._In_holds)
        self._HoldingTrash = Predicate("HoldingTrash",
                                       [self._robot_type, self._trash_type],
                                       self._HoldingTrash_holds)
        self._HoldingRecycling = Predicate(
            "HoldingRecycling", [self._robot_type, self._recycling_type],
            self._HoldingRecycling_holds)
        self._TrashBucketFull = Predicate("TrashBucketFull",
                                          [self._trash_bucket_type],
                                          self._TrashBucketFull_holds)
        self._TrashBucketEmpty = Predicate("TrashBucketEmpty",
                                           [self._trash_bucket_type],
                                           self._TrashBucketEmpty_holds)
        self._RecyclingBucketFull = Predicate(
            "RecyclingBucketFull", [self._recycling_bucket_type],
            self._RecyclingBucketFull_holds)
        self._RecyclingBucketEmpty = Predicate(
            "RecyclingBucketEmpty", [self._recycling_bucket_type],
            self._RecyclingBucketEmpty_holds)
        self._Adjacent = Predicate("Adjacent",
                                   [self._room_type, self._room_type],
                                   self._Adjacent_holds)

        # Static objects.
        self._robot = Object("robby", self._robot_type)
        self._trash = Object("trash0", self._trash_type)
        self._recycling = Object("recycling0", self._recycling_type)
        self._button = Object("empty_button", self._button_type)
        self._trash_bucket = Object("trash_bucket", self._trash_bucket_type)
        self._recycling_bucket = Object("recycling_bucket",
                                        self._recycling_bucket_type)
        self._rooms = [
            Object(f"room{i}", self._room_type)
            for i in range(CFG.tossing_room_num_rooms)
        ]

        # Asymmetric adjacency: every room is normally connected to its two
        # neighbors, except that the ledge room cannot be exited backward
        # (toward ledge_room - 1).
        ledge = CFG.tossing_room_ledge_room
        n = len(self._rooms)
        self._room_to_next_rooms: Dict[Object, Set[Object]] = {}
        for i in range(n):
            neighbors: Set[Object] = set()
            if i > 0:
                neighbors.add(self._rooms[i - 1])
            if i < n - 1:
                neighbors.add(self._rooms[i + 1])
            if i == ledge:
                neighbors.discard(self._rooms[ledge - 1])
            self._room_to_next_rooms[self._rooms[i]] = neighbors

        # Precompute, per bucket, the set of rooms from which some force in
        # [0, 1] can actually reach that bucket (see module docstring: the
        # throw range is deliberately short). This is exposed as a static
        # predicate (NearTrashBucket / NearRecyclingBucket) so that the
        # planner can prune out-of-range throws symbolically, rather than
        # discovering infeasibility only via exhausted sampling retries.
        scale = CFG.tossing_room_throw_force_scale
        self._near_trash_bucket_rooms = self._compute_near_bucket_rooms(
            CFG.tossing_room_trash_bucket_room, scale)
        self._near_recycling_bucket_rooms = self._compute_near_bucket_rooms(
            CFG.tossing_room_recycling_bucket_room, scale)

        self._NearTrashBucket = Predicate("NearTrashBucket",
                                          [self._room_type],
                                          self._NearTrashBucket_holds)
        self._NearRecyclingBucket = Predicate(
            "NearRecyclingBucket", [self._room_type],
            self._NearRecyclingBucket_holds)

    def _compute_near_bucket_rooms(self, bucket_room_idx: int,
                                   scale: float) -> Set[Object]:
        near_rooms = set()
        for i, room in enumerate(self._rooms):
            # A force f in [0, 1] reaches room i + round(f * scale). This
            # room is "near" the bucket iff some such f rounds to
            # bucket_room_idx, i.e. [i, i + scale] overlaps
            # (bucket_room_idx - 0.5, bucket_room_idx + 0.5).
            if i <= bucket_room_idx + 0.5 and i + scale >= \
                    bucket_room_idx - 0.5:
                near_rooms.add(room)
        return near_rooms

    @classmethod
    def get_name(cls) -> str:
        return "tossing_room"

    @property
    def predicates(self) -> Set[Predicate]:
        return {
            self._RobotInRoom, self._TrashInRoom, self._RecyclingInRoom,
            self._ButtonInRoom, self._TrashBucketInRoom,
            self._RecyclingBucketInRoom, self._HoldingTrash,
            self._HoldingRecycling, self._TrashBucketFull,
            self._TrashBucketEmpty, self._RecyclingBucketFull,
            self._RecyclingBucketEmpty, self._Adjacent,
            self._NearTrashBucket, self._NearRecyclingBucket
        }

    @property
    def goal_predicates(self) -> Set[Predicate]:
        return {
            self._TrashInRoom, self._RecyclingInRoom, self._TrashBucketEmpty,
            self._RecyclingBucketEmpty
        }

    @property
    def types(self) -> Set[Type]:
        return {
            self._robot_type, self._room_type, self._trash_type,
            self._recycling_type, self._button_type,
            self._trash_bucket_type, self._recycling_bucket_type
        }

    @property
    def action_space(self) -> Box:
        # [dx, d_pickup_trash, d_pickup_recycling, throw_trash_force,
        #  throw_recycling_force, d_press]
        return Box(-np.inf, np.inf, (6, ))

    def simulate(self, state: State, action: Action) -> State:
        assert self.action_space.contains(action.arr)
        next_state = state.copy()
        (dx, d_pickup_trash, d_pickup_recycling, throw_trash_force,
         throw_recycling_force, d_press) = action.arr

        robot_x = state.get(self._robot, "x")
        num_rooms = len(self._rooms)
        current_room_idx = int(round(robot_x - 0.5))

        # Pick up trash.
        if d_pickup_trash != 0.0:
            if state.get(self._trash, "held") == 0.0 and abs(
                    state.get(self._trash, "x") - robot_x) < 1e-3:
                next_state.set(self._trash, "held", 1.0)
                next_state.set(self._trash, "x", _HELD_X)

        # Pick up recycling.
        if d_pickup_recycling != 0.0:
            if state.get(self._recycling, "held") == 0.0 and abs(
                    state.get(self._recycling, "x") - robot_x) < 1e-3:
                next_state.set(self._recycling, "held", 1.0)
                next_state.set(self._recycling, "x", _HELD_X)

        # Throw trash. A miss leaves the item in hand so the agent can
        # recalibrate and retry, rather than having to re-fetch a dropped
        # item; only a throw that actually reaches the bucket releases it.
        if throw_trash_force != 0.0 and state.get(self._trash,
                                                   "held") == 1.0:
            target_idx = int(
                round(current_room_idx +
                     throw_trash_force * CFG.tossing_room_throw_force_scale))
            target_idx = int(np.clip(target_idx, 0, num_rooms - 1))
            if target_idx == CFG.tossing_room_trash_bucket_room:
                next_state.set(self._trash, "held", 0.0)
                next_state.set(self._trash, "x", target_idx + 0.5)
                next_state.set(self._trash_bucket, "full", 1.0)

        # Throw recycling. Same miss behavior as trash.
        if throw_recycling_force != 0.0 and state.get(self._recycling,
                                                       "held") == 1.0:
            target_idx = int(
                round(current_room_idx + throw_recycling_force *
                     CFG.tossing_room_throw_force_scale))
            target_idx = int(np.clip(target_idx, 0, num_rooms - 1))
            if target_idx == CFG.tossing_room_recycling_bucket_room:
                next_state.set(self._recycling, "held", 0.0)
                next_state.set(self._recycling, "x", target_idx + 0.5)
                next_state.set(self._recycling_bucket, "full", 1.0)

        # Press the empty button (empties both buckets at once).
        if d_press != 0.0 and abs(
                state.get(self._button, "x") - robot_x) < 1e-3:
            next_state.set(self._trash_bucket, "full", 0.0)
            next_state.set(self._recycling_bucket, "full", 0.0)

        # Move the robot.
        new_x = np.clip(robot_x + dx, 0.0, num_rooms)
        next_state.set(self._robot, "x", new_x)

        return next_state

    def _generate_train_tasks(self) -> List[EnvironmentTask]:
        return self._get_tasks(num=CFG.num_train_tasks, rng=self._train_rng)

    def _generate_test_tasks(self) -> List[EnvironmentTask]:
        return self._get_tasks(num=CFG.num_test_tasks, rng=self._test_rng)

    _TASK_TYPES = ["throw_trash", "throw_recycling", "empty_trash",
                  "empty_recycling"]

    def _get_tasks(self, num: int,
                   rng: np.random.Generator) -> List[EnvironmentTask]:
        del rng  # no within-template variation yet, so nothing to randomize
        tasks: List[EnvironmentTask] = []
        while len(tasks) < num:
            # Cycle deterministically through one of each task type, rather
            # than sampling randomly, so a small task set can't end up
            # skewed toward one type by chance.
            task_type = self._TASK_TYPES[len(tasks) % len(self._TASK_TYPES)]
            trash_bucket_full = 1.0 if task_type == "empty_trash" else 0.0
            recycling_bucket_full = 1.0 if task_type == "empty_recycling" \
                else 0.0
            state_dict = {
                self._robot: {
                    "x": 0.5
                },
                self._trash: {
                    "x": 0.5,
                    "held": 0.0
                },
                self._recycling: {
                    "x": 0.5,
                    "held": 0.0
                },
                self._button: {
                    "x": CFG.tossing_room_button_room + 0.5
                },
                self._trash_bucket: {
                    "x": CFG.tossing_room_trash_bucket_room + 0.5,
                    "full": trash_bucket_full
                },
                self._recycling_bucket: {
                    "x": CFG.tossing_room_recycling_bucket_room + 0.5,
                    "full": recycling_bucket_full
                },
            }
            for i, room in enumerate(self._rooms):
                state_dict[room] = {"x": i + 0.5}
            state = utils.create_state_from_dict(state_dict)

            trash_bucket_room = self._rooms[CFG.tossing_room_trash_bucket_room]
            recycling_bucket_room = self._rooms[
                CFG.tossing_room_recycling_bucket_room]
            if task_type == "throw_trash":
                goal = {GroundAtom(self._TrashInRoom,
                                   [self._trash, trash_bucket_room])}
            elif task_type == "throw_recycling":
                goal = {
                    GroundAtom(self._RecyclingInRoom,
                              [self._recycling, recycling_bucket_room])
                }
            elif task_type == "empty_trash":
                goal = {GroundAtom(self._TrashBucketEmpty,
                                   [self._trash_bucket])}
            else:
                assert task_type == "empty_recycling"
                goal = {
                    GroundAtom(self._RecyclingBucketEmpty,
                              [self._recycling_bucket])
                }
            # Every task also requires returning the robot to room 0
            # (its starting room) at the end. This is what makes the
            # one-way ledge actually load-bearing: any task whose goal
            # requires going to room 8+ (i.e. throw_recycling here, since
            # the recycling bucket at room 10 is only reachable by
            # throwing from room 8+) now also requires crossing back over
            # the ledge afterward, which is blocked. Tasks that never need
            # to go past the ledge (throw_trash, empty_trash,
            # empty_recycling -- the button and trash bucket are both
            # before the ledge) remain solvable.
            goal = goal | {GroundAtom(self._RobotInRoom,
                                      [self._robot, self._rooms[0]])}
            tasks.append(EnvironmentTask(state, goal))
        return tasks

    def render_state_plt(
            self,
            state: State,
            task: EnvironmentTask,
            action: Optional[Action] = None,
            caption: Optional[str] = None) -> matplotlib.figure.Figure:
        raise NotImplementedError

    def _In_holds(self, state: State, objects: Sequence[Object]) -> bool:
        obj1, obj2 = objects
        x1 = state.get(obj1, "x")
        x2 = state.get(obj2, "x")
        return abs(x1 - x2) < 1e-3

    def _HoldingTrash_holds(self, state: State,
                            objects: Sequence[Object]) -> bool:
        _, trash = objects
        return state.get(trash, "held") == 1.0

    def _HoldingRecycling_holds(self, state: State,
                                objects: Sequence[Object]) -> bool:
        _, recycling = objects
        return state.get(recycling, "held") == 1.0

    def _TrashBucketFull_holds(self, state: State,
                               objects: Sequence[Object]) -> bool:
        bucket, = objects
        return state.get(bucket, "full") == 1.0

    def _TrashBucketEmpty_holds(self, state: State,
                                objects: Sequence[Object]) -> bool:
        return not self._TrashBucketFull_holds(state, objects)

    def _RecyclingBucketFull_holds(self, state: State,
                                   objects: Sequence[Object]) -> bool:
        bucket, = objects
        return state.get(bucket, "full") == 1.0

    def _RecyclingBucketEmpty_holds(self, state: State,
                                    objects: Sequence[Object]) -> bool:
        return not self._RecyclingBucketFull_holds(state, objects)

    def _Adjacent_holds(self, state: State,
                        objects: Sequence[Object]) -> bool:
        del state  # not used
        obj1, obj2 = objects
        return obj2 in self._room_to_next_rooms[obj1]

    def _NearTrashBucket_holds(self, state: State,
                               objects: Sequence[Object]) -> bool:
        del state  # not used
        room, = objects
        return room in self._near_trash_bucket_rooms

    def _NearRecyclingBucket_holds(self, state: State,
                                   objects: Sequence[Object]) -> bool:
        del state  # not used
        room, = objects
        return room in self._near_recycling_bucket_rooms
