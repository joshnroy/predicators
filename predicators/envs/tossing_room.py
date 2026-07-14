"""Tossing Room environment.

A robot lives in a line of `n` rooms (room 0 to room n-1), connected by
doors that the robot passes through seamlessly via MoveRobot. Room 0 has a
(single, for simplicity) piece of trash and a single piece of recycling.
There is an "empty" button (which empties both buckets) and a trash bucket
and a recycling bucket further down the line. Between room 7 and room 8
there is a one-way ledge: the robot can go from room 7 to room 8, but not
back, without help that this environment does not yet model.

Throwing is a *within-room* action: the robot must be in the same room as
the bucket it's aiming at, and the throw force (in [0, 1]) must match the
bucket's within-room distance (its "throw_target" feature, randomized per
task) to within a tolerance -- directly mirroring how grid_row's light
level must be calibrated to its target. This is the continuous skill that
active sampler learning practices. A throw that misses drops the item on
the floor of the room, where the robot must pick it back up before trying
again; a throw that hits lands the item in the bucket (making the bucket
full), from which it cannot be retrieved.

Every task also requires the robot to end up back in room 0. This is what
makes the one-way ledge load-bearing: filling the recycling bucket requires
walking all the way to its room (room 10, past the ledge), so any task that
needs recycling thrown away also forces a return trip back across the
blocked ledge -- making every such task genuinely unsolvable by a baseline
that can't reverse it. Tasks that never need to go past the ledge (throwing
trash away in room 5, or pressing the button in room 3) remain solvable.
"""

from typing import Dict, List, Optional, Sequence, Set

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from gym.spaces import Box

from predicators import utils
from predicators.envs import BaseEnv
from predicators.settings import CFG
from predicators.structs import Action, EnvironmentTask, GroundAtom, Object, \
    Predicate, State, Type

# Sentinel x-values for an item that is held or in a bucket (guaranteed to
# not coincide with any room's x, since room x values are always >= 0.5).
_HELD_X = -1.0
_IN_BUCKET_X = -2.0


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
        self._trash_bucket_type = Type("trash_bucket",
                                       ["x", "full", "throw_target"])
        self._recycling_bucket_type = Type("recycling_bucket",
                                           ["x", "full", "throw_target"])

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
                                          self._BucketFull_holds)
        self._TrashBucketEmpty = Predicate("TrashBucketEmpty",
                                           [self._trash_bucket_type],
                                           self._BucketEmpty_holds)
        self._RecyclingBucketFull = Predicate(
            "RecyclingBucketFull", [self._recycling_bucket_type],
            self._BucketFull_holds)
        self._RecyclingBucketEmpty = Predicate(
            "RecyclingBucketEmpty", [self._recycling_bucket_type],
            self._BucketEmpty_holds)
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
            self._RecyclingBucketEmpty, self._Adjacent
        }

    @property
    def goal_predicates(self) -> Set[Predicate]:
        return {
            self._RobotInRoom, self._TrashBucketFull,
            self._RecyclingBucketFull, self._TrashBucketEmpty,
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
        tol = CFG.tossing_room_throw_tolerance

        # Pick up trash (must be on the floor of the robot's room).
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

        # Throw trash. Within-room only: the robot must be in the same room
        # as the trash bucket. The force must match the bucket's
        # within-room distance ("throw_target") to within tolerance. A hit
        # lands the trash in the bucket (unretrievable, bucket becomes
        # full); a miss drops the trash on the floor of the room, where it
        # can be picked back up.
        if throw_trash_force != 0.0 and state.get(self._trash,
                                                   "held") == 1.0:
            bucket_x = state.get(self._trash_bucket, "x")
            if abs(bucket_x - robot_x) < 1e-3:
                next_state.set(self._trash, "held", 0.0)
                target = state.get(self._trash_bucket, "throw_target")
                if abs(throw_trash_force - target) < tol:
                    next_state.set(self._trash, "x", _IN_BUCKET_X)
                    next_state.set(self._trash_bucket, "full", 1.0)
                else:
                    next_state.set(self._trash, "x", robot_x)

        # Throw recycling. Same within-room semantics as trash.
        if throw_recycling_force != 0.0 and state.get(self._recycling,
                                                       "held") == 1.0:
            bucket_x = state.get(self._recycling_bucket, "x")
            if abs(bucket_x - robot_x) < 1e-3:
                next_state.set(self._recycling, "held", 0.0)
                target = state.get(self._recycling_bucket, "throw_target")
                if abs(throw_recycling_force - target) < tol:
                    next_state.set(self._recycling, "x", _IN_BUCKET_X)
                    next_state.set(self._recycling_bucket, "full", 1.0)
                else:
                    next_state.set(self._recycling, "x", robot_x)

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
                # The within-room throw distances are the only per-task
                # continuous variation; this is what the samplers must
                # learn to calibrate to. Kept away from 0 so that a force
                # of exactly 0 (the "no throw" sentinel) is never correct.
                self._trash_bucket: {
                    "x": CFG.tossing_room_trash_bucket_room + 0.5,
                    "full": trash_bucket_full,
                    "throw_target": rng.uniform(0.2, 0.9),
                },
                self._recycling_bucket: {
                    "x": CFG.tossing_room_recycling_bucket_room + 0.5,
                    "full": recycling_bucket_full,
                    "throw_target": rng.uniform(0.2, 0.9),
                },
            }
            for i, room in enumerate(self._rooms):
                state_dict[room] = {"x": i + 0.5}
            state = utils.create_state_from_dict(state_dict)

            if task_type == "throw_trash":
                goal = {GroundAtom(self._TrashBucketFull,
                                   [self._trash_bucket])}
            elif task_type == "throw_recycling":
                goal = {
                    GroundAtom(self._RecyclingBucketFull,
                              [self._recycling_bucket])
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
            # Every task also requires returning the robot to room 0 (its
            # starting room). This makes the one-way ledge load-bearing:
            # filling the recycling bucket requires walking to room 10
            # (past the ledge), so throw_recycling also requires crossing
            # back over the blocked ledge afterward and is unsolvable.
            # Tasks that stay before the ledge (throw_trash at room 5,
            # button presses at room 3) remain solvable.
            goal = goal | {GroundAtom(self._RobotInRoom,
                                      [self._robot, self._rooms[0]])}
            tasks.append(EnvironmentTask(state, goal))
        return tasks

    # Properties for rendering.
    room_height = 1.6
    robot_radius = 0.16
    item_size = 0.14
    bucket_width = 0.32
    bucket_height = 0.4
    button_radius = 0.11

    def render_state_plt(
            self,
            state: State,
            task: EnvironmentTask,
            action: Optional[Action] = None,
            caption: Optional[str] = None) -> matplotlib.figure.Figure:
        num_rooms = len(self._rooms)
        fig, ax = plt.subplots(1, 1, figsize=(max(10, num_rooms * 1.1), 3.2))
        ax.set_xlim(-0.2, num_rooms + 0.2)
        ax.set_ylim(-0.55, self.room_height + 0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

        trash_bucket_room = CFG.tossing_room_trash_bucket_room
        recycling_bucket_room = CFG.tossing_room_recycling_bucket_room
        button_room = CFG.tossing_room_button_room
        ledge_x = CFG.tossing_room_ledge_room

        # Rooms, each with its own number label. Room 0 ("Start"), the
        # button's room, and the ledge's rooms get a light highlight so
        # they're identifiable at a glance, matching the buckets they
        # contain.
        for i in range(num_rooms):
            facecolor = "white"
            if i == 0:
                facecolor = "#dceaf7"
            elif i == button_room:
                facecolor = "#fde3d0"
            elif i == trash_bucket_room:
                facecolor = "#f3e6da"
            elif i == recycling_bucket_room:
                facecolor = "#e1f0e6"
            rect = plt.Rectangle((i, 0),
                                 1.0,
                                 self.room_height,
                                 edgecolor="black",
                                 facecolor=facecolor,
                                 zorder=1)
            ax.add_patch(rect)
            ax.text(i + 0.5,
                    self.room_height - 0.18,
                    f"Room {i}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold")
            # Doors between adjacent rooms (thin bracket marks), except
            # right at the one-way ledge, which gets its own marker below.
            if 0 < i < num_rooms and i != ledge_x:
                ax.plot([i, i], [0.1, self.room_height - 0.4],
                        color="dimgray",
                        linewidth=1.5,
                        zorder=2)
        ax.text(0.5,
                self.room_height + 0.22,
                "Start",
                ha="center",
                va="center",
                fontsize=9,
                color="#1f6fb2",
                fontweight="bold")

        # One-way ledge: a red bar plus an arrow showing the only allowed
        # direction of travel and an X marking the blocked direction.
        ax.plot([ledge_x, ledge_x], [0.1, self.room_height - 0.4],
                color="firebrick",
                linewidth=4,
                zorder=3)
        ax.annotate("",
                    xy=(ledge_x + 0.35, self.room_height * 0.55),
                    xytext=(ledge_x - 0.35, self.room_height * 0.55),
                    arrowprops=dict(arrowstyle="-|>",
                                    color="firebrick",
                                    linewidth=3),
                    zorder=4)
        ax.text(ledge_x,
                self.room_height * 0.25,
                "X",
                ha="center",
                va="center",
                fontsize=13,
                color="firebrick",
                fontweight="bold",
                zorder=4)
        ax.text(ledge_x,
                self.room_height + 0.22,
                "One-way\nLedge/Barrier",
                ha="center",
                va="center",
                fontsize=8.5,
                color="firebrick",
                fontweight="bold")

        # Button ("Empty/Incinerate"): an orange circle in its room.
        button_x = state.get(self._button, "x")
        button = plt.Circle((button_x, 0.42),
                            self.button_radius,
                            edgecolor="black",
                            facecolor="orange",
                            zorder=5)
        ax.add_patch(button)
        ax.text(button_x,
                0.08,
                "Empty/\nIncinerate",
                ha="center",
                va="center",
                fontsize=7.5)

        # Buckets: labeled, with fill color/text showing full vs. empty.
        for bucket, label, empty_color, full_color in (
                (self._trash_bucket, "Trash\nBucket", "white",
                 "saddlebrown"),
                (self._recycling_bucket, "Recycling\nBucket", "white",
                 "seagreen")):
            bucket_x = state.get(bucket, "x")
            is_full = state.get(bucket, "full") == 1.0
            patch = plt.Rectangle(
                (bucket_x - self.bucket_width / 2, 0),
                self.bucket_width,
                self.bucket_height,
                edgecolor="black",
                facecolor=full_color if is_full else empty_color,
                linewidth=2,
                zorder=5)
            ax.add_patch(patch)
            status = "FULL" if is_full else "empty"
            ax.text(bucket_x,
                    -0.32,
                    f"{label} ({status})",
                    ha="center",
                    va="center",
                    fontsize=7.5)

        # Robot: a labeled blue circle.
        robot_x = state.get(self._robot, "x")
        robot = plt.Circle((robot_x, 0.5),
                           self.robot_radius,
                           edgecolor="black",
                           facecolor="#3a7bd5",
                           zorder=6)
        ax.add_patch(robot)
        ax.text(robot_x,
                0.5,
                "R",
                ha="center",
                va="center",
                fontsize=9,
                color="white",
                fontweight="bold",
                zorder=7)

        # Items. On the floor: at their x, at the bottom of the room, offset
        # left/right per item so trash and recycling don't render on top of
        # each other when they're in the same room (e.g. both starting in
        # room 0). Held: stacked above the robot with a label. In a bucket:
        # not drawn separately (the bucket's fill color/status text shows
        # it).
        held_offset = 0.0
        floor_x_offsets = {self._trash: -0.24, self._recycling: 0.24}
        for item, label, color in ((self._trash, "Trash", "dimgray"),
                                   (self._recycling, "Recycling",
                                    "seagreen")):
            if state.get(item, "held") == 1.0:
                item_x = robot_x
                item_y = 0.5 + self.robot_radius + 0.22 + held_offset
                held_offset += self.item_size + 0.28
                label = f"holding {label.lower()}"
            elif state.get(item, "x") >= 0:
                item_x = state.get(item, "x") + floor_x_offsets[item]
                item_y = self.item_size / 2 + 0.02
            else:
                continue  # in a bucket
            patch = plt.Rectangle(
                (item_x - self.item_size / 2, item_y - self.item_size / 2),
                self.item_size,
                self.item_size,
                edgecolor="black",
                facecolor=color,
                zorder=6)
            ax.add_patch(patch)
            ax.text(item_x,
                    item_y + self.item_size / 2 + 0.1,
                    label,
                    ha="center",
                    va="center",
                    fontsize=7,
                    zorder=7)

        if caption is not None:
            ax.set_title(caption, fontsize=10, wrap=True)
        plt.tight_layout()
        return fig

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

    def _BucketFull_holds(self, state: State,
                          objects: Sequence[Object]) -> bool:
        bucket, = objects
        return state.get(bucket, "full") == 1.0

    def _BucketEmpty_holds(self, state: State,
                           objects: Sequence[Object]) -> bool:
        return not self._BucketFull_holds(state, objects)

    def _Adjacent_holds(self, state: State,
                        objects: Sequence[Object]) -> bool:
        del state  # not used
        obj1, obj2 = objects
        return obj2 in self._room_to_next_rooms[obj1]
