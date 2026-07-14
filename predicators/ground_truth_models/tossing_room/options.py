"""Ground-truth options for the tossing room environment."""

from typing import Dict, Sequence, Set

import numpy as np
from gym.spaces import Box

from predicators import utils
from predicators.ground_truth_models import GroundTruthOptionFactory
from predicators.structs import Action, Array, Object, ParameterizedOption, \
    Predicate, State, Type


class TossingRoomGroundTruthOptionFactory(GroundTruthOptionFactory):
    """Ground-truth options for the tossing room environment."""

    @classmethod
    def get_env_names(cls) -> Set[str]:
        return {"tossing_room"}

    @classmethod
    def get_options(cls, env_name: str, types: Dict[str, Type],
                    predicates: Dict[str, Predicate],
                    action_space: Box) -> Set[ParameterizedOption]:

        robot_type = types["robot"]
        room_type = types["room"]
        trash_type = types["trash"]
        recycling_type = types["recycling"]
        button_type = types["button"]
        trash_bucket_type = types["trash_bucket"]
        recycling_bucket_type = types["recycling_bucket"]

        # Action layout: [dx, d_pickup_trash, d_pickup_recycling,
        #                 throw_trash_force, throw_recycling_force, d_press]

        # MoveRobot
        def _move_robot_policy(state: State, memory: Dict,
                               objects: Sequence[Object],
                               params: Array) -> Action:
            del memory, params  # unused
            robot, _, target_room = objects
            dx = state.get(target_room, "x") - state.get(robot, "x")
            return Action(
                np.array([dx, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))

        MoveRobot = utils.SingletonParameterizedOption(
            "MoveRobot",
            types=[robot_type, room_type, room_type],
            policy=_move_robot_policy,
        )

        # PickupTrash
        def _pickup_trash_policy(state: State, memory: Dict,
                                 objects: Sequence[Object],
                                 params: Array) -> Action:
            del state, memory, objects, params  # unused
            return Action(
                np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))

        PickupTrash = utils.SingletonParameterizedOption(
            "PickupTrash",
            types=[robot_type, room_type, trash_type],
            policy=_pickup_trash_policy,
        )

        # PickupRecycling
        def _pickup_recycling_policy(state: State, memory: Dict,
                                     objects: Sequence[Object],
                                     params: Array) -> Action:
            del state, memory, objects, params  # unused
            return Action(
                np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32))

        PickupRecycling = utils.SingletonParameterizedOption(
            "PickupRecycling",
            types=[robot_type, room_type, recycling_type],
            policy=_pickup_recycling_policy,
        )

        # ThrowTrash
        def _throw_trash_policy(state: State, memory: Dict,
                                objects: Sequence[Object],
                                params: Array) -> Action:
            del state, memory, objects  # unused
            force, = params
            return Action(
                np.array([0.0, 0.0, 0.0, force, 0.0, 0.0], dtype=np.float32))

        ThrowTrash = utils.SingletonParameterizedOption(
            "ThrowTrash",
            types=[
                robot_type, room_type, trash_type, trash_bucket_type,
                room_type
            ],
            policy=_throw_trash_policy,
            params_space=Box(0.0, 1.0, (1, )),
        )

        # ThrowRecycling
        def _throw_recycling_policy(state: State, memory: Dict,
                                    objects: Sequence[Object],
                                    params: Array) -> Action:
            del state, memory, objects  # unused
            force, = params
            return Action(
                np.array([0.0, 0.0, 0.0, 0.0, force, 0.0], dtype=np.float32))

        ThrowRecycling = utils.SingletonParameterizedOption(
            "ThrowRecycling",
            types=[
                robot_type, room_type, recycling_type,
                recycling_bucket_type, room_type
            ],
            policy=_throw_recycling_policy,
            params_space=Box(0.0, 1.0, (1, )),
        )

        # Press
        def _press_policy(state: State, memory: Dict,
                          objects: Sequence[Object],
                          params: Array) -> Action:
            del state, memory, objects, params  # unused
            return Action(
                np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32))

        Press = utils.SingletonParameterizedOption(
            "Press",
            types=[
                robot_type, room_type, button_type, trash_bucket_type,
                recycling_bucket_type
            ],
            policy=_press_policy,
        )

        return {
            MoveRobot, PickupTrash, PickupRecycling, ThrowTrash,
            ThrowRecycling, Press
        }
