"""Ground-truth NSRTs for the tossing room environment."""

from typing import Dict, Sequence, Set

import numpy as np

from predicators.ground_truth_models import GroundTruthNSRTFactory
from predicators.structs import NSRT, Array, GroundAtom, LiftedAtom, Object, \
    ParameterizedOption, Predicate, State, Type, Variable
from predicators.utils import null_sampler


class TossingRoomGroundTruthNSRTFactory(GroundTruthNSRTFactory):
    """Ground-truth NSRTs for the tossing room environment.

    The STRIPS-level effects assume that a throw always lands in the bucket
    it's aimed at. The sampler is deliberately a naive random guess (like
    grid_row's light_sampler) so that active_sampler_learning has something
    real to improve on: whether a given force actually lands the item in the
    bucket is a property of the true continuous dynamics, not of this
    STRIPS operator.
    """

    @classmethod
    def get_env_names(cls) -> Set[str]:
        return {"tossing_room"}

    @staticmethod
    def get_nsrts(env_name: str, types: Dict[str, Type],
                  predicates: Dict[str, Predicate],
                  options: Dict[str, ParameterizedOption]) -> Set[NSRT]:
        # Types
        robot_type = types["robot"]
        room_type = types["room"]
        trash_type = types["trash"]
        recycling_type = types["recycling"]
        button_type = types["button"]
        trash_bucket_type = types["trash_bucket"]
        recycling_bucket_type = types["recycling_bucket"]

        # Predicates
        RobotInRoom = predicates["RobotInRoom"]
        TrashInRoom = predicates["TrashInRoom"]
        RecyclingInRoom = predicates["RecyclingInRoom"]
        ButtonInRoom = predicates["ButtonInRoom"]
        TrashBucketInRoom = predicates["TrashBucketInRoom"]
        RecyclingBucketInRoom = predicates["RecyclingBucketInRoom"]
        HoldingTrash = predicates["HoldingTrash"]
        HoldingRecycling = predicates["HoldingRecycling"]
        TrashBucketFull = predicates["TrashBucketFull"]
        TrashBucketEmpty = predicates["TrashBucketEmpty"]
        RecyclingBucketFull = predicates["RecyclingBucketFull"]
        RecyclingBucketEmpty = predicates["RecyclingBucketEmpty"]
        Adjacent = predicates["Adjacent"]
        NearTrashBucket = predicates["NearTrashBucket"]
        NearRecyclingBucket = predicates["NearRecyclingBucket"]

        # Options
        MoveRobot = options["MoveRobot"]
        PickupTrash = options["PickupTrash"]
        PickupRecycling = options["PickupRecycling"]
        ThrowTrash = options["ThrowTrash"]
        ThrowRecycling = options["ThrowRecycling"]
        Press = options["Press"]

        nsrts = set()

        def throw_force_sampler(state: State, goal: Set[GroundAtom],
                                rng: np.random.Generator,
                                objs: Sequence[Object]) -> Array:
            del state, goal, objs  # unused
            # Naive random guess, like grid_row's light_sampler: this is
            # what active_sampler_learning has to improve on.
            return np.array([rng.uniform(0.0, 1.0)], dtype=np.float32)

        # MoveRobot
        robot = Variable("?robot", robot_type)
        current_room = Variable("?current_room", room_type)
        target_room = Variable("?target_room", room_type)
        parameters = [robot, current_room, target_room]
        preconditions = {
            LiftedAtom(RobotInRoom, [robot, current_room]),
            LiftedAtom(Adjacent, [current_room, target_room]),
        }
        add_effects = {LiftedAtom(RobotInRoom, [robot, target_room])}
        delete_effects = {LiftedAtom(RobotInRoom, [robot, current_room])}
        ignore_effects: Set[Predicate] = set()
        nsrts.add(
            NSRT("MoveRobot", parameters, preconditions, add_effects,
                delete_effects, ignore_effects, MoveRobot, parameters,
                null_sampler))

        # PickupTrash
        robot = Variable("?robot", robot_type)
        room = Variable("?room", room_type)
        trash = Variable("?trash", trash_type)
        parameters = [robot, room, trash]
        preconditions = {
            LiftedAtom(RobotInRoom, [robot, room]),
            LiftedAtom(TrashInRoom, [trash, room]),
        }
        add_effects = {LiftedAtom(HoldingTrash, [robot, trash])}
        delete_effects = {LiftedAtom(TrashInRoom, [trash, room])}
        nsrts.add(
            NSRT("PickupTrash", parameters, preconditions, add_effects,
                delete_effects, set(), PickupTrash, parameters,
                null_sampler))

        # PickupRecycling
        robot = Variable("?robot", robot_type)
        room = Variable("?room", room_type)
        recycling = Variable("?recycling", recycling_type)
        parameters = [robot, room, recycling]
        preconditions = {
            LiftedAtom(RobotInRoom, [robot, room]),
            LiftedAtom(RecyclingInRoom, [recycling, room]),
        }
        add_effects = {LiftedAtom(HoldingRecycling, [robot, recycling])}
        delete_effects = {LiftedAtom(RecyclingInRoom, [recycling, room])}
        nsrts.add(
            NSRT("PickupRecycling", parameters, preconditions, add_effects,
                delete_effects, set(), PickupRecycling, parameters,
                null_sampler))

        # ThrowTrash
        robot = Variable("?robot", robot_type)
        room = Variable("?room", room_type)
        trash = Variable("?trash", trash_type)
        trash_bucket = Variable("?trash_bucket", trash_bucket_type)
        bucket_room = Variable("?bucket_room", room_type)
        parameters = [robot, room, trash, trash_bucket, bucket_room]
        preconditions = {
            LiftedAtom(RobotInRoom, [robot, room]),
            LiftedAtom(HoldingTrash, [robot, trash]),
            LiftedAtom(TrashBucketInRoom, [trash_bucket, bucket_room]),
            LiftedAtom(NearTrashBucket, [room]),
        }
        add_effects = {LiftedAtom(TrashInRoom, [trash, bucket_room])}
        delete_effects = {LiftedAtom(HoldingTrash, [robot, trash])}
        nsrts.add(
            NSRT("ThrowTrash", parameters, preconditions, add_effects,
                delete_effects, set(), ThrowTrash, parameters,
                throw_force_sampler))

        # ThrowRecycling
        robot = Variable("?robot", robot_type)
        room = Variable("?room", room_type)
        recycling = Variable("?recycling", recycling_type)
        recycling_bucket = Variable("?recycling_bucket",
                                    recycling_bucket_type)
        bucket_room = Variable("?bucket_room", room_type)
        parameters = [robot, room, recycling, recycling_bucket, bucket_room]
        preconditions = {
            LiftedAtom(RobotInRoom, [robot, room]),
            LiftedAtom(HoldingRecycling, [robot, recycling]),
            LiftedAtom(RecyclingBucketInRoom,
                      [recycling_bucket, bucket_room]),
            LiftedAtom(NearRecyclingBucket, [room]),
        }
        add_effects = {LiftedAtom(RecyclingInRoom, [recycling, bucket_room])}
        delete_effects = {LiftedAtom(HoldingRecycling, [robot, recycling])}
        nsrts.add(
            NSRT("ThrowRecycling", parameters, preconditions, add_effects,
                delete_effects, set(), ThrowRecycling, parameters,
                throw_force_sampler))

        # Press
        robot = Variable("?robot", robot_type)
        room = Variable("?room", room_type)
        button = Variable("?button", button_type)
        trash_bucket = Variable("?trash_bucket", trash_bucket_type)
        recycling_bucket = Variable("?recycling_bucket",
                                    recycling_bucket_type)
        parameters = [robot, room, button, trash_bucket, recycling_bucket]
        preconditions = {
            LiftedAtom(RobotInRoom, [robot, room]),
            LiftedAtom(ButtonInRoom, [button, room]),
        }
        add_effects = {
            LiftedAtom(TrashBucketEmpty, [trash_bucket]),
            LiftedAtom(RecyclingBucketEmpty, [recycling_bucket]),
        }
        delete_effects = {
            LiftedAtom(TrashBucketFull, [trash_bucket]),
            LiftedAtom(RecyclingBucketFull, [recycling_bucket]),
        }
        nsrts.add(
            NSRT("Press", parameters, preconditions, add_effects,
                delete_effects, set(), Press, parameters, null_sampler))

        return nsrts
