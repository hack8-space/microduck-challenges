"""HACK8 Extreme Speed V02 - Maximum Forward Progress."""

import torch


def forward_progress(env):
    robot = env.scene["robot"]
    velocity = robot.data.root_link_lin_vel_w

    # Signed forward velocity in world coordinates.
    return torch.nan_to_num(
        velocity[:, 0],
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def lateral_deviation(env):
    robot = env.scene["robot"]
    position = robot.data.root_link_pos_w
    origin = env.scene.terrain.env_origins

    return torch.nan_to_num(
        (position[:, 1] - origin[:, 1]).square()
    )
