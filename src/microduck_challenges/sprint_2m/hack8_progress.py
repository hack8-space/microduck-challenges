"""HACK8 V04 - Heading-invariant forward progress."""

import torch


def forward_progress(env):
    robot = env.scene["robot"]

    w, x, y, z = robot.data.root_link_quat_w.unbind(-1)

    yaw = torch.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )

    if (
        not hasattr(env, "_hack8_spawn_heading")
        or env._hack8_spawn_heading.shape[0] != env.num_envs
    ):
        env._hack8_spawn_heading = yaw.clone()

    env._hack8_spawn_heading = torch.where(
        env.episode_length_buf <= 1,
        yaw,
        env._hack8_spawn_heading,
    )

    heading = env._hack8_spawn_heading
    velocity = robot.data.root_link_lin_vel_w

    progress = (
        velocity[:, 0] * torch.cos(heading)
        + velocity[:, 1] * torch.sin(heading)
    )

    return torch.nan_to_num(
        progress,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
