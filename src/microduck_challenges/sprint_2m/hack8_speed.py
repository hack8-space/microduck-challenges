"""HACK8 V05 - Sprint-specific velocity tracking."""

import torch


def sprint_velocity_tracking(
    env,
    std,
    command_name,
    asset_cfg=None,
):
    robot = env.scene[
        asset_cfg.name if asset_cfg is not None else "robot"
    ]

    command = env.command_manager.get_command(command_name)
    assert command is not None

    actual = robot.data.root_link_lin_vel_b

    error_x = command[:, 0] - actual[:, 0]
    error_y = command[:, 1] - actual[:, 1]
    error_z = actual[:, 2]

    # Smooth transition from normal velocity tracking
    # to sprint-specific one-sided tracking.
    sprint = torch.clamp(
        (command[:, 0] - 0.80) / 0.35,
        min=0.0,
        max=1.0,
    )

    symmetric_error = torch.square(error_x)

    underspeed_error = torch.square(
        torch.clamp(error_x, min=0.0)
    )

    forward_error = (
        (1.0 - sprint) * symmetric_error
        + sprint * underspeed_error
    )

    total_error = (
        forward_error
        + torch.square(error_y)
        + torch.square(error_z)
    )

    reward = torch.exp(-total_error / std**2)

    return torch.nan_to_num(
        reward,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
