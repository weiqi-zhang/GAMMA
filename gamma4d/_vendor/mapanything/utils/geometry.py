"""
Utilities for geometry operations.

References: DUSt3R, MoGe
"""
import einops as ein
import numpy as np
import torch


def quaternion_to_rotation_matrix(quat):
    """
    Convert a quaternion into a 3x3 rotation matrix.

    Args:
        - quat: 4 or Bx4 torch tensor (unit quaternions and notation is (x, y, z, w))

    Returns:
        - rot_matrix: 3x3 or Bx3x3 torch tensor
    """
    if quat.dim() == 1:
        quat = quat.unsqueeze(0)
        squeeze_batch_dim = True
    else:
        squeeze_batch_dim = False

    # Ensure the quaternion is normalized
    quat = quat / quat.norm(dim=1, keepdim=True)
    x, y, z, w = quat.unbind(dim=1)

    # Compute the rotation matrix elements
    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z

    # Construct the rotation matrix
    rot_matrix = torch.stack(
        [
            1 - 2 * (yy + zz),
            2 * (xy - wz),
            2 * (xz + wy),
            2 * (xy + wz),
            1 - 2 * (xx + zz),
            2 * (yz - wx),
            2 * (xz - wy),
            2 * (yz + wx),
            1 - 2 * (xx + yy),
        ],
        dim=1,
    ).view(-1, 3, 3)

    # Squeeze batch dimension if it was unsqueezed
    if squeeze_batch_dim:
        rot_matrix = rot_matrix.squeeze(0)

    return rot_matrix


def quaternion_inverse(quat):
    """
    Compute the inverse of a quaternion.

    Args:
        - quat: 4 or Bx4 torch tensor (unit quaternions and notation is (x, y, z, w))

    Returns:
        - inv_quat: 4 or Bx4 torch tensor (unit quaternions and notation is (x, y, z, w))
    """
    # Unsqueeze batch dimension if not present
    if quat.dim() == 1:
        quat = quat.unsqueeze(0)
        squeeze_batch_dim = True
    else:
        squeeze_batch_dim = False

    # Compute the inverse
    quat_conj = quat.clone()
    quat_conj[:, :3] = -quat_conj[:, :3]
    quat_norm = torch.sum(quat * quat, dim=1, keepdim=True)
    inv_quat = quat_conj / quat_norm

    # Squeeze batch dimension if it was unsqueezed
    if squeeze_batch_dim:
        inv_quat = inv_quat.squeeze(0)

    return inv_quat


def quaternion_multiply(q1, q2):
    """
    Multiply two quaternions.

    Args:
        - q1: 4 or Bx4 torch tensor (unit quaternions and notation is (x, y, z, w))
        - q2: 4 or Bx4 torch tensor (unit quaternions and notation is (x, y, z, w))

    Returns:
        - qm: 4 or Bx4 torch tensor (unit quaternions and notation is (x, y, z, w))
    """
    # Unsqueeze batch dimension if not present
    if q1.dim() == 1:
        q1 = q1.unsqueeze(0)
        q2 = q2.unsqueeze(0)
        squeeze_batch_dim = True
    else:
        squeeze_batch_dim = False

    # Unbind the quaternions
    x1, y1, z1, w1 = q1.unbind(dim=1)
    x2, y2, z2, w2 = q2.unbind(dim=1)

    # Compute the product
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2

    # Stack the components
    qm = torch.stack([x, y, z, w], dim=1)

    # Squeeze batch dimension if it was unsqueezed
    if squeeze_batch_dim:
        qm = qm.squeeze(0)

    return qm


def transform_pose_using_quats_and_trans_2_to_1(quats1, trans1, quats2, trans2):
    """
    Transform quats and translation of pose2 from absolute frame (pose2 to world) to relative frame (pose2 to pose1).

    Args:
        - quats1: 4 or Bx4 torch tensor (unit quaternions and notation is (x, y, z, w))
        - trans1: 3 or Bx3 torch tensor
        - quats2: 4 or Bx4 torch tensor (unit quaternions and notation is (x, y, z, w))
        - trans2: 3 or Bx3 torch tensor

    Returns:
        - quats: 4 or Bx4 torch tensor (unit quaternions and notation is (x, y, z, w))
        - trans: 3 or Bx3 torch tensor
    """
    # Unsqueeze batch dimension if not present
    if quats1.dim() == 1:
        quats1 = quats1.unsqueeze(0)
        trans1 = trans1.unsqueeze(0)
        quats2 = quats2.unsqueeze(0)
        trans2 = trans2.unsqueeze(0)
        squeeze_batch_dim = True
    else:
        squeeze_batch_dim = False

    # Compute the inverse of view1's pose
    inv_quats1 = quaternion_inverse(quats1)
    R1_inv = quaternion_to_rotation_matrix(inv_quats1)
    t1_inv = -1 * ein.einsum(R1_inv, trans1, "b i j, b j -> b i")

    # Transform view2's pose to view1's frame
    quats = quaternion_multiply(inv_quats1, quats2)
    trans = ein.einsum(R1_inv, trans2, "b i j, b j -> b i") + t1_inv

    # Squeeze batch dimension if it was unsqueezed
    if squeeze_batch_dim:
        quats = quats.squeeze(0)
        trans = trans.squeeze(0)

    return quats, trans


def convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap(
    ray_directions, depth_along_ray, pose_trans, pose_quats
):
    """
    Convert ray directions, depth along ray, pose translation, and
    unit quaternions (representing pose rotation) to a pointmap in world frame.

    Args:
        - ray_directions: (HxWx3 or BxHxWx3) torch tensor
        - depth_along_ray: (HxWx1 or BxHxWx1) torch tensor
        - pose_trans: (3 or Bx3) torch tensor
        - pose_quats: (4 or Bx4) torch tensor (unit quaternions and notation is (x, y, z, w))

    Returns:
        - pointmap: (HxWx3 or BxHxWx3) torch tensor
    """
    # Add batch dimension if not present
    if ray_directions.dim() == 3:
        ray_directions = ray_directions.unsqueeze(0)
        depth_along_ray = depth_along_ray.unsqueeze(0)
        pose_trans = pose_trans.unsqueeze(0)
        pose_quats = pose_quats.unsqueeze(0)
        squeeze_batch_dim = True
    else:
        squeeze_batch_dim = False

    batch_size, height, width, _ = depth_along_ray.shape
    device = depth_along_ray.device

    # Normalize the quaternions to ensure they are unit quaternions
    pose_quats = pose_quats / torch.norm(pose_quats, dim=-1, keepdim=True)

    # Convert quaternions to rotation matrices (B x 3 x 3)
    rot_mat = quaternion_to_rotation_matrix(pose_quats)

    # Get pose matrix (B x 4 x 4)
    pose_mat = torch.eye(4, device=device).unsqueeze(0).repeat(batch_size, 1, 1)
    pose_mat[:, :3, :3] = rot_mat
    pose_mat[:, :3, 3] = pose_trans

    # Compute 3D points in local camera frame
    pts3d_local = depth_along_ray * ray_directions

    # Compute 3D points in world frame
    pts3d_homo = torch.cat([pts3d_local, torch.ones_like(pts3d_local[..., :1])], dim=-1)
    pts3d_world = ein.einsum(pose_mat, pts3d_homo, "b i k, b h w k -> b h w i")
    pts3d_world = pts3d_world[..., :3]

    # Remove batch dimension if it was added
    if squeeze_batch_dim:
        pts3d_world = pts3d_world.squeeze(0)

    return pts3d_world


def get_absolute_pointmaps_and_rays_info(
    depthmap, camera_intrinsics, camera_pose, **kw
):
    """
    Args:
        - depthmap (HxW array):
        - camera_intrinsics: a 3x3 matrix
        - camera_pose: a 4x3 or 4x4 cam2world matrix
    Returns:
        pointmap of absolute coordinates (HxWx3 array),
        a mask specifying valid pixels,
        ray origins of absolute coordinates (HxWx3 array),
        ray directions of absolute coordinates (HxWx3 array),
        depth along ray (HxWx1 array),
        ray directions of camera/local coordinates (HxWx3 array),
        pointmap of camera/local coordinates (HxWx3 array).
    """
    camera_intrinsics = np.float32(camera_intrinsics)
    H, W = depthmap.shape

    # Compute 3D ray associated with each pixel
    # Strong assumption: pinhole & there are no skew terms
    assert camera_intrinsics[0, 1] == 0.0
    assert camera_intrinsics[1, 0] == 0.0
    fu = camera_intrinsics[0, 0]
    fv = camera_intrinsics[1, 1]
    cu = camera_intrinsics[0, 2]
    cv = camera_intrinsics[1, 2]

    # Get the rays on the unit plane
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    x_cam = (u - cu) / fu
    y_cam = (v - cv) / fv
    z_cam = np.ones_like(x_cam)
    ray_dirs_cam_on_unit_plane = np.stack((x_cam, y_cam, z_cam), axis=-1).astype(
        np.float32
    )

    # Compute the 3d points in the local camera coordinate system
    pts_cam = depthmap[..., None] * ray_dirs_cam_on_unit_plane

    # Get the depth along the ray and compute the ray directions on the unit sphere
    depth_along_ray = np.linalg.norm(pts_cam, axis=-1, keepdims=True)
    ray_directions_cam = ray_dirs_cam_on_unit_plane / np.linalg.norm(
        ray_dirs_cam_on_unit_plane, axis=-1, keepdims=True
    )

    # Mask for valid coordinates
    valid_mask = depthmap > 0.0

    # Get the ray origins in absolute coordinates and the ray directions in absolute coordinates
    ray_origins_world = np.zeros_like(ray_directions_cam)
    ray_directions_world = ray_directions_cam
    pts_world = pts_cam
    if camera_pose is not None:
        R_cam2world = camera_pose[:3, :3]
        t_cam2world = camera_pose[:3, 3]

        # Express in absolute coordinates
        ray_origins_world = ray_origins_world + t_cam2world[None, None, :]
        ray_directions_world = np.einsum(
            "ik, vuk -> vui", R_cam2world, ray_directions_cam
        )
        pts_world = ray_origins_world + ray_directions_world * depth_along_ray

    return (
        pts_world,
        valid_mask,
        ray_origins_world,
        ray_directions_world,
        depth_along_ray,
        ray_directions_cam,
        pts_cam,
    )


def normalize_pose_translations(pose_translations, return_norm_factor=False):
    """
    Normalize the pose translations by the average norm of the non-zero pose translations.

    Args:
        pose_translations (torch.Tensor): Pose translations tensor of size [B, V, 3]. B is the batch size, V is the number of views.
    Returns:
        normalized_pose_translations (torch.Tensor): Normalized pose translations tensor of size [B, V, 3].
        norm_factor (torch.Tensor): Norm factor tensor of size B.
    """
    assert pose_translations.ndim == 3 and pose_translations.shape[2] == 3
    # Compute distance of all pose translations to origin
    pose_translations_dis = pose_translations.norm(dim=-1)  # [B, V]
    non_zero_pose_translations_dis = pose_translations_dis > 0  # [B, V]

    # Calculate the average norm of the translations across all views (considering only views with non-zero translations)
    sum_of_all_views_pose_translations = pose_translations_dis.sum(dim=1)  # [B]
    count_of_all_views_with_non_zero_pose_translations = (
        non_zero_pose_translations_dis.sum(dim=1)
    )  # [B]
    norm_factor = sum_of_all_views_pose_translations / (
        count_of_all_views_with_non_zero_pose_translations + 1e-8
    )  # [B]

    # Normalize the pose translations by the norm factor
    norm_factor = norm_factor.clip(min=1e-8)
    normalized_pose_translations = pose_translations / norm_factor.unsqueeze(
        -1
    ).unsqueeze(-1)

    # Create the output tuple
    output = (
        (normalized_pose_translations, norm_factor)
        if return_norm_factor
        else normalized_pose_translations
    )

    return output


def radius_to_sigma(radius, cutoff: float = 0.05):
    # Calculate sigma
    is_tensor = isinstance(radius, torch.Tensor)
    if not is_tensor:
        radius = torch.as_tensor(radius)
    sigma = radius / torch.sqrt(
        -2 * torch.log(torch.as_tensor(cutoff).to(radius, non_blocking=True))
    )
    if not is_tensor:
        sigma = sigma.item()
    return sigma


def dt_to_cov_t(dt: torch.Tensor, marginal_th: float = 0.05):
    is_tensor = isinstance(dt, torch.Tensor)
    if not is_tensor:
        dt = torch.as_tensor(dt)
    cov_t = (dt**2) / (
        torch.log(torch.as_tensor(marginal_th).to(dt, non_blocking=True)) / -0.5
    )
    # cov_t = (dt**2) / ( (torch.log(torch.as_tensor(marginal_th).to(dt, non_blocking=True)) / -0.5) * 4.0 )
    if not is_tensor:
        cov_t = cov_t.item()
    return cov_t
