"""
MolmoSpaces (THOR) Tabletop Tasks for the DROID Robot.

- DroidEggInPan-v1:        "put the egg in the pan"
- DroidAppleBreadInCan-v1: "put the apple and the bread in the garbage can"
"""

import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import sapien
import sapien.physx as physx
import torch
from transforms3d.euler import euler2mat, euler2quat

import mani_skill.envs.utils.randomization as randomization
from mani_skill.utils import common
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose

from .droid_put_everything_in_box import DroidPutEverythingInBoxEnv

THOR_ROOT = os.environ.get(
    "THOR_ROOT",
    str(Path.home() / "molmospaces/assets/objects/thor"),
)

APPLE_XML = f"{THOR_ROOT}/Kitchen Objects/Apple/Prefabs/Apple_1/Apple_1.xml"
BREAD_XML = f"{THOR_ROOT}/Kitchen Objects/Bread/Prefabs/Bread_5/Bread_5.xml"
BIN_XML = f"{THOR_ROOT}/Kitchen Objects/GarbageCan/Prefabs/bin_1/bin_1.xml"
EGG_XML = f"{THOR_ROOT}/Kitchen Objects/Egg/Prefabs/Egg_12/Egg_12.xml"
PAN_XML = f"{THOR_ROOT}/Kitchen Objects/Pan/Prefabs/Pan_30/Pan_30.xml"


def _load_mjcf_actor(
    scene,
    xml_path: str,
    name: str,
    scale: float = 1.0,
    kinematic: bool = False,
    friction: float = 1.0,
    scale_xyz=None,
):
    """Parse a MolmoSpaces MJCF asset, stripping MuJoCo freejoints for SAPIEN."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    for parent in root.iter():
        for child in list(parent):
            if child.tag == "freejoint" or (
                child.tag == "joint" and child.attrib.get("type") == "free"
            ):
                parent.remove(child)

    tmp_fd, tmp_path = tempfile.mkstemp(
        dir=str(Path(xml_path).parent), suffix=".xml"
    )
    os.close(tmp_fd)
    if scale_xyz is not None:
        sx, sy, sz = scale_xyz
        for mesh in root.iter("mesh"):
            cur = [float(v) for v in mesh.attrib.get("scale", "1 1 1").split()]
            mesh.attrib["scale"] = f"{cur[0] * sx} {cur[1] * sy} {cur[2] * sz}"
    try:
        tree.write(tmp_path)
        loader = scene.create_mjcf_loader()
        loader.scale = scale
        builders = loader.parse(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    if builders.get("actor_builders"):
        builder = builders["actor_builders"][0]
        builder.initial_pose = sapien.Pose()
        if kinematic:
            obj = builder.build_kinematic(name=name)
        else:
            builder.auto_inertial = True
            obj = builder.build_dynamic(name=name)
        bodies = obj._bodies
    elif builders.get("articulation_builders"):
        builder = builders["articulation_builders"][0]
        builder.initial_pose = sapien.Pose()
        builder.fix_root_link = kinematic
        for lb in builder.link_builders:
            if lb.joint_record.joint_type not in (
                "fixed",
                "revolute",
                "revolute_unwrapped",
                "prismatic",
                "undefined",
            ):
                lb.joint_record.joint_type = "fixed"
        obj = builder.build(name=name)
        bodies = [b for link in obj.links for b in link._bodies]
    else:
        raise ValueError(f"No actor or articulation builders found in {xml_path}")

    phys_mat = physx.PhysxMaterial(
        static_friction=0.05 if kinematic else friction,
        dynamic_friction=0.05 if kinematic else friction,
        restitution=0.0,
    )
    for body in bodies:
        for cs in body.get_collision_shapes():
            cs.physical_material = phys_mat
    return obj


def _get_collision_bounds(obj):
    """Return [min_xyz, max_xyz] bounding box for either an Actor or Articulation."""
    if hasattr(obj, "get_first_collision_mesh"):
        mesh = obj.get_first_collision_mesh()
        if mesh is not None:
            return mesh.bounding_box.bounds

    mins, maxs = [], []
    for link in getattr(obj, "links", []):
        mesh = link.get_first_collision_mesh()
        if mesh is not None:
            b = mesh.bounding_box.bounds
            mins.append(b[0])
            maxs.append(b[1])
    if not mins:
        return np.array([[-0.05, -0.05, -0.05], [0.05, 0.05, 0.05]])
    return np.array([np.min(mins, axis=0), np.max(maxs, axis=0)])


def _get_rotated_bounds(obj, rpy=(0.0, 0.0, 0.0)):
    """Return world-aligned [min_xyz, max_xyz] bounds after applying rpy rotation."""
    b = _get_collision_bounds(obj)
    corners = np.array(
        [
            [x, y, z]
            for x in (b[0, 0], b[1, 0])
            for y in (b[0, 1], b[1, 1])
            for z in (b[0, 2], b[1, 2])
        ]
    )
    rot = euler2mat(*rpy)
    rotated = corners @ rot.T
    return np.array([rotated.min(axis=0), rotated.max(axis=0)])


class _DroidMolmoSpacesBaseEnv(DroidPutEverythingInBoxEnv):
    """Shared base for DROID tasks using MolmoSpaces MJCF objects + receptacle."""

    # Subclasses override these:
    # (name, xml_path, (anchor_x, anchor_y), scale)
    _mjcf_objects_cfg: List[Tuple[str, str, Tuple[float, float], float]] = []
    _receptacle_cfg: Tuple[str, str, Tuple[float, float], float] = (
        "",
        "",
        (0.0, 0.0),
        1.0,
    )
    _receptacle_rpy: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    _receptacle_scale_xyz = None

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(
            self, robot_init_qpos_noise=self.robot_init_qpos_noise
        )
        self.table_scene.build()

        self.objects = []
        for name, xml_path, _, scale in self._mjcf_objects_cfg:
            obj = _load_mjcf_actor(
                self.scene,
                xml_path,
                name=f"obj_{name}",
                scale=scale,
                kinematic=False,
                friction=self.object_friction,
            )
            self.objects.append(obj)

        rec_name, rec_xml, _, rec_scale = self._receptacle_cfg
        # Kinematic so the robot cannot knock the pan/bin off the table,
        # while still allowing set_pose() in _initialize_episode.
        self.receptacle = _load_mjcf_actor(
            self.scene,
            rec_xml,
            name=f"rec_{rec_name}",
            scale=rec_scale,
            kinematic=True,
            scale_xyz=self._receptacle_scale_xyz,
        )

    def _after_reconfigure(self, options: dict):
        object_zs = []
        for obj, (name, _, _, _) in zip(self.objects, self._mjcf_objects_cfg):
            rpy = self._mjcf_objects_rpy.get(name, (0.0, 0.0, 0.0))
            bounds = _get_rotated_bounds(obj, rpy)
            object_zs.append(-bounds[0, 2])
        self.object_zs = common.to_tensor(object_zs, device=self.device)

        rec_bounds = _get_rotated_bounds(self.receptacle, self._receptacle_rpy)
        self.rec_z = float(-rec_bounds[0, 2])
        self.rec_half_x = float((rec_bounds[1, 0] - rec_bounds[0, 0]) / 2.0)
        self.rec_half_y = float((rec_bounds[1, 1] - rec_bounds[0, 1]) / 2.0)
        self.rec_height = float(rec_bounds[1, 2] - rec_bounds[0, 2])

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)

            self.agent.robot.set_pose(self._robot_base_pose)
            if self.reset_robot_qpos:
                self.agent.robot.set_qpos(self.agent.keyframes["rest"].qpos)

            _, _, (rx, ry), _ = self._receptacle_cfg
            rec_xyz = torch.tensor(
                [[rx, ry, self.rec_z]], dtype=torch.float32
            ).expand(b, 3)
            rec_q = torch.tensor(
                [euler2quat(*self._receptacle_rpy)], dtype=torch.float32
            ).expand(b, 4)
            self.receptacle.set_pose(Pose.create_from_pq(rec_xyz, rec_q))

            for i, (name, _, (ax, ay), _) in enumerate(self._mjcf_objects_cfg):
                xyz = torch.zeros((b, 3))
                xyz[:, 0] = ax + (torch.rand((b,)) * 2 - 1) * self.spawn_noise
                xyz[:, 1] = ay + (torch.rand((b,)) * 2 - 1) * self.spawn_noise
                xyz[:, 2] = self.object_zs[i] + 0.002
                if name in self._mjcf_objects_rpy:
                    qs = torch.tensor(
                        [euler2quat(*self._mjcf_objects_rpy[name])],
                        dtype=torch.float32,
                    ).expand(b, 4)
                else:
                    qs = randomization.random_quaternions(b, lock_x=True, lock_y=True)
                self.objects[i].set_pose(Pose.create_from_pq(xyz, qs))

    def _get_obs_extra(self, info: dict) -> Dict[str, Any]:
        _, _, (rx, ry), _ = self._receptacle_cfg
        rec_center = (
            torch.tensor([rx, ry, self.rec_z], device=self.device)
            .reshape(1, 3)
            .expand(self.num_envs, 3)
        )
        return dict(
            tcp_pose=self.agent.tcp.pose.raw_pose,
            receptacle_center=rec_center,
        )

    def evaluate(self) -> Dict[str, Any]:
        _, _, (rx, ry), _ = self._receptacle_cfg
        per_obj = []
        for obj in self.objects:
            p = obj.pose.p
            inside_xy = (torch.abs(p[:, 0] - rx) < self.rec_half_x) & (
                torch.abs(p[:, 1] - ry) < self.rec_half_y
            )
            z_ok = (p[:, 2] > 0.005) & (p[:, 2] < self.rec_height + 0.10)
            per_obj.append(inside_xy & z_ok)
        in_rec = torch.stack(per_obj, dim=0)
        n_in_rec = in_rec.float().sum(dim=0)
        return {
            "success": in_rec.all(dim=0),
            "n_in_box": n_in_rec,
            "n_total": torch.full_like(n_in_rec, len(self.objects)),
        }


@register_env("DroidEggInPan-v1", max_episode_steps=1000)
class DroidEggInPanEnv(_DroidMolmoSpacesBaseEnv):
    """Pick up the egg and place it inside the pan."""

    _mjcf_objects_cfg = [
        ("egg", EGG_XML, (-0.40, 0.26), 1.0),
    ]
    _receptacle_cfg = ("pan", PAN_XML, (-0.40, -0.10), 1.0)
    _receptacle_rpy = (np.pi / 2, 0.0, 0.0)

    def evaluate(self) -> Dict[str, Any]:
        _, _, (rx, ry), _ = self._receptacle_cfg
        p = self.objects[0].pose.p
        # Use a tight radial check so the pan's handle/rim doesn't trigger false success
        dist_xy = torch.linalg.norm(
            p[:, :2] - torch.tensor([rx, ry], device=self.device), dim=-1
        )
        inside_pan = dist_xy < 0.06
        z_ok = (p[:, 2] > 0.005) & (p[:, 2] < self.rec_height + 0.02)
        success = inside_pan & z_ok
        return {
            "success": success,
            "n_in_box": success.float(),
            "n_total": torch.ones_like(success, dtype=torch.float32),
        }


@register_env("DroidAppleBreadInCan-v1", max_episode_steps=1600)
class DroidAppleBreadInCanEnv(_DroidMolmoSpacesBaseEnv):
    """Pick up the apple and bread and place both inside the garbage can."""

    _mjcf_objects_cfg = [
        ("apple", APPLE_XML, (-0.46, 0.28), 0.50),
        ("bread", BREAD_XML, (-0.46, -0.28), 0.40),
    ]
    _mjcf_objects_rpy = {
        "apple": (np.pi / 2, 0.0, 0.0),
    }
    _receptacle_cfg = ("garbage_can", BIN_XML, (-0.36, 0.0), 0.34)
    _receptacle_rpy = (np.pi / 2, 0.0, 0.0)
    _receptacle_scale_xyz = (1.4, 1.0, 1.4)
    _mjcf_objects_rpy: Dict[str, Tuple[float, float, float]] = {}

    def evaluate(self) -> Dict[str, Any]:
        _, _, (rx, ry), _ = self._receptacle_cfg
        per_obj = []
        for obj in self.objects:
            p = obj.pose.p
            inside_xy = (torch.abs(p[:, 0] - rx) < self.rec_half_x * 0.85) & (
                torch.abs(p[:, 1] - ry) < self.rec_half_y * 0.85
            )
            inside_z = (p[:, 2] > 0.005) & (p[:, 2] < self.rec_height + 0.02)
            per_obj.append(inside_xy & inside_z)
        in_can = torch.stack(per_obj, dim=0)
        n_in_can = in_can.float().sum(dim=0)
        return {
            "success": in_can.all(dim=0),
            "n_in_box": n_in_can,
            "n_total": torch.full_like(n_in_can, len(self.objects)),
        }
