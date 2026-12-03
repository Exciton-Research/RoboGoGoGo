"""Native PickPlace rigid-body/contact observations and controlled physical conditions."""

import numpy as np
from robogogogo_sdk.physics import PROFILE, SCHEMA, settings

FIELDS = (
    *[(f"linear_velocity.{axis}", "m/s") for axis in "xyz"],
    *[(f"angular_velocity.{axis}", "rad/s") for axis in "xyz"],
    *[(f"goal_delta.{axis}", "m") for axis in "xyz"],
    ("gripper_distance", "m"),
    ("gripper_normal_force", "N"),
    ("gripper_tangential_force", "N"),
    ("gripper_contact_count", "count"),
    ("grasped", "boolean"),
    ("stable_grasp", "boolean"),
    ("height_gain", "m"),
    ("placed", "boolean"),
    ("slip_speed", "m/s"),
)


class PickPlacePhysics:
    def __init__(self, env, configuration):
        if not (hasattr(env, "objects") and hasattr(env, "target_bin_placements")):
            raise ValueError(
                "The physical contact profile requires native PickPlace objects and targets"
            )
        self.env = env
        self.settings = settings(configuration)
        self.model, self.data = env.sim.model._model, env.sim.data._data
        self.objects = list(env.objects)
        self.ids = [env.obj_body_id[obj.name] for obj in self.objects]
        self.geom_sets = [set(env.obj_geom_id[obj.name]) for obj in self.objects]
        self.mass0 = self.model.body_mass.copy()
        self.inertia0 = self.model.body_inertia.copy()
        self.friction0 = self.model.geom_friction.copy()
        self.pair_friction0 = self.model.pair_friction.copy()
        self.groups = []
        for root in self.ids:
            ids = {root}
            for body in range(root + 1, self.model.nbody):
                if self.model.body_parentid[body] in ids:
                    ids.add(body)
            self.groups.append(sorted(ids))
        if len(env.robots) != 1 or len(env.robots[0].arms) != 1:
            raise ValueError("The physical contact profile currently requires one single-arm robot")
        robot = env.robots[0]
        arm = robot.arms[0]
        gripper = robot.gripper[arm] if isinstance(robot.gripper, dict) else robot.gripper
        self.gripper = gripper
        self.gripper_geoms = {env.sim.model.geom_name2id(name) for name in gripper.contact_geoms}
        self.eef_site = robot.eef_site_id[arm]
        self.initial_z = np.zeros(len(self.objects))
        self.previous_grasp = [False] * len(self.objects)
        self.steps = 0
        self.events = {
            key: 0
            for key in (
                "grasp_acquisitions",
                "grasp_losses",
                "stable_grasp_steps",
                "lifted_object_steps",
            )
        }
        self.parameters = {}

    @property
    def state_names(self):
        return tuple(f"physics.{obj.name}.{name}" for obj in self.objects for name, _ in FIELDS)

    def descriptor(self):
        return {
            "schema": SCHEMA,
            "profile": PROFILE,
            "frame": "world",
            "settings": self.settings,
            "features": [
                {"name": f"physics.{obj.name}.{field}", "unit": unit}
                for obj in self.objects
                for field, unit in FIELDS
            ],
            "parameters": self.parameters,
            "uses_privileged_simulator_state": True,
            "hidden_parameters": ["object masses and inertias", "material friction"],
            "stable_grasp_criterion": "Native bilateral grasp with relative linear speed below 0.05 m/s and relative angular speed below 1 rad/s",
            "force_semantics": "Sum of normal/tangential force magnitudes across object-to-gripper contact points, sampled at control boundaries; not a measured net wrench",
            "goal_semantics": "Vector from object root to its bin XY center and nominal upright resting root height, using the native object bottom offset",
            "velocity_semantics": "World-frame velocity at each object root; slip_speed is relative root motion after compensating gripper rigid-body rotation, not a tactile slip measurement",
            "mass_scope": "Movable task-object bodies and inertias, scaled together at fixed geometry",
            "friction_scope": "All geom sliding coefficients and both explicit-pair sliding coefficients; torsional and rolling coefficients unchanged",
        }

    def configure(self, seed):
        import mujoco

        rng = np.random.default_rng(np.random.SeedSequence([seed, 0x50485953]))
        self.model.body_mass[:] = self.mass0
        self.model.body_inertia[:] = self.inertia0
        scales = rng.uniform(*self.settings["mass_scale"], size=len(self.objects))
        for ids, scale in zip(self.groups, scales):
            self.model.body_mass[ids] *= scale
            self.model.body_inertia[ids] *= scale
        friction = float(rng.uniform(*self.settings["friction_scale"]))
        self.model.geom_friction[:] = self.friction0
        self.model.geom_friction[:, 0] *= friction
        self.model.pair_friction[:] = self.pair_friction0
        self.model.pair_friction[:, :2] *= friction
        # Update mass-derived constants before the native reset initializes state.
        mujoco.mj_setConst(self.model, self.data)
        self.parameters = {
            "mass_scales": {obj.name: float(scale) for obj, scale in zip(self.objects, scales)},
            "object_masses_kg": {
                obj.name: float(self.model.body_mass[ids].sum())
                for obj, ids in zip(self.objects, self.groups)
            },
            "sliding_friction_scale": friction,
        }

    def reset(self):
        self.initial_z = self.data.xpos[self.ids, 2].copy()
        self.previous_grasp = [False] * len(self.objects)
        self.steps = 0
        self.events = dict.fromkeys(self.events, 0)

    def sample(self, *, transition=False):
        import mujoco

        forces = np.zeros((len(self.objects), 3), dtype=float)
        effective_friction = []
        for contact_id in range(self.data.ncon):
            contact = self.data.contact[contact_id]
            a, b = int(contact.geom1), int(contact.geom2)
            for i, object_geoms in enumerate(self.geom_sets):
                if not (
                    (a in object_geoms and b in self.gripper_geoms)
                    or (b in object_geoms and a in self.gripper_geoms)
                ):
                    continue
                wrench = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, contact_id, wrench)
                forces[i] += [max(0.0, float(wrench[0])), float(np.linalg.norm(wrench[1:3])), 1]
                effective_friction.append(float(contact.friction[0]))
        eef_velocity = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, self.eef_site, eef_velocity, 0
        )
        bodies, features = [], []
        for i, (obj, body_id) in enumerate(zip(self.objects, self.ids)):
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(
                self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY, body_id, velocity, 0
            )
            position = self.data.xpos[body_id].copy()
            target = self.env.target_bin_placements[i].copy()
            target[2] -= float(obj.bottom_offset[2])
            target_delta = target - position
            distance = float(np.linalg.norm(self.data.site_xpos[self.eef_site] - position))
            grasped = bool(self.env._check_grasp(self.gripper, obj.contact_geoms))
            rigid_gripper_velocity = eef_velocity[3:] + np.cross(
                eef_velocity[:3], position - self.data.site_xpos[self.eef_site]
            )
            slip_speed = float(np.linalg.norm(velocity[3:] - rigid_gripper_velocity))
            stable = (
                grasped
                and slip_speed < 0.05
                and np.linalg.norm(velocity[:3] - eef_velocity[:3]) < 1.0
            )
            height = float(position[2] - self.initial_z[i])
            placed = bool(self.env.objects_in_bins[i])
            if transition:
                self.events["grasp_acquisitions"] += int(grasped and not self.previous_grasp[i])
                self.events["grasp_losses"] += int(
                    not grasped and self.previous_grasp[i] and not placed
                )
                self.events["stable_grasp_steps"] += int(stable)
                self.events["lifted_object_steps"] += int(height > 0.05)
            self.previous_grasp[i] = grasped
            values = [
                *velocity[3:],
                *velocity[:3],
                *target_delta,
                distance,
                *forces[i],
                float(grasped),
                float(stable),
                height,
                float(placed),
                slip_speed,
            ]
            features.extend(values)
            bodies.append(
                {
                    "name": obj.name,
                    "position_m": position.tolist(),
                    "quaternion_xyzw": self.data.xquat[body_id][[1, 2, 3, 0]].tolist(),
                    "linear_velocity_mps": velocity[3:].tolist(),
                    "angular_velocity_radps": velocity[:3].tolist(),
                    "goal_delta_m": target_delta.tolist(),
                    "gripper_distance_m": distance,
                    "gripper_normal_force_N": float(forces[i, 0]),
                    "gripper_tangential_force_N": float(forces[i, 1]),
                    "gripper_contact_count": int(forces[i, 2]),
                    "grasped": grasped,
                    "stable_grasp": stable,
                    "height_gain_m": height,
                    "placed": placed,
                    "slip_speed_mps": slip_speed,
                }
            )
        if transition:
            self.steps += 1
        staged = dict(
            zip(
                ("reaching", "grasping", "lifting", "hovering"),
                map(float, self.env.staged_rewards()),
            )
        )
        packet = {
            "schema": SCHEMA,
            "profile": PROFILE,
            "frame": "world",
            "parameters": self.parameters,
            "bodies": bodies,
            "staged_rewards": staged,
            "events": dict(self.events),
            "objects_placed": sum(body["placed"] for body in bodies),
            "control_steps": self.steps,
            "effective_gripper_sliding_friction": effective_friction,
            "active_grasps": sum(b["grasped"] for b in bodies),
            "stable_grasps": sum(b["stable_grasp"] for b in bodies),
            "max_gripper_force_N": max((b["gripper_normal_force_N"] for b in bodies), default=0.0),
        }
        result = np.asarray(features, dtype=np.float32)
        if result.shape != (len(self.state_names),) or not np.isfinite(result).all():
            raise ValueError("Native physical features are nonfinite or have changed layout")
        packet["values"] = result.tolist()
        return result, packet


def compact_packet(packet):
    """Named layout lives once in environment metadata; arrays stay aligned per step."""
    return {
        key: packet[key]
        for key in (
            "schema",
            "profile",
            "frame",
            "values",
            "events",
            "staged_rewards",
            "objects_placed",
            "control_steps",
            "active_grasps",
            "stable_grasps",
            "max_gripper_force_N",
        )
    }


class PhysicsSummary:
    def __init__(self, hz):
        self.hz = hz
        self.value = {}

    def observe(self, packet):
        if not packet:
            return
        self.value.update(packet["events"])
        if "parameters" in packet:
            self.value["parameters"] = packet["parameters"]
        self.value["max_objects_placed"] = max(
            self.value.get("max_objects_placed", 0), packet["objects_placed"]
        )
        self.value["max_gripper_force_N"] = max(
            self.value.get("max_gripper_force_N", 0.0), packet["max_gripper_force_N"]
        )
        previous = self.value.get("max_staged_rewards", {})
        self.value["max_staged_rewards"] = {
            key: max(previous.get(key, 0.0), value)
            for key, value in packet["staged_rewards"].items()
        }
        self.value["stable_grasp_object_seconds"] = packet["events"]["stable_grasp_steps"] / self.hz
        self.value["lifted_object_seconds"] = packet["events"]["lifted_object_steps"] / self.hz

    def to_dict(self):
        return dict(self.value)
