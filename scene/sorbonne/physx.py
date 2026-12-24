"""Private CPU PhysX stage inside Isaac Sim 6.2. Explicit fixed simulation clock."""

from pxr import (
    Usd,
    UsdGeom,
    UsdPhysics as P,
    PhysxSchema as X,
    UsdUtils,
    Gf,
    Vt,
    PhysicsSchemaTools,
    UsdShade,
    Sdf,
)
import omni.physx
from .model import *
from . import pads

CONTACT_OFFSET_M = 0.00008
ROLLING_FORMS = {"base", "scarf", "hat", "pompom", "earmuffs", "ornament"}
ROLLING_M = .0012


def xf(t):
    return Gf.Matrix4d(*np.asarray(t, dtype=float).T.ravel().tolist())


def write_pose(prim, t):
    node = UsdGeom.Xformable(prim)
    tr = node.AddTranslateOp()
    q = node.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    v = xyzquat(t)
    tr.Set(Gf.Vec3d(*v[:3].tolist()))
    q.Set(Gf.Quatd(float(v[6]), *v[3:6].tolist()))
    return tr, q


def plate_frame(key, g):
    """Condition a thin hull before cooking. Every authored point maps back to itself."""
    v = np.asarray(g["vertices"])
    normal = 2 if key == "working_surface" else 0
    axes = table_pose()[:3, :3]
    if normal == 0:
        tilt = np.arcsin(1 / 6) * (1 if key == "guard_far" else -1)
        axes = axes @ R.from_euler("y", tilt).as_matrix()
    centre = v.mean(axis=0)
    stretch = np.ones(3)
    stretch[normal] = 16.0
    w = (v - centre) @ axes * stretch
    return dict(g, vertices=w, p=centre, q=R.from_matrix(axes).as_quat()), 1.0 / stretch


class Physics:
    def __init__(self, cfg):
        self.cfg = cfg
        self.sim = omni.physx.get_physx_simulation_interface()
        self.api = omni.physx.get_physx_interface()
        self.cache = UsdUtils.StageCache.Get()
        self.stage = None
        self.id = None
        self.dt = 1 / cfg.physics_hz
        self.subscription = self.api.subscribe_physics_step_events(self._on_step)

    def _on_step(self, dt):
        self.events += 1
        self.event_seconds += float(dt)

    def close(self):
        if self.id is not None:
            self.sim.detach_stage()
            self.cache.Erase(self.id)
            self.id = None
        self.stage = None

    def geom(self, path, g, surface=None):
        t = g.get("type", "mesh")
        scale = None
        if t == "mesh":
            if path.startswith("/World/Stand/") and path.split("/")[3] in PLATES:
                g, scale = plate_frame(path.split("/")[3], g)
            z = UsdGeom.Mesh.Define(self.stage, path)
            p = z.GetPrim()
            z.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.array(g["vertices"], "f")))
            z.CreateFaceVertexCountsAttr([3] * len(g["faces"]))
            z.CreateFaceVertexIndicesAttr(
                Vt.IntArray.FromNumpy(np.array(g["faces"], "i").ravel())
            )
            z.CreateSubdivisionSchemeAttr("none")
            P.MeshCollisionAPI.Apply(p).CreateApproximationAttr("convexHull")
        elif t == "box":
            z = UsdGeom.Cube.Define(self.stage, path)
            z.CreateSizeAttr(1.0)
            p = z.GetPrim()
        else:
            z = UsdGeom.Sphere.Define(self.stage, path)
            z.CreateRadiusAttr(float(g["size"]))
            p = z.GetPrim()
        z.AddTransformOp().Set(xf(shape_pose(g)))
        if scale is not None:
            z.AddScaleOp().Set(Gf.Vec3f(*scale.tolist()))
        if t == "box":
            z.AddScaleOp().Set(Gf.Vec3f(*np.asarray(g["size"]).tolist()))
        P.CollisionAPI.Apply(p)
        x = X.PhysxCollisionAPI.Apply(p)
        x.CreateContactOffsetAttr(CONTACT_OFFSET_M)
        x.CreateRestOffsetAttr(0.0)
        bind = UsdShade.MaterialBindingAPI.Apply(p)
        rubber = path.startswith("/World/Robot/") and path.split("/")[3] in RUBBER_PADS
        if rubber:
            x.CreateTorsionalPatchRadiusAttr(pads.TORSION_LENGTH_M)
            x.CreateMinTorsionalPatchRadiusAttr(pads.MIN_ARM_M)
        bind.Bind(
            surface if surface is not None else (self.pad if rubber else self.material),
            materialPurpose="physics",
        )

    def reset(self, specs, links):
        self.close()
        self.items = specs
        from .winter import Field

        self.field = Field(specs)
        self.kine = {}
        self.dyn = {}
        self.tick = 0
        self.elapsed = 0.0
        self.events = 0
        self.event_seconds = 0.0
        self.stage = stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        w = UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(w.GetPrim())
        scene = P.Scene.Define(stage, "/World/Physics")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        scene.CreateGravityMagnitudeAttr(9.81)
        px = X.PhysxSceneAPI.Apply(scene.GetPrim())
        px.CreateEnableGPUDynamicsAttr(False)
        px.CreateBroadphaseTypeAttr("SAP")
        px.CreateTimeStepsPerSecondAttr(self.cfg.physics_hz)
        px.CreateSolverTypeAttr("TGS")
        px.CreateEnableEnhancedDeterminismAttr(True)
        # TGS only applies patch torsion to a single friction anchor. Limit
        # reuse of old anchors at a moving point contact (see winter_spin).
        # This cache distance is scene-wide. Only the pads request torsion.
        px.CreateFrictionCorrelationDistanceAttr(CONTACT_OFFSET_M)

        def material(name, mu):
            m = UsdShade.Material.Define(stage, "/World/" + name)
            a = P.MaterialAPI.Apply(m.GetPrim())
            a.CreateStaticFrictionAttr(mu)
            a.CreateDynamicFrictionAttr(mu)
            a.CreateRestitutionAttr(0.0)
            X.PhysxMaterialAPI.Apply(m.GetPrim()).CreateFrictionCombineModeAttr("max")
            return m

        self.material = material("regular", 0.57)
        self.pad = material("rubber", 1.1)
        rubber = X.PhysxMaterialAPI(self.pad.GetPrim())
        rubber.CreateCompliantContactStiffnessAttr(pads.STIFFNESS_N_M)
        rubber.CreateCompliantContactDampingAttr(pads.DAMPING_NS_M)
        for k, gs in STAND.items():
            for i, g in enumerate(gs):
                self.geom(f"/World/Stand/{k}/h{i}", g)
        if self.cfg.robot:
            for k, T in links.items():
                p = UsdGeom.Xform.Define(stage, "/World/Robot/" + k)
                tr = p.AddTransformOp()
                tr.Set(xf(T))
                self.kine[k] = tr
                P.RigidBodyAPI.Apply(p.GetPrim()).CreateKinematicEnabledAttr(True)
            for name, g in robot_shapes():
                self.geom("/World/Robot/" + name + "/" + g["name"], g)
        for k, s in specs.items():
            node = UsdGeom.Xform.Define(stage, "/World/Props/" + k)
            p = node.GetPrim()
            write_pose(p, s["pose"])
            if not s["fixed"]:
                a = P.RigidBodyAPI.Apply(p)
                com, moments, axes = mass_frame(s)
                spin = np.cross(s["velocity"][3:], s["pose"][:3, :3] @ com)
                a.CreateVelocityAttr(Gf.Vec3f(*(s["velocity"][:3] + spin).tolist()))
                a.CreateAngularVelocityAttr(
                    Gf.Vec3f(*np.rad2deg(s["velocity"][3:]).tolist())
                )
                mass = P.MassAPI.Apply(p)
                mass.CreateMassAttr(s["mass"])
                if moments is not None:
                    q = R.from_matrix(axes).as_quat()
                    mass.CreateCenterOfMassAttr(Gf.Vec3f(*com.tolist()))
                    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments.tolist()))
                    mass.CreatePrincipalAxesAttr(Gf.Quatf(float(q[3]), *q[:3].tolist()))
                X.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.0)
                b = X.PhysxRigidBodyAPI.Apply(p)
                b.CreateSleepThresholdAttr(0.0)
                b.CreateLinearDampingAttr(0.0)
                b.CreateAngularDampingAttr(0.0)
                # The 3 g jointed cup sees both pivot and face impulses.
                # Resolve these together even for the heaviest ornament.
                hanger = s.get("form") == "hanger"
                rolling = s.get("form") in ROLLING_FORMS
                b.CreateSolverPositionIterationCountAttr(96 if hanger else (36 if rolling else 12))
                b.CreateSolverVelocityIterationCountAttr(24 if hanger else (12 if rolling else 4))
                if hanger:
                    from .winter import PIVOT

                    joint = P.SphericalJoint.Define(stage, "/World/Tie_" + k)
                    joint.CreateBody1Rel().SetTargets([p.GetPath()])
                    anchor = s["pose"][:3, 3] + PIVOT * s["pose"][:3, 2]
                    joint.CreateLocalPos0Attr(Gf.Vec3f(*anchor.tolist()))
                    joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, PIVOT))
                self.dyn[k] = (node, a, com)
            surface = (
                material("mat_" + k, float(s["friction"])) if "friction" in s else None
            )
            for j, g in enumerate(shapes(s)):
                self.geom(f"/World/Props/{k}/g{j}", g, surface)
        from . import lead
        self.collider_names = {}
        self.last_report = ((), ())
        self.lead = lead.build(stage,links,self.material) if self.cfg.robot else []
        layer = stage.GetRootLayer()
        self.writers = {
            k: layer.GetAttributeAtPath(op.GetAttr().GetPath())
            for k, op in self.kine.items()
        }
        self.id = self.cache.Insert(stage)
        if not self.sim.attach_stage(self.id.ToLongInt()):
            raise RuntimeError("PhysX stage attach failed")
        # Sdf path handles must refer to live prim paths on this stage.
        # Temporary paths built before stage creation may be recycled.
        # Winter rolling resistance at the table only. The scale is the same
        # effective contact length as in the two MuJoCo rolling directions.
        self.roll_inertia = {
            k: float(min(mass_frame(specs[k])[1])) for k in self.dyn
            if specs[k].get("form") in ROLLING_FORMS
        }
        self.roll_state = {}
        self.table_normal = table_pose()[:3, 2]
        self.ids = {
            k: PhysicsSchemaTools.sdfPathToInt(self.dyn[k][0].GetPath())
            for k in (*self.field.balls, *self.field.hangers, *self.roll_inertia)
        }
        # Only Winter props require gravity settling before the initial camera frame.
        if any(s["kind"] == "winter" for s in specs.values()):
            self.state()
            for _ in range(180):
                state = self.advance(1, None)
            # Let dropped parts settle before time zero. No pose edits or locks.
            if self.roll_inertia:
                quiet = 0
                for _ in range(round(4.5 / self.dt)):
                    state = self.advance(1, None)
                    speeds = np.array([state["objects"][k]["velocity"] for k in self.roll_inertia])
                    if np.max(abs(speeds[:, :3])) > 0.002 or np.max(abs(speeds[:, 3:])) > 0.04:
                        quiet = 0
                    else:
                        quiet += 1
                        if quiet >= 0.1 / self.dt:
                            break
            return state
        return self.state()

    def _rolling(self):
        # Integrate small elastic rolling angles. Limit torque by the preceding
        # normal load and release the contact memory when leaving the surface.
        import carb
        load = {}
        for a, b, data, points in self._manifolds():
            key = b if a == "working_surface" else a if b == "working_surface" else None
            if key not in self.roll_inertia:
                continue
            for j in points:
                d = data[j]
                n, f = d.normal, d.impulse
                impulse = abs(n.x*f.x + n.y*f.y + n.z*f.z)
                if impulse > 0:
                    load[key] = load.get(key, 0.) + impulse / self.dt
        next_state = {}
        for k, force in load.items():
            n = self.table_normal
            w = self.last[k]["velocity"][3:]
            w = w - n*(w @ n)
            factor = self.roll_inertia[k] / self.dt
            limit = ROLLING_M * force
            elastic = self.roll_state.get(k, 0.) + (.14 * factor) * w
            elastic *= min(1., limit / max(float(np.linalg.norm(elastic)), 1.e-15))
            next_state[k] = elastic
            torque = -elastic - (.65 * factor) * w
            torque *= min(1., limit / max(float(np.linalg.norm(torque)), 1.e-15))
            self.sim.apply_torque(self.id.ToLongInt(), self.ids[k], carb.Float3(*torque.tolist()))
        self.roll_state = next_state

    def _steps(self, n, frames):
        dt = self.dt
        poses = None
        if frames is not None:
            poses = [
                (w, frames[k].transpose(0, 2, 1).reshape(n, 16).tolist())
                for k, w in self.writers.items()
            ]
        for i in range(n):
            if poses:
                # The authoring layer is private. Submit one USD change notice per physics substep.
                # Never step PhysX or query composed USD inside the Sdf block.
                with Sdf.ChangeBlock():
                    for writer, values in poses:
                        writer.default = Gf.Matrix4d(*values[i])
            if self.field.balls:
                import carb

                for k, p, f, t in self.field.forces(self.last):
                    ref = (self.id.ToLongInt(), self.ids[k])
                    self.sim.apply_force_at_pos(
                        *ref,
                        carb.Float3(*f.tolist()),
                        carb.Float3(*p.tolist()),
                        "Force",
                    )
                    self.sim.apply_torque(*ref, carb.Float3(*t.tolist()))
            if self.roll_inertia:
                self._rolling()
            self.sim.simulate(dt, self.tick * dt)
            self.sim.fetch_results()
            self.elapsed += dt
            self.tick += 1
            yield i

    def advance(self, n, frames):
        # Full public interface for replay and arbitrary diagnostics.
        for substep in self._steps(n, frames):
            if self.roll_inertia and substep + 1 < n:
                self.api.update_transformations(False, True, True, False)
                self.last = self._objects()
                self._read_report()
        self.api.update_transformations(False, True, True, False)
        return self.state()

    def _objects(self):
        states = {}
        for k, s in self.items.items():
            pose = s["pose"]
            vel = s["velocity"]
            if k in self.dyn:
                node, body, com = self.dyn[k]
                pose = np.asarray(node.GetLocalTransformation()).T.copy()
                w = np.deg2rad(np.array(body.GetAngularVelocityAttr().Get(), float))
                v = np.array(body.GetVelocityAttr().Get(), float)
                if s["kind"] in ("piece", "winter"):
                    x, y, z = pose[:3, :3] @ com
                    v -= np.array(
                        [w[1] * z - w[2] * y, w[2] * x - w[0] * z, w[0] * y - w[1] * x]
                    )
                vel = np.concatenate((v, w))
            states[k] = dict(pose=pose, velocity=vel)
        return states

    def _name(self, collider):
        name = self.collider_names.get(collider)
        if name is None:
            name = str(PhysicsSchemaTools.intToSdfPath(collider)).split("/")[3]
            self.collider_names[collider] = name
        return name

    def _manifolds(self):
        headers, data = self.last_report
        for h in headers:
            a, b = self._name(h.collider0), self._name(h.collider1)
            if ((a.startswith("lead_") and b in self.kine) or
                    (b.startswith("lead_") and a in self.kine)):
                continue
            start = h.contact_data_offset
            yield a, b, data, range(start, start + h.num_contact_data)

    def _read_report(self):
        self.last_report = self.sim.get_contact_report()[:2] if self.tick and self.dyn else ((), ())

    def contact_details(self):
        """Expand only on a diagnostic request, before the next simulate call."""
        contacts = []
        for a, b, data, points in self._manifolds():
            for j in points:
                d = data[j]
                p, n, f = d.position, d.normal, d.impulse
                normal = np.array([-n.x, -n.y, -n.z])
                force = float(abs(np.dot([f.x, f.y, f.z], normal)) / self.dt)
                contacts.append(dict(a=a, b=b, pos=np.array([p.x, p.y, p.z]),
                                     normal=normal, separation=float(d.separation),
                                     normal_N=force))
        return contacts

    def read_lead(self):
        return np.array([np.asarray(n.GetLocalTransformation()).T for n in self.lead])

    def _snapshot(self, states):
        return dict(objects=states, solver_time=self.elapsed, physics_events=self.events,
                    callback_time=self.event_seconds)

    def state(self):
        self.last = self._objects()
        self._read_report()
        return dict(self._snapshot(self.last), lead=self.read_lead(),
                    contacts=self.contact_details())

    def _feedback(self, axes):
        # Preserve every impulse and the original projection order for each pad.
        # All other consumers only test existence of positive normal force.
        pairs = set()
        loads = dict.fromkeys(RUBBER_PADS, 0.0)
        for a, b, data, points in self._manifolds():
            pair = (a,b) if a < b else (b,a)
            on_pad = a in loads or b in loads
            if not on_pad and pair in pairs:
                continue
            for j in points:
                d = data[j]
                f = d.impulse
                if f.x == 0 and f.y == 0 and f.z == 0:
                    continue
                n = d.normal
                if not on_pad:
                    # Use the same normal force predicate even with tangential impulses.
                    if np.dot([f.x, f.y, f.z], [-n.x, -n.y, -n.z]) != 0:
                        pairs.add(pair)
                        break
                    continue
                normal = np.array([-n.x, -n.y, -n.z])
                force = float(abs(np.dot([f.x, f.y, f.z], normal)) / self.dt)
                if force <= 0:
                    continue
                pairs.add(pair)
                for pad in RUBBER_PADS.intersection(pair):
                    loads[pad] += force * abs(normal @ axes[pad])
        return pairs, loads

    def _judge_objects(self, mode, pairs):
        # Intervening 2 ms samples. Only send fields read by this task.
        if mode == "ornaments":
            # The magnetic field already refreshed self.last this substep.
            # The angular test only runs on actual contact with the upright twig.
            return {"star": self.last["star"]} if ("leader", "star") in pairs else {}
        if mode == "tree":
            names = ("tree",)
        elif mode == "snowmen":
            # The judge checks base attitude and pin insertion between touching parts.
            names = {name for pair in pairs for name in pair if name in self.dyn
                     and (name.startswith("base") or "working_surface" not in pair)}
        else:
            return {}
        return {k: dict(pose=np.asarray(self.dyn[k][0].GetLocalTransformation()).T.copy())
                for k in names}

    def control_block(self, n, frames, idle_axes, closing, mode):
        """Run up to one servo tick. Never cross a jaw stop without host revalidation."""
        reports = []
        for i in self._steps(n, frames):
            self._read_report()
            axes = idle_axes if frames is None else {
                pad: frames[pad][i, :3, 2] for pad in RUBBER_PADS}
            pairs, loads = self._feedback(axes)
            stop = closing and max(loads.values()) >= pads.STALL_N
            final = i == n - 1
            # Magnetic forces depend on the preceding substep, including velocities.
            full = final or self.field.balls or self.roll_inertia or mode == "settle"
            if full or mode in ("snowmen", "tree"):
                self.api.update_transformations(False, True, True, False)
            if full:
                self.last = self._objects()
            if final or mode == "settle":
                objects = self.last
            else:
                objects = self._judge_objects(mode, pairs)
            reports.append((pairs, loads, objects))
            if stop:
                break
        return reports, self._snapshot({}) if final else None

    def export(self, name):
        return self.stage.GetRootLayer().Export(str(ART / (name + ".usdc")))
