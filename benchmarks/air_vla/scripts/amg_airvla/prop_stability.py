"""Targeted resting-contact settings for the small dynamic sugar carton."""
from pxr import Sdf, Usd, UsdPhysics


def stabilize_sugar_box(stage):
    prim = stage.GetPrimAtPath('/World/sugar_box')
    if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        return []
    # Keep mass, COM, inertia, collision geometry, friction and dynamic state.
    settings = {
        'physxRigidBody:solverPositionIterationCount': (Sdf.ValueTypeNames.Int,16),
        'physxRigidBody:solverVelocityIterationCount': (Sdf.ValueTypeNames.Int,4),
        'physxRigidBody:linearDamping': (Sdf.ValueTypeNames.Float,.1),
        'physxRigidBody:angularDamping': (Sdf.ValueTypeNames.Float,1.),
    }
    for name,(kind,value) in settings.items():
        prim.CreateAttribute(name,kind,custom=False).Set(value)
    for child in Usd.PrimRange(prim):
        if child.HasAPI(UsdPhysics.CollisionAPI):
            # Original 20 mm margin is large relative to the carton's ~50 mm width.
            child.CreateAttribute('physxCollision:contactOffset',Sdf.ValueTypeNames.Float,custom=False).Set(.002)
    return [str(prim.GetPath())]

