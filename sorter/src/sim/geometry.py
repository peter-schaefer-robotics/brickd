"""Physical footprint and clearance helpers shared by teacher and evaluator."""
import numpy as np
from src.perception.scene_graph import xy_gap

def brick_symmetry(brick) -> int:
    """Grasp symmetry: slopes / curved bricks have one grasp axis even on a square footprint."""
    from src.sim.duplo import ORIENTED
    from src.perception.scene_graph import yaw_symmetry
    return 2 if brick.kind in ORIENTED else yaw_symmetry(brick.size)

def footprint(env, brick):
    R=env.rnd.table_rotation.T@env.data.body(brick.name).xmat.reshape(3,3)
    p=env.rnd.table_rotation.T@env.brick_position(brick.name)
    yaw=float(np.arctan2(R[1,0],R[0,0]))
    return {'pos_3d':p,'size_3d':brick.size,'yaw':yaw,'symmetry':brick_symmetry(brick),'vertical_extent':float(abs(R[2])@(brick.size/2))}

def exposed(env, bricks):
    nodes={b.name:footprint(env,b) for b in bricks}
    return [b for b in bricks if not any(k!=b.name and xy_gap(nodes[b.name],n)<.003 and n['pos_3d'][2]>nodes[b.name]['pos_3d'][2]+.012 for k,n in nodes.items())]

def clearance(env, brick, others):
    a=footprint(env,brick)
    return min((xy_gap(a,footprint(env,b)) for b in others if b.name!=brick.name),default=float('inf'))

def unsorted(env):
    return [b for b in env.rnd.bricks if not any(env.in_bin(b.name,d) for d in env.rnd.bins)]

def safe_on_table(env, brick):
    p=footprint(env,brick)['pos_3d']; return .09<p[0]<.43 and abs(p[1])<.24 and p[2]>-.005

def drop_point(env, brick, destination):
    """Choose an unoccupied cell when possible; otherwise drop onto the lowest pile.

    Cells keep a 15 mm margin from the walls so the closed jaws do not press on them.
    """
    center=env.bin_position(destination); R=env.rnd.table_rotation; half=np.asarray(env.cfg['bins']['inner_half']); extent=brick.size[:2]/2
    span=np.maximum(half-extent-.015,0); cells=[np.array([x,y]) for x in np.linspace(-span[0],span[0],3) for y in np.linspace(-span[1],span[1],3)]
    spec=env.rnd.bin_specs[destination]
    if spec['kind']=='bowl': cells=[cell for cell in cells if np.linalg.norm(abs(cell)+extent)<spec['radius']-.003] or [np.zeros(2)]
    placed=[footprint(env,b) for b in env.rnd.bricks if b.name!=brick.name and env.in_bin(b.name,destination)]
    local_center=R.T@center
    def level(cell):
        xy=local_center[:2]+cell
        candidate={'pos_3d':np.r_[xy,0.],'size_3d':brick.size,'yaw':0.}
        return max((n['pos_3d'][2]+n['vertical_extent'] for n in placed if xy_gap(candidate,n)<.003),default=.004)
    best=min(cells,key=lambda x:(level(x),np.linalg.norm(x)))
    return center+R@np.r_[best,0.],level(best)
