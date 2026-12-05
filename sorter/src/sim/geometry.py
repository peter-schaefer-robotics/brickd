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

def drop_candidates(env, brick, destination, *, yaw=None):
    """Return feasible footprints, putting empty floor before occupied cells."""
    from src.perception.scene_graph import corners

    center=env.bin_position(destination)
    rotation=env.rnd.table_rotation
    local_center=rotation.T@center
    half=np.asarray(env.cfg['bins']['inner_half'])
    spec=env.rnd.bin_specs[destination]
    floor=local_center[2]+(0. if spec.get('invisible') else .004)
    placed=[footprint(env,b) for b in env.rnd.bricks if b.name!=brick.name and env.in_bin(b.name,destination)]
    shape={'pos_3d':np.zeros(3),'size_3d':brick.size,'yaw':footprint(env,brick)['yaw'] if yaw is None else yaw}
    offsets=corners(shape)
    span=half if spec['kind']=='box' else np.full(2,spec['radius'])
    span=np.maximum(0.,span-np.max(abs(offsets),axis=0)-.004)
    cells=[]
    grid=[np.array([x,y]) for x in np.linspace(-span[0],span[0],7) for y in np.linspace(-span[1],span[1],7)]
    grid.extend(n['pos_3d'][:2]-local_center[:2] for n in placed)
    for cell in grid:
        boundary=offsets+cell
        if spec['kind']=='bowl':
            fits=np.max(np.linalg.norm(boundary,axis=1))<=spec['radius']-.004
        else:
            fits=np.all(abs(boundary)<=half-.004)
        if not fits:
            continue
        candidate={**shape,'pos_3d':local_center+np.r_[cell,0.]}
        supports=[n for n in placed if xy_gap(candidate,n)<.005]
        level=lambda n:n['pos_3d'][2]+n['vertical_extent']
        support=max(supports,key=level,default=None)
        # If no empty footprint fits, center the brick on its support.
        height=floor if support is None else level(support)
        offset=cell if support is None else candidate['pos_3d'][:2]-support['pos_3d'][:2]
        cells.append((rotation@candidate['pos_3d'],height,np.linalg.norm(offset)))
    if not cells:
        return [(center,floor)]
    cells.sort(key=lambda cell:(cell[1],cell[2]))
    return [(point,support) for point,support,_ in cells]


def drop_point(env, brick, destination):
    return drop_candidates(env,brick,destination)[0]
