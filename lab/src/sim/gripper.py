"""Optional compliant (TPU fin-ray style) fingertips for the Menagerie SO-101 gripper.

Model: each finger's distal contact geoms (the ones that actually touch a brick in a
top-down grasp, measured with a contact probe) move into a light child "pad" body.
The pad hangs off the rigid finger by two sprung joints:

* a slide along the finger's outward normal: compression of the TPU layer, a physical
  spring in N/m with a hard limit where the TPU bottoms out on the rigid backing;
* a hinge about the gripper-joint axis at the pad's proximal end: the fin-ray
  "wrap" that lets the tip conform to a misaligned face.

The pad starts ``proud_m`` inward of the rigid finger, so a grasp first squeezes the
spring. Pad surfaces get TPU friction and a slightly softer contact. Joint armature
keeps the stiff, very light pad stable at the 2 ms physics step without changing the
integrator. Everything else (visual meshes, rigid backstop hull, kinematics) is unchanged.
"""
import xml.etree.ElementTree as ET
import numpy as np

# Per jaw: body name, pad body name, pivot (jaw frame), inward unit normal, hinge axis, moved geoms.
PADS = (
    {
        'jaw': 'gripper', 'pad': 'fixed_flex_pad',
        'pivot': (-0.0115, 0.0, -0.084), 'inward': (1.0, 0.0, 0.0), 'hinge': (0.0, 1.0, 0.0),
        'geoms': ('fixed_jaw_sph_tip1', 'fixed_jaw_sph_tip2', 'fixed_jaw_sph_tip3',
                  'fixed_jaw_box3', 'fixed_jaw_box4', 'fixed_jaw_box5'),
        'meshes': (),
    },
    {
        'jaw': 'moving_jaw_so101_v1', 'pad': 'moving_flex_pad',
        'pivot': (-0.0093, -0.062, 0.01875), 'inward': (-1.0, 0.0, 0.0), 'hinge': (0.0, 0.0, 1.0),
        'geoms': ('moving_jaw_sph_tip1', 'moving_jaw_sph_tip2', 'moving_jaw_sph_tip3',
                  'moving_jaw_box2', 'moving_jaw_box3'),
        'meshes': ('moving_jaw_so101_gripper_part1_v1',),
    },
)
PAD_BODIES = {spec['pad']: spec['jaw'] for spec in PADS}


def _fmt(values) -> str:
    return ' '.join(f'{float(v):.8g}' for v in values)


def add_flex_pads(root: ET.Element, cfg: dict, sample=lambda bounds: sum(bounds) / 2) -> ET.Element:
    """Rewrite the parsed SO-101 MJCF in place; ``sample`` draws a value from a [lo, hi] range."""
    world = root.find('worldbody')
    proud = float(cfg['proud_m'])
    slide_k = float(cfg['slide_stiffness']) * sample(cfg.get('stiffness_scale', [1.0, 1.0]))
    hinge_k = float(cfg['hinge_stiffness']) * sample(cfg.get('stiffness_scale', [1.0, 1.0]))
    friction = sample(cfg['friction'])
    for spec in PADS:
        jaw = world.find(f".//body[@name='{spec['jaw']}']")
        if jaw is None:
            raise ValueError(f"gripper body {spec['jaw']} not found")
        pivot = np.asarray(spec['pivot'])
        inward = np.asarray(spec['inward'])
        # Body origin = pivot shifted inward, so moved geoms keep their shape and sit proud.
        origin = pivot + proud * inward
        pad = ET.SubElement(jaw, 'body', {'name': spec['pad'], 'pos': _fmt(origin)})
        ET.SubElement(pad, 'inertial', {'pos': '0 0 0', 'mass': '0.002', 'diaginertia': '2e-7 2e-7 2e-7'})
        ET.SubElement(pad, 'joint', {
            'name': spec['pad'] + '_compress', 'type': 'slide', 'axis': _fmt(-inward),
            'stiffness': f'{slide_k:.6g}', 'damping': str(cfg['slide_damping']),
            'armature': str(cfg['slide_armature']), 'limited': 'true',
            'range': _fmt([-0.0003, proud]), 'frictionloss': '0',
        })
        ET.SubElement(pad, 'joint', {
            'name': spec['pad'] + '_wrap', 'type': 'hinge', 'axis': _fmt(spec['hinge']),
            'stiffness': f'{hinge_k:.6g}', 'damping': str(cfg['hinge_damping']),
            'armature': str(cfg['hinge_armature']), 'limited': 'true',
            'range': _fmt(np.deg2rad([-cfg['hinge_range_deg'], cfg['hinge_range_deg']])), 'frictionloss': '0',
        })
        moved = [g for g in list(jaw.findall('geom'))
                 if g.get('name') in spec['geoms'] or g.get('mesh') in spec['meshes']]
        if len(moved) != len(spec['geoms']) + len(spec['meshes']):
            raise ValueError(f"expected fingertip geoms missing on {spec['jaw']}")
        for geom in moved:
            jaw.remove(geom)
            pos = np.fromstring(geom.get('pos', '0 0 0'), sep=' ') - pivot
            geom.set('pos', _fmt(pos))
            geom.set('condim', '4')
            geom.set('priority', '3')
            geom.set('friction', _fmt([friction, 0.01, 0.0002]))
            geom.set('solref', _fmt(cfg['solref']))
            geom.set('solimp', _fmt(cfg['solimp']))
            pad.append(geom)
    # Pads are not parent/child of the opposite jaw: exclude finger-finger self contacts.
    contact = root.find('contact')
    if contact is None:
        contact = ET.SubElement(root, 'contact')
    for a, b in (('fixed_flex_pad', 'moving_jaw_so101_v1'), ('moving_flex_pad', 'gripper'),
                 ('fixed_flex_pad', 'moving_flex_pad')):
        ET.SubElement(contact, 'exclude', {'body1': a, 'body2': b})
    return root
