"""LEF reader: only what the distillation keeps (macro size and class, pin boxes, sites, routing layers), and which
placement rules the LEF states that Attar does not check (attar.eval.rules.scope)."""


class Macro:
    __slots__ = ('name', 'cls', 'w', 'h', 'pins', 'pin_loc', 'pin_layer', 'pin_dir', 'sym', 'shapes', 'site', 'edge_type')

    def __init__(self, name):
        self.name, self.cls, self.w, self.h = name, '', 0.0, 0.0
        self.pins = {}  # pin name -> (x0, y0, x1, y1) in microns: bbox of all port shapes; use
        self.pin_loc = {}  # pin name -> (x, y) microns: the mean of its port rectangles' centers (OpenROAD's pin
        #                    location, dbITerm::getAvgXY, which estimate_parasitics and the timer use)
        self.pin_layer = {}  # pin name -> layer of its first port shape
        self.pin_dir = {}  # pin name -> DIRECTION (INPUT, OUTPUT, INOUT, FEEDTHRU) when the LEF states it
        self.sym = set()   # SYMMETRY: 'X', 'Y', 'R90'
        self.shapes = []   # (layer, (x0, y0, x1, y1), 'PIN' | 'OBS', pin name | None): every pin port and OBS
        #                    rectangle, in file order
        self.site = None   # SITE the macro is placed on (None: not stated)
        self.edge_type = False   # PROPERTY LEF58_EDGETYPE: its edges have types (cell edge spacing rules)


def read_lef(paths, macros=None, tech=None):
    """Read LEF files into macros {name: Macro} and tech {'sites': {}, 'layers': [...], 'vias': {name: [(layer,
    (x0, y0, x1, y1))]}, 'overlap_layers': {names of TYPE OVERLAP layers}, 'cell_edge_spacing': bool (a
    CELLEDGESPACINGTABLE is stated)} (microns)."""
    macros = {} if macros is None else macros
    tech = {'sites': {}, 'layers': [], 'vias': {}} if tech is None else tech
    tech.setdefault('vias', {})
    tech.setdefault('overlap_layers', set())
    tech.setdefault('cell_edge_spacing', False)
    for path in paths:
        mac = pin = layer = site = via = None; via_layer = None
        box = None; use = 'SIGNAL'; props = False; shape_layer = None; obs = False; loc = [0.0, 0.0, 0]
        with open(path) as f:
            for line in f:
                t = line.split()
                if not t:
                    continue
                k = t[0]
                if 'CELLEDGESPACINGTABLE' in line:   # LEF58 library property (or its definition's default value)
                    tech['cell_edge_spacing'] = True
                if props:  # PROPERTYDEFINITIONS lists 'MACRO <prop> <type> ;' entries, not macros
                    props = not (k == 'END' and t[1:2] == ['PROPERTYDEFINITIONS'])
                    continue
                if k == 'PROPERTYDEFINITIONS':
                    props = True; continue
                if mac is not None:
                    if obs:                                    # OBS: blockage rectangles per layer
                        if k == 'LAYER' and len(t) > 1:
                            shape_layer = t[1].rstrip(';')
                        elif k == 'RECT' and shape_layer:
                            v = [float(x) for x in t[1:5]] if t[1] != 'MASK' else [float(x) for x in t[3:7]]
                            mac.shapes.append((shape_layer, (min(v[0], v[2]), min(v[1], v[3]), max(v[0], v[2]), max(v[1], v[3])), 'OBS', None))
                        elif k == 'END':
                            obs = False
                        continue
                    if pin is not None:
                        if k == 'RECT':
                            v = [float(x) for x in t[1:5]] if t[1] != 'MASK' else [float(x) for x in t[3:7]]
                            x0, y0, x1, y1 = min(v[0], v[2]), min(v[1], v[3]), max(v[0], v[2]), max(v[1], v[3])
                            box = [x0, y0, x1, y1] if box is None else [min(box[0], x0), min(box[1], y0), max(box[2], x1), max(box[3], y1)]
                            loc[0] += (x0 + x1) / 2; loc[1] += (y0 + y1) / 2; loc[2] += 1
                            if shape_layer:
                                mac.shapes.append((shape_layer, (x0, y0, x1, y1), 'PIN', pin))
                        elif k == 'USE':
                            use = t[1].rstrip(';')
                        elif k == 'DIRECTION' and len(t) > 1:
                            mac.pin_dir[pin] = t[1].rstrip(';')
                        elif k == 'LAYER' and len(t) > 1:
                            shape_layer = t[1].rstrip(';')
                            if pin not in mac.pin_layer:
                                mac.pin_layer[pin] = shape_layer
                        elif k == 'END' and len(t) > 1 and t[1] == pin:
                            mac.pins[pin] = (tuple(box) if box else (0.0, 0.0, 0.0, 0.0), use)
                            if loc[2]:
                                mac.pin_loc[pin] = (loc[0] / loc[2], loc[1] / loc[2])
                            pin = None
                    elif k == 'OBS':
                        obs, shape_layer = True, None
                    elif k == 'PIN':
                        pin, box, use, shape_layer, loc = t[1], None, 'SIGNAL', None, [0.0, 0.0, 0]
                        # attributes may follow on the PIN line (ISPD 2015: 'PIN o DIRECTION OUTPUT ;')
                        for kw in ('DIRECTION', 'USE'):
                            if kw in t[2:] and t.index(kw, 2) + 1 < len(t):
                                v = t[t.index(kw, 2) + 1].rstrip(';')
                                if kw == 'USE':
                                    use = v
                                else:
                                    mac.pin_dir[pin] = v
                    elif k == 'CLASS':
                        mac.cls = t[1].rstrip(';')
                    elif k == 'SIZE':
                        mac.w, mac.h = float(t[1]), float(t[3])
                    elif k == 'SYMMETRY':
                        mac.sym = {v.rstrip(';') for v in t[1:] if v.rstrip(';')}
                    elif k == 'SITE' and len(t) > 1:
                        mac.site = t[1].rstrip(';')
                    elif k == 'PROPERTY' and len(t) > 1 and t[1] in ('LEF58_EDGETYPE', 'EDGETYPE'):
                        mac.edge_type = True
                    elif k == 'END' and len(t) > 1 and t[1] == mac.name:
                        macros[mac.name] = mac; mac = None
                elif via is not None:
                    if k == 'LAYER' and len(t) > 1:
                        via_layer = t[1].rstrip(';')
                    elif k == 'RECT' and via_layer:
                        v = [float(x) for x in (t[3:7] if t[1] == 'MASK' else t[1:5])]
                        via[1].append((via_layer, (min(v[0], v[2]), min(v[1], v[3]), max(v[0], v[2]), max(v[1], v[3]))))
                    elif k == 'END' and len(t) > 1 and t[1] == via[0]:
                        tech['vias'][via[0]] = via[1]; via = None
                elif layer is not None:
                    stmt = t[:t.index('#')] if '#' in t else t
                    if k in ('DIRECTION', 'PITCH', 'WIDTH', 'OFFSET', 'TYPE') \
                            and (k != 'WIDTH' or len([x for x in stmt if x != ';']) == 2):
                        # WIDTH with a single value only: a SPACINGTABLE's rows also start with WIDTH (ISPD 2015/18/19:
                        # the last row, WIDTH 4.10 ..., was read as the layer width)
                        v = t[1].rstrip(';')
                        layer[k.lower()] = v if k in ('DIRECTION', 'TYPE') else float(v)
                    elif k == 'SPACING' and 'spacing' not in layer and len(t) > 1:   # the plain minimum spacing
                        layer['spacing'] = float(t[1].rstrip(';'))
                    elif k == 'END' and len(t) > 1 and t[1] == layer['name']:
                        # a layer a LEF read before already defines keeps that definition (OpenROAD keeps the
                        # first tech; ICCAD 2025's design LEFs repeat the layers with WIDTH 0)
                        if layer.get('type') == 'ROUTING' and all(l['name'] != layer['name'] for l in tech['layers']):
                            tech['layers'].append(layer)
                        elif layer.get('type') == 'OVERLAP':
                            tech['overlap_layers'].add(layer['name'])
                        layer = None
                elif site is not None:
                    if k == 'SIZE':
                        tech['sites'][site] = (float(t[1]), float(t[3]))
                    elif k == 'END' and len(t) > 1 and t[1] == site:
                        site = None
                elif k == 'MACRO':
                    mac = Macro(t[1])
                elif k == 'VIA' and len(t) >= 2:
                    via = (t[1], []); via_layer = None
                elif k == 'LAYER' and len(t) == 2:
                    layer = {'name': t[1]}
                elif k == 'SITE' and len(t) == 2:
                    site = t[1]
    return macros, tech
