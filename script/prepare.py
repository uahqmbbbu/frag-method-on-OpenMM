import sys
import os
from openmm import MonteCarloBarostat, XmlSerializer, LangevinIntegrator, Platform, Context, State
from openmm.app import (CutoffNonPeriodic, CutoffPeriodic, Ewald, HBonds,
                        LJPME, NoCutoff, PME, PDBFile, PDBxFile, ForceField)
from openmm.vec3 import Vec3

CONFIG = {}

def ReadINI(ini_file):
    with open(ini_file, 'r') as file:
        lines = [line.strip() for line in file.readlines()]
        for line in lines:
            if not line or line.startswith('#') or line.startswith('['): continue

            if '=' in line:
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip()
                CONFIG[key] = value

def CreateSystem():
    pdb_path = CONFIG["pdb"]
    _, ext = os.path.splitext(pdb_path)
    ext_lower = ext.lower()
    if ext_lower == '.pdb':
        pdb = PDBFile(pdb_path)
    else:
        pdb = PDBxFile(pdb_path)
    forcefield = ForceField(*[F.strip() for F in CONFIG["force fields"].split(";")])

    PBC = int(CONFIG["pbc"])
    if (PBC):
        existing_vectors = pdb.topology.getPeriodicBoxVectors()

        if existing_vectors is not None:
            print(f"Cell info in structure file: {existing_vectors}")
            # 如果已有盒子，通常不需要手动 set，PDBFile 加载时已经处理好了
            # 但为了保险，可以显式确认一下
        else:
            # 如果 PDB 没盒子，则使用配置文件中的设置
            BOX_SIZE = float(CONFIG["box size"])
            print(f"No cell info in structure file, use ini setup: {BOX_SIZE} nm")
            pdb.topology.setPeriodicBoxVectors(
                [Vec3(BOX_SIZE, 0, 0),
                 Vec3(0, BOX_SIZE, 0),
                 Vec3(0, 0, BOX_SIZE)]
            )

    system = None
    restraint = None
    CUTOFF = float(CONFIG["cutoff"])
    NONBONDED_METHODS = {
        "nocutoff": NoCutoff,
        "cutoffnonperiodic": CutoffNonPeriodic,
        "cutoffperiodic": CutoffPeriodic,
        "ewald": Ewald,
        "pme": PME,
        "ljpme": LJPME,
    }
    nonbonded_name = CONFIG.get("nonbonded", "nocutoff").lower()
    if nonbonded_name not in NONBONDED_METHODS:
        raise ValueError(
            "Unknown nonbonded method: " + CONFIG.get("nonbonded", "")
        )
    nonbonded_method = NONBONDED_METHODS[nonbonded_name]
    if nonbonded_name in {"cutoffperiodic", "ewald", "pme", "ljpme"} and not PBC:
        raise ValueError(
            nonbonded_name + " requires pbc = 1"
        )
    if int(CONFIG["shakeH"]):
        restraint = HBonds

    if nonbonded_name == "nocutoff":
        system = forcefield.createSystem(
            pdb.topology,
            nonbondedMethod=nonbonded_method,
            constraints=restraint,
        )
    else:
        system = forcefield.createSystem(
            pdb.topology,
            nonbondedMethod=nonbonded_method,
            nonbondedCutoff=CUTOFF,
            constraints=restraint,
        )

    PRESSURE = float(CONFIG["pressure"])
    TEMPERATURE = float(CONFIG["temperature"])
    if PRESSURE:
        system.addForce(MonteCarloBarostat(PRESSURE, TEMPERATURE))

    with open(CONFIG["system"], 'w') as f:
        f.write(XmlSerializer.serialize(system))
    print("SUCCESS: Save System to XML file.")
    return pdb, system

def CreateIntegrator():
    TEMPERATURE = float(CONFIG["temperature"])
    FRICTION = float(CONFIG["friction"])
    DT = float(CONFIG["dt"])
    integrator = LangevinIntegrator(TEMPERATURE, FRICTION, DT)
    with open(CONFIG["integrator"], 'w') as f:
        f.write(XmlSerializer.serialize(integrator))

    print("SUCCESS: Save Integrator to XML file.")
    return integrator

def CreateState(pdb, system, integrator):
    platform = Platform.getPlatformByName('Reference') # 可以在CPU上快速创建Context
    context = Context(system, integrator, platform)
    context.setPositions(pdb.positions)
    state = context.getState(positions=True, velocities=True, forces=True)
    with open(CONFIG["state"], 'w') as f:
        f.write(XmlSerializer.serialize(state))

    print("SUCCESS: Save State to XML file.")

def WriteSystemInfo(pdb):
    topology = pdb.topology

    column_configs = [
        ('index',     6,  '>', 'd'),
        ('name',      4,  '<', 's'),
        ('element',   2,  '<', 's'),
        ('res_index', 3,  '>', 'd'),
        ('res_name',  3,  '<', 's'),
        ('chain',     2,  '<', 's'),
    ]

    fmt_items = []
    header_items = []
    explain_items = []
    for config in column_configs:
        field_name, width, align, fmt_type = config
        fmt_items.append(f'{{{field_name}:{align}{width}{fmt_type}}}')
        header_items.append(f'{field_name}')
        explain_items.append(f'{width}{align}')

    header_str = ', '.join(header_items)
    fmt_str = ' '.join(fmt_items)
    explain_str = ', '.join(explain_items)

    f = open(CONFIG["info"], 'w')
    f.write(header_str + '\n')
    f.write(explain_str + '\n')
    for atom in topology.atoms():
        atom_dict = {
                'index': atom.index,
                'name': atom.name,
                'element': atom.element.symbol if atom.element else "?",
                'res_index': atom.residue.index,
                'res_name': atom.residue.name,
                'chain': atom.residue.chain.id,
            }
        f.write(fmt_str.format(**atom_dict) + "\n")

    f.close()
    print("SUCCESS: Save Info to plain text.")


if __name__ == "__main__":
    ReadINI(sys.argv[1])
    pdb, system = CreateSystem()
    integrator = CreateIntegrator()
    CreateState(pdb, system, integrator)
    WriteSystemInfo(pdb)
