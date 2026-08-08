import os
import sys

from ase import Atoms, units
from ase.io import read, write
from mace.calculators import MACECalculator, mace_off

def PrepareModel(model_path: str, dev="cpu", acc="float64") -> MACECalculator:
    calc = mace_off(
        model=model_path,
        device=dev,
        default_dtype=acc,
    )

    Z = [6, 1, 1, 1, 1]  # CH4
    positions = [
        [0.0, 0.0, 0.0],
        [0.63, 0.63, 0.63],
        [-0.63, -0.63, 0.63],
        [-0.63, 0.63, -0.63],
        [0.63, -0.63, -0.63],
    ]
    _atom = Atoms(numbers=Z, positions=positions)
    _atom.calc = calc
    _ = _atom.get_potential_energy()  # eV

    return calc

if __name__ == "__main__":
    input_file = sys.argv[1]

    atoms: Atoms = read(input_file)
    atoms.calc = PrepareModel("../model", "cpu", "float64")

    energy = atoms.get_potential_energy()
    forces = atoms.calc.results["forces"]  # 直接取缓存

    print(f"Frag Energy: {energy}", flush=True)
    print(forces)
