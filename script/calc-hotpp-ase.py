from hotase import MiaoCalculator
from ase import Atoms, io

import sys

if __name__ == "__main__":
    model_path = sys.argv[1]
    calc = MiaoCalculator(model_path)

    atoms = io.read(sys.argv[2])
    atoms.set_cell([100, 100, 100])
    atoms.set_pbc(True)

    atoms.calc = calc

    print(f"energy:\n {atoms.get_potential_energy()}"
          f"\nforces:\n {atoms.get_forces()}")
